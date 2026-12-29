"""Dense hex-masked ResNet policy/value network over hexcrop bucketed crops.

Index layout is planes[c, y, x] with x = q', y = r' (see hexcrop). The six
axial neighbours (dq, dr) in {(+-1,0), (0,+-1), (1,-1), (-1,1)} become index
offsets (dy, dx) in {(0,+-1), (+-1,0), (-1,+1), (+1,-1)}. Of the eight 3x3
neighbours, (dy, dx) = (+1, +1) and (-1, -1) are hex distance 2, so HexConv
masks exactly those two taps: kernel[0, 0] and kernel[2, 2]. Line axes are the
index directions (dx, dy) = (1, 0), (0, 1) and (1, -1).
"""
from dataclasses import dataclass, asdict
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
import hexcrop

SCHEMA = 'hexo-dense-policy-value-v1'
AXES = ((1, 0), (0, 1), (1, -1))    # index directions (dx, dy)
WINDOW = 6
FEATURES = len(hexcrop.PLANES)+2*len(AXES)+4
# Inference line convolutions run in batch chunks of at most this many crop cells: their matmul temporaries
# (about four chunk-sized activations, ~45 MB at 96 channels) then stay below the 3x3 convolutions' layout
# copies at dense_selfplay.MAX_CELLS; smaller chunks save no peak memory and add launches.
LINE_CHUNK_CELLS = 55296


@dataclass(frozen=True)
class HexNetConfig:
    blocks: int = 6
    channels: int = 96
    pool_every: int = 3
    line_length: int = 11
    value_hidden: int = 128
    head_channels: int = 32
    aux_heads: bool = True
    # 'pre': norm-act-conv blocks (Block) and a final trunk norm. 'post': conv-norm-act blocks (PostBlock) after a
    # normed stem, whose eval norms fold into the convolutions, so a compiled engine runs one kernel per conv.
    block: str = 'pre'
    # Comma-separated indices of the blocks with a line convolution ('' = every block, with line_length > 0).
    # TensorRT runs the depthwise line kernel slowly, so a fast post net keeps lines in a few blocks only.
    line_blocks: str = ''

    def lined(self, index):
        """Whether block `index` has a line convolution."""
        return bool(self.line_length) and (not self.line_blocks or index in line_indices(self.line_blocks))


def line_indices(text):
    """The block indices of a line_blocks string."""
    return {int(x) for x in text.split(',')}


def _line_kernel(length, taps):
    """[3, length, length] kernels holding `taps` cells from the centre along each axis."""
    kernel, c = torch.zeros(len(AXES), length, length), length//2
    for a, (dx, dy) in enumerate(AXES):
        for i in taps:
            kernel[a, c+i*dy, c+i*dx] = 1
    return kernel


class LineFeatures(nn.Module):
    """Fixed six-window features from own/opponent stones and the crop mask.

    Returns [B, 10, S, S]: for own then opponent and each axis, the best count
    over windows containing the cell that hold no enemy stone and lie fully
    inside the crop (divided by 6); then empty in-crop cells where the best own
    count is >= 4, opponent >= 4, own >= 5, opponent >= 5.
    """
    def __init__(self):
        super().__init__()
        self.net_kernels = 'reference'
        window = _line_kernel(2*WINDOW-1, range(WINDOW))[:, None]   # window starting at the cell
        self.register_buffer('kernel', window.repeat(3, 1, 1, 1), persistent=False)

    def forward(self, own, opp, mask):
        if (self.net_kernels == 'fused' and own.is_cuda and own.dtype in (torch.float32, torch.bfloat16)
                and not any(v.requires_grad for v in (own, opp, mask))):
            from hexnet_kernels import line_features
            return line_features(own, opp, mask)
        height, width = own.shape[-2:]
        pad = WINDOW-1
        counts = F.conv2d(torch.cat((own, opp, mask), 1), self.kernel.to(own.dtype), padding=pad, groups=3)
        o, p, m = counts.split(len(AXES), 1)
        full = m > WINDOW-0.5
        open_counts = F.pad(torch.cat((torch.where(full & (p < 0.5), o, 0), torch.where(full & (o < 0.5), p, 0)), 1),
                            (pad, pad, pad, pad))
        best = []
        for a, (dx, dy) in enumerate(AXES):
            # Windows containing the cell start at cell - i*(dx, dy), i = 0..5.
            channels = slice(a, a+4, 3) if self.net_kernels == 'fused' else (a, a+3)
            best.append(torch.stack([open_counts[:, channels, pad-i*dy:pad-i*dy+height, pad-i*dx:pad-i*dx+width]
                                     for i in range(WINDOW)]).amax(0))
        best = torch.cat(best, 1)
        best = torch.cat((best[:, ::2], best[:, 1::2]), 1) if self.net_kernels == 'fused' else best[:, (0, 2, 4, 1, 3, 5)]
        mine, theirs = best[:, :3].amax(1, keepdim=True), best[:, 3:].amax(1, keepdim=True)
        empty = mask*(1-own-opp)
        threats = torch.cat((mine > 3.5, theirs > 3.5, mine > 4.5, theirs > 4.5), 1).to(own.dtype)*empty
        return torch.cat((best/WINDOW, threats), 1)


class HexConv(nn.Conv2d):
    """3x3 convolution over the cell and its six hex neighbours (corners [0,0] and [2,2] masked)."""
    def __init__(self, inputs, outputs):
        super().__init__(inputs, outputs, 3, padding=1, bias=False)
        mask = torch.ones(1, 1, 3, 3)
        mask[..., 0, 0] = mask[..., 2, 2] = 0
        self.register_buffer('hex', mask, persistent=False)

    def forward(self, x):
        if (getattr(self, 'net_kernels', 'reference') == 'fused' and not self.training
                and not torch.is_grad_enabled() and x.is_cuda and x.dtype == torch.bfloat16
                and self.in_channels == self.out_channels == 96 and len(x) <= 32
                and x.shape[-2]*x.shape[-1] <= 1024 and self.weight.dtype == torch.float32
                and x.is_contiguous(memory_format=torch.channels_last)
                and torch.cuda.get_device_capability(x.device)[0] >= 8
                and (not torch.is_autocast_enabled('cuda') or torch.get_autocast_dtype('cuda') == torch.bfloat16)):
            from hexnet_kernels import hex_conv
            return hex_conv(x, self.weight)
        return F.conv2d(x, self.weight*self.hex, None, 1, 1)


def _toeplitz(weight, n):
    """[C, L] taps -> [C, n, n] with M[c, i, j] = weight[c, i-j+L//2] (zero outside the kernel)."""
    length = weight.shape[1]
    i = torch.arange(n, device=weight.device)
    d = i[:, None]-i[None, :]+length//2
    return torch.where((d >= 0) & (d < length), weight[:, d.clamp(0, length-1)], 0)


def _skewed(x):
    """View of a [C, H, B, H+W-1] buffer as [C, H, B, W] with view[c, y, b, x] = buffer[c, y, b, x+y]: in the
    buffer the anti-diagonals of every image are columns."""
    c, h, b, wide = x.shape
    w = wide-h+1
    return x.as_strided((c, h, b, w), (h*b*wide, b*wide+1, wide, 1), x.storage_offset())


class LineConv(nn.Module):
    """Depthwise length-L convolution along the three axes, summed.

    out[c, y, x] = sum_a sum_i weight[c, a, i] * in[c, y+(i-L//2)*dy_a, x+(i-L//2)*dx_a]
    for the index directions (dx, dy) = (1, 0), (0, 1), (1, -1). cuDNN depthwise
    kernels are slow at these sizes, so each axis is a per-channel Toeplitz
    matmul; the anti-diagonal runs as a column matmul on a skewed copy. The
    matrices are rebuilt on every call (no per-size cache holds GPU memory).
    The matmuls run in a [C, H, B, W] layout, where each is one bmm over the
    channels: a [B, C] batched matmul would copy the matrices B times.
    """
    def __init__(self, channels, length):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(channels, len(AXES), length))

    def matrices(self, size, dtype, width=None):
        """Horizontal, vertical and skewed-diagonal [C, size, size] matrices. With grad enabled they are built
        from _toeplitz (index backward); otherwise by one gather from the zero-padded taps."""
        weight = self.weight.to(dtype)
        width = size if width is None else width
        if torch.is_grad_enabled():
            # In skewed columns the (1, -1) step is one row up, so the diagonal taps reverse.
            return (_toeplitz(weight[:, 0], width), _toeplitz(weight[:, 1], size).transpose(1, 2),
                    _toeplitz(weight[:, 2].flip(1), size).transpose(1, 2))
        taps = F.pad(weight.transpose(0, 1), (0, 1))     # [3, C, L+1], index L is zero
        index = _band_index(size, weight.shape[-1], weight.device)
        if width != size:
            horizontal = _band_index(width, weight.shape[-1], weight.device)[0]
            return (taps[0].gather(1, horizontal.expand(taps.shape[1], -1)).unflatten(1, (width, width)),
                    *tuple(taps[1:].gather(2, index[1:].expand(-1, taps.shape[1], -1)).unflatten(2, (size, size))))
        return tuple(taps.gather(2, index.expand(-1, taps.shape[1], -1)).unflatten(2, (size, size)))

    def lines(self, x, matrices):
        """The line convolution of x [B, C, H, W] with matrices from self.matrices, as a [B, C, H, W] view."""
        horizontal, vertical, diagonal = matrices
        b, c, h, w = x.shape
        # The skewed copy (two activations wide) is freed before the planar copy is made, so the temporaries
        # peak near four chunk-sized activations (see LINE_CHUNK_CELLS).
        skewed = x.new_zeros(c, h, b, h+w-1)
        _skewed(skewed).copy_(x.permute(1, 2, 0, 3))
        diagonal = torch.bmm(diagonal, skewed.view(c, h, b*(h+w-1))).view(c, h, b, h+w-1)
        del skewed
        planar = x.permute(1, 2, 0, 3).contiguous()     # [C, H, B, W]: the rows of every image side by side
        out = torch.bmm(planar.view(c, h*b, w), horizontal).view(c, h, b*w)
        # In place: autocast leaves baddbmm_ alone, so its operands take the dtype autocast gave the bmm.
        out.baddbmm_(vertical.to(out.dtype), planar.view(c, h, b*w).to(out.dtype))
        del planar
        return out.view(c, h, b, w).add_(_skewed(diagonal)).permute(2, 0, 1, 3)

    def forward(self, x):
        return self.lines(x, self.matrices(x.shape[-2], x.dtype, x.shape[-1]))

    def fused_inference(self, x):
        """Whether the fused Triton kernel computes this inference call: CUDA, bf16 or fp32 under its autocast
        dtype, channels-last."""
        return (getattr(self, 'net_kernels', 'reference') == 'fused' and x.is_cuda and x.dtype in (torch.float32, torch.bfloat16)
                and x.is_contiguous(memory_format=torch.channels_last)
                and (not torch.is_autocast_enabled('cuda') or x.dtype == torch.get_autocast_dtype('cuda')))

    def add_to(self, x):
        """x += self(x) in place without autograd, in batch chunks of at most LINE_CHUNK_CELLS crop cells."""
        if (getattr(self, 'net_kernels', 'reference') == 'fused' and x.is_cuda
                and x.dtype in (torch.float32, torch.bfloat16)
                and (x.is_contiguous() or x.is_contiguous(memory_format=torch.channels_last))
                and (not torch.is_autocast_enabled('cuda') or x.dtype == torch.get_autocast_dtype('cuda'))):
            from hexnet_kernels import line_add
            return x.copy_(line_add(x, self.weight))
        matrices = self.matrices(x.shape[-2], x.dtype, x.shape[-1])
        for part in x.split(max(1, LINE_CHUNK_CELLS//(x.shape[-2]*x.shape[-1]))):
            part += self.lines(part, matrices)
        return x


_BAND_INDEX = {}


def _band_index(size, length, device):
    """[3, 1, size*size] int64 tap indices of LineConv.matrices for one size; `length` (a zero tap) outside
    the band. Rows: horizontal M[i, j] = w[i-j+c], vertical w[j-i+c], skewed diagonal w[L-1-c+i-j]."""
    key = (size, length, device)
    if key not in _BAND_INDEX:
        i = torch.arange(size, device=device)
        d, c = i[:, None]-i[None, :], length//2
        index = torch.stack((d+c, c-d, length-1-c+d))
        _BAND_INDEX[key] = torch.where((index >= 0) & (index < length), index, length).flatten(1)[:, None]
    return _BAND_INDEX[key]


class _MaskedBatchNorm(torch.autograd.Function):
    """Batch norm over the cells where mask == 1, applied to every cell.

    Saves only tensors that already exist (x, mask) so training memory matches
    cuDNN batch norm. Statistics are reduced in at least float32.
    """
    @staticmethod
    def forward(ctx, x, mask, weight, bias, cells, eps):
        acc = torch.promote_types(x.dtype, torch.float32)
        mean = (x*mask).sum((0, 2, 3), dtype=acc)/cells
        # Centre on the mean rounded to x's dtype: x-shift is (near) exact in bf16, so a large channel
        # mean neither cancels the variance (E[x^2]-mean^2 lost ~10% at mean/std 20) nor the output.
        shift = mean.to(x.dtype)
        delta = mean-shift.to(acc)
        centred = x-shift[:, None, None]
        var = ((centred*mask*centred).sum((0, 2, 3), dtype=acc)/cells-delta*delta).clamp_min(0)
        invstd = torch.rsqrt(var+eps)
        scale = weight*invstd
        ctx.save_for_backward(x, mask, weight, mean, invstd, cells)
        return torch.addcmul((bias-delta*scale)[:, None, None].to(x.dtype), centred, scale[:, None, None].to(x.dtype)), mean, var

    @staticmethod
    def backward(ctx, grad, _mean, _var):
        x, mask, weight, mean, invstd, cells = ctx.saved_tensors
        acc = mean.dtype
        shift = mean.to(x.dtype)
        xhat = torch.addcmul(((shift.to(acc)-mean)*invstd)[:, None, None].to(x.dtype), x-shift[:, None, None],
                             invstd[:, None, None].to(x.dtype))
        # Every output depends on the masked statistics: dL/dx = w*invstd*(dy - mask*(sum dy + xhat*sum dy*xhat)/n).
        db = grad.sum((0, 2, 3), dtype=acc)
        dw = (grad*xhat).sum((0, 2, 3), dtype=acc)
        dx = grad-mask*torch.addcmul((db/cells)[:, None, None].to(x.dtype), xhat, (dw/cells)[:, None, None].to(x.dtype))
        dx = dx*(weight*invstd)[:, None, None].to(x.dtype)
        return dx, None, dw.to(weight.dtype), db.to(weight.dtype), None, None


class MaskedNorm(nn.BatchNorm2d):
    """BatchNorm whose training statistics cover only in-crop cells (mask is full-size, 0/1); with momentum None
    the running statistics are the mean and unbiased variance over every in-crop cell since reset_running_stats."""
    def reset_running_stats(self):
        super().reset_running_stats()
        self.cells_seen = 0.

    def forward(self, x, mask, cells, ceiling=None):
        fused = (getattr(self, 'net_kernels', 'reference') == 'fused' and x.is_cuda
                 and x.dtype in (torch.float32, torch.bfloat16) and self.weight.dtype == torch.float32)
        if not self.training:
            if fused and ceiling is not None and not torch.is_grad_enabled():
                from hexnet_kernels import norm_eval
                return norm_eval(self, x, mask)
            y = super().forward(x)
            return y if ceiling is None else act(y, ceiling)
        if fused:
            from hexnet_kernels import MaskedBatchNorm
            y, mean, var = MaskedBatchNorm.apply(x, mask, self.weight, self.bias, cells, self.eps, ceiling is not None)
        else:
            y, mean, var = _MaskedBatchNorm.apply(x, mask, self.weight, self.bias, cells, self.eps)
        with torch.no_grad():
            if fused and self.momentum is not None:
                from hexnet_kernels import norm_update
                norm_update(self, mean, var, cells)
            elif self.momentum is None:
                self.num_batches_tracked += 1
                seen, self.cells_seen = self.cells_seen, self.cells_seen+float(cells)
                w, delta = float(cells)/self.cells_seen, mean-self.running_mean
                biased = self.running_var*max(seen-1, 0)/max(seen, 1)
                biased = biased*(1-w)+var*w+delta.square()*w*(1-w)
                self.running_mean.add_(delta*w)
                self.running_var.copy_(biased*self.cells_seen/max(self.cells_seen-1, 1))
            else:
                self.num_batches_tracked += 1
                self.running_mean.lerp_(mean, self.momentum)
                self.running_var.lerp_(var*cells/(cells-1).clamp_min(1), self.momentum)
        return y if ceiling is None or fused else act(y, ceiling)


def act(x, ceiling):
    """relu(x) on in-crop cells, 0 on padding, in one pass: ceiling is +inf in the crop and 0 outside."""
    return torch.clamp(x, x.new_zeros(()), ceiling)


def pool(x, count, ceiling=None, fused=False):
    """Masked mean and max of act(x, ceiling), or of x without a ceiling (then non-negative and zero off the crop):
    [B, 2C]. `fused` runs hexnet_kernels.masked_pool on channels-last CUDA inputs."""
    if (fused and x.is_cuda and x.is_contiguous(memory_format=torch.channels_last)
            and x.dtype in (torch.float32, torch.bfloat16)
            and (ceiling is None or ceiling.stride()[2:] == (x.shape[3], 1))):
        from hexnet_kernels import masked_pool
        return masked_pool(x, count, ceiling)
    x = x if ceiling is None else act(x, ceiling)
    return torch.cat((x.sum((2, 3))/count, x.amax((2, 3))), 1)


def add_lines(block, y, mask):
    """(y*mask) + block.line(y*mask), not masked again: padding cells near the crop hold line output."""
    if not torch.is_grad_enabled() and block.line.fused_inference(y):
        from hexnet_kernels import line_add
        # One kernel reads y and the crop mask: (y*mask) + LineConv(y*mask), no masked copy, no in-place copy back.
        return line_add(y, block.line.weight, mask)
    y = y*mask
    train_line = (getattr(block.line, 'net_kernels', 'reference') == 'fused' and
                  block.training and torch.is_grad_enabled() and y.is_cuda and
                  y.dtype == torch.bfloat16 and y.is_contiguous(memory_format=torch.channels_last) and
                  block.line.weight.dtype == torch.float32)
    if train_line:
        from hexnet_kernels import line_train_add
        return line_train_add(y, block.line.weight)
    return y+checkpoint(block.line, y, use_reentrant=False) if torch.is_grad_enabled() else block.line.add_to(y)


class Block(nn.Module):
    def __init__(self, config, pooled, lined=None):
        super().__init__()
        c = config.channels
        self.norm1, self.conv1 = MaskedNorm(c), HexConv(c, c)
        self.line = LineConv(c, config.line_length) if (bool(config.line_length) if lined is None else lined) else None
        self.norm2, self.conv2 = MaskedNorm(c), HexConv(c, c)
        self.pool = nn.Linear(2*c, c) if pooled else None

    def forward(self, x, mask, ceiling, count, cells):
        """x may hold junk on padding cells; every convolution input is zero there."""
        y = self.conv1(self.norm1(x, mask, cells, ceiling))
        if self.pool is not None:
            fused = getattr(self.norm1, 'net_kernels', 'reference') == 'fused'
            y = y+self.pool(pool(y, count, ceiling, fused))[:, :, None, None]
        if (self.line is not None and not self.norm2.training and not torch.is_grad_enabled()
                and self.line.fused_inference(y) and getattr(self.norm2, 'net_kernels', 'reference') == 'fused'
                and self.norm2.weight.dtype == torch.float32):
            from hexnet_kernels import line_add
            return x+self.conv2(line_add(y, self.line.weight, mask, self.norm2))
        if self.line is not None:
            y = add_lines(self, y, mask)
        return x+self.conv2(self.norm2(y, mask, cells, ceiling))


class PostBlock(nn.Module):
    """x -> act(x + norm2(conv2(y))), y = act(norm1(conv1(x))) plus, in a pooled block, act of y plus a bias from
    y's masked mean and max; with line_length, y then gains its line convolution (masked, `add_lines`). act is relu
    on the crop and 0 on padding (`act`), so x stays zero off the crop."""
    def __init__(self, config, pooled, lined=None):
        super().__init__()
        c = config.channels
        self.conv1, self.norm1 = HexConv(c, c), MaskedNorm(c)
        self.conv2, self.norm2 = HexConv(c, c), MaskedNorm(c)
        self.pool = nn.Linear(2*c, c) if pooled else None
        self.line = LineConv(c, config.line_length) if (bool(config.line_length) if lined is None else lined) else None

    def forward(self, x, mask, ceiling, count, cells):
        y = self.norm1(self.conv1(x), mask, cells, ceiling)
        if self.pool is not None:
            fused = getattr(self.norm1, 'net_kernels', 'reference') == 'fused'
            y = act(y+self.pool(pool(y, count, None, fused))[:, :, None, None], ceiling)
        if self.line is not None:
            y = add_lines(self, y, mask)*mask
        return act(x+self.norm2(self.conv2(y), mask, cells), ceiling)


AUX_PREFIXES = ('aux_spatial.', 'short_value.')


class HexNet(nn.Module):
    """forward(planes [B, 8, S, S] float, mask [B, 1, S, S], aux=True) -> dict of float32 outputs:

    policy [B, S*S] logits; far [B] total logit of all far legal cells (hexcrop
    far mode); value_logit [B] win logit of the side to move, q = tanh(value_logit/2).
    With config.aux_heads and aux=True, also: short_value_logit [B] (side-to-move
    win logit of the searched root value 16 plies ahead); future [B, 2, S, S]
    logits that a cell is occupied after the next 6 / 20 placements;
    opponent_policy [B, S*S] logits of the improved policy recorded at the next ply.
    With future_target='masked', also future_masked [B,3,S,S] logits for empty/own/opponent at 20 placements.
    Aux heads share the policy's 1x1 hidden layer and the value's hidden layer.
    """
    def __init__(self, config=None, future_target='legacy', net_kernels='reference'):
        super().__init__()
        if future_target not in ('legacy', 'masked'):
            raise ValueError(f'Unknown future target: {future_target!r}')
        self.future_target = future_target
        self.config = c = config or HexNetConfig()
        if c.block not in ('pre', 'post'):
            raise ValueError(f'block must be pre or post, not {c.block!r}')
        if c.line_blocks:
            try:
                indices = line_indices(c.line_blocks)
            except ValueError:
                indices = None
            if indices is None or not indices <= set(range(c.blocks)) or not c.line_length:
                raise ValueError(f'line_blocks must list block indices below {c.blocks} with line_length > 0, '
                                 f'not {c.line_blocks!r}')
        self.lines = LineFeatures()
        self.stem = HexConv(FEATURES, c.channels)
        kind = PostBlock if c.block == 'post' else Block
        self.blocks = nn.ModuleList(kind(c, (i+1) % c.pool_every == 0, c.lined(i)) for i in range(c.blocks))
        self.norm = MaskedNorm(c.channels)
        self.policy_hidden = nn.Conv2d(c.channels, c.head_channels, 1)
        self.policy = nn.Conv2d(c.head_channels, 1, 1)
        self.far = nn.Linear(2*c.channels, 1)
        self.value_hidden = nn.Linear(2*c.channels, c.value_hidden)
        self.value = nn.Linear(c.value_hidden, 1)
        if c.aux_heads:
            self.aux_spatial = nn.Conv2d(c.head_channels, 3, 1)    # opponent policy, future 6, future 20
            self.short_value = nn.Linear(c.value_hidden, 1)
            if future_target == 'masked':
                self.future_masked = nn.Conv2d(c.head_channels, 3, 1)  # empty, own, opponent at 20 placements
        self.set_kernels(net_kernels)

    def set_kernels(self, mode):
        """Select execution only; parameter names, config, digest and checkpoints stay the same."""
        if mode not in ('reference', 'fused'):
            raise ValueError(f'Unknown net kernels: {mode!r}')
        self.net_kernels = mode
        for module in self.modules():
            if isinstance(module, (LineFeatures, LineConv, MaskedNorm, HexConv)):
                module.net_kernels = mode
        return self

    def forward(self, planes, mask, aux=True):
        count = mask.sum((2, 3), dtype=torch.float32)    # a bf16 sum rounds counts above 256
        cells = count.sum().clamp_min(1)
        count = count.clamp_min(1)  # empty batch-padding rows contribute no cells to normalization
        x = self.stem(torch.cat((planes, self.lines(planes[:, :1], planes[:, 1:2], mask)), 1)*mask)
        if self.net_kernels == 'fused':
            mask = mask.to(x.dtype)
        elif torch.is_grad_enabled() or not x.is_contiguous():
            # Full-size masks in x's memory format keep the elementwise passes vectorized.
            mask = torch.empty_like(x).copy_(mask.expand_as(x))
        else:
            # NCHW inference broadcasts over the outer channel dim at full speed; two fewer activations.
            mask = mask.to(x.dtype, memory_format=torch.contiguous_format)
        ceiling = torch.where(mask > 0, math.inf, 0).to(x.dtype)
        post = self.config.block == 'post'
        if post:  # `norm` normalizes the stem here instead of the trunk's output
            x = self.norm(x, mask, cells, ceiling)
        for block in self.blocks:
            x = block(x, mask, ceiling, count, cells)
        if not post:
            x = self.norm(x, mask, cells, ceiling)
        pooled = pool(x, count, fused=self.net_kernels == 'fused')
        hidden, value = F.relu(self.policy_hidden(x)), F.relu(self.value_hidden(pooled))
        out = dict(policy=self.policy(hidden).flatten(1).float(), far=self.far(pooled)[:, 0].float(),
                   value_logit=self.value(value)[:, 0].float())
        if aux and self.config.aux_heads:
            spatial = pointwise(self.aux_spatial, hidden).float()
            out.update(short_value_logit=self.short_value(value)[:, 0].float(), future=spatial[:, 1:],
                       opponent_policy=spatial[:, 0].flatten(1))
            if self.future_target == 'masked':
                out['future_masked'] = pointwise(self.future_masked, hidden).float()
        return out


def pointwise(conv, x):
    """The 1x1 Conv2d `conv` of x, run NCHW with NCHW weight strides: channels-last strides on either operand select
    cuDNN's NHWC kernels, whose weight gradient for three output channels is several times slower."""
    return F.conv2d(x.contiguous(), conv.weight.flatten(1)[:, :, None, None], conv.bias)


def action_logits(policy, far, cells, counts):
    """Logits of each sample's legal list [B, N] from flat crop logits [B, S*S].

    Far cells (index -1) share far - log(far count) when far is given and are
    excluded otherwise; padding beyond counts is excluded. Returns (logits with
    -inf on excluded entries, included mask).
    """
    valid = torch.arange(cells.shape[1], device=cells.device) < counts[:, None]
    far_cells = valid & (cells < 0)
    logits = policy.gather(1, cells.clamp_min(0))
    if far is None:
        valid = valid & ~far_cells
    else:
        logits = torch.where(far_cells, far[:, None]-far_cells.sum(1, keepdim=True).clamp_min(1).log(), logits)
    return logits.masked_fill(~valid, -math.inf), valid


def _weighted_mean(loss, weight):
    """Per-sample losses averaged with weights; weight None means all ones. Zero-weight rows contribute 0."""
    if weight is None:
        return loss.mean()
    return (weight*loss).sum()/weight.sum().clamp_min(1e-8)


def _cross_entropy(policy, far, cells, counts, target_probs, weight):
    return _weighted_mean(policy_row_losses(policy, far, cells, counts, target_probs), weight)


def policy_row_losses(policy, far, cells, counts, target_probs):
    """Per-row cross-entropy [B] of target_probs [B, N] (zero beyond counts) against the legal-set softmax;
    0 for a row with no included entry (e.g. only far cells without a far logit)."""
    logits, valid = action_logits(policy, far, cells, counts)
    log_probs = logits.log_softmax(1).masked_fill(~valid, 0)
    return -(target_probs*log_probs).sum(1)


def policy_loss(policy, far, cells, counts, target_probs, weight=None):
    """Weighted mean of policy_row_losses.

    cells/counts are hexcrop.batch outputs; far cells share the far logit.
    """
    return _cross_entropy(policy, far, cells, counts, target_probs, weight)


def opponent_policy_loss(opponent_policy, cells, counts, target_probs, weight=None):
    """Cross-entropy of the next ply's improved policy over that position's legal cells.

    cells [B, N] are flat indices in this sample's crop (-1 = outside the crop,
    excluded, so their target mass is dropped); weight 0 marks rows without a target.
    """
    return _cross_entropy(opponent_policy, None, cells, counts, target_probs, weight)


def value_loss(value_logit, target_p_win, weight=None):
    """Weighted BCE of a side-to-move win logit against soft targets in [0, 1]."""
    return _weighted_mean(F.binary_cross_entropy_with_logits(value_logit, target_p_win, reduction='none'), weight)


short_value_loss = value_loss


def future_loss(future, target, mask, weight=None):
    """BCE of future occupancy logits [B, 2, S, S] against targets in [0, 1], averaged over
    in-crop cells (mask [B, 1, S, S]) per sample and horizon, then weighted by `weight` [B, 2]."""
    loss = F.binary_cross_entropy_with_logits(future, target, reduction='none')*mask
    per = loss.sum((2, 3))/mask.sum((1, 2, 3)).clamp_min(1)[:, None]
    return _weighted_mean(per.reshape(-1), None if weight is None else weight.reshape(-1))


def masked_future_loss(future, target, planes, weight=None):
    """Three-class CE at 20 placements, averaged per row over currently empty in-crop cells.
    Classes are empty/own/opponent relative to the current mover; weight [B,1] excludes unknown horizons."""
    mask = (planes[:, 3] > 0) & (planes[:, 0] == 0) & (planes[:, 1] == 0)
    loss = F.cross_entropy(future, target.long(), reduction='none')
    per = (loss*mask).sum((1, 2))/mask.sum((1, 2)).clamp_min(1)
    return _weighted_mean(per, None if weight is None else weight.reshape(-1))


def memory_format(config, fused_cuda=False):
    """Activation layout: channels-last for the fused CUDA kernels (`fused_cuda`) and for a plain trunk; the reference
    line convolutions are matmuls that prefer NCHW."""
    return torch.contiguous_format if config.line_length and not fused_cuda else torch.channels_last


def saved_config(config):
    """asdict(config) without block 'pre' or an empty line_blocks, so networks keep the config, and digest, they had
    before those fields existed."""
    out = asdict(config)
    if out.get('block') == 'pre':
        del out['block']
    if not out.get('line_blocks'):
        out.pop('line_blocks', None)
    return out


def model_digest(model):
    digest = hashlib.sha256(json.dumps(saved_config(model.config), sort_keys=True).encode())
    if model.future_target != 'legacy':
        digest.update(model.future_target.encode())
    for name, tensor in model.state_dict().items():
        digest.update(name.encode()+str(tensor.dtype).encode()+str(tuple(tensor.shape)).encode())
        digest.update(tensor.detach().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def save_model(path, model):
    save_file(path, dict(schema=SCHEMA, config=saved_config(model.config), future_target=model.future_target,
                         state=model.state_dict()))


def save_file(path, data):
    """torch.save via a sibling temporary file and os.replace, so readers never see a partial checkpoint."""
    path = Path(path)
    pending = path.with_name(path.name+'.tmp')
    torch.save(data, pending)
    for attempt in range(8):
        try:
            os.replace(pending, path)
            return
        except PermissionError:     # Windows: a reader briefly holds the old file open
            if os.name != 'nt' or attempt == 7:
                raise
            time.sleep(.05*(attempt+1))


def load_model(path, device='cpu', future_target=None, net_kernels='reference'):
    """Load the saved mode by default; an explicit mode switch keeps shared/legacy weights and adds a fresh head.
    A hexnet2 checkpoint returns its HexNet2, which has the same evaluator interface."""
    data = torch.load(path, map_location=device, weights_only=True)
    if data.get('schema') == 'hexo-strip-policy-value-v1':
        import hexnet2
        return hexnet2.from_checkpoint(data, device, net_kernels)
    if data.get('schema') != SCHEMA:
        raise ValueError(f'{path} is not a {SCHEMA} checkpoint')
    saved_target = data.get('future_target', 'legacy')
    model = HexNet(HexNetConfig(**data['config']), future_target or saved_target, net_kernels)
    state = data['state']
    if saved_target == 'masked' and model.future_target == 'legacy':
        state = {k: v for k, v in state.items() if not k.startswith('future_masked.')}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if saved_target == 'legacy' and model.future_target == 'masked':
        missing = [k for k in missing if not k.startswith('future_masked.')]
    missing = [k for k in missing if not k.startswith(AUX_PREFIXES)]
    if missing or unexpected:
        raise ValueError(f'{path} does not match its config: missing {missing}, unexpected {unexpected}')
    return model.to(device)


def staging_buffer(buffers, key, rows, shape, dtype, pin):
    """The first `rows` rows of the host buffer buffers[key] [capacity, *shape]: one reusable (pinned) staging
    buffer per key, reallocated when it holds fewer rows. Pinned blocks are rounded up to a power of two by
    torch's host allocator, so a pinned buffer takes every row that fits in its block."""
    buffer = buffers.get(key)
    if buffer is None or buffer.shape[0] < rows:
        row = math.prod(shape)*dtype.itemsize
        capacity = max(rows, (1 << (rows*row-1).bit_length())//row) if pin else rows
        buffer = buffers[key] = torch.empty((capacity, *shape), dtype=dtype, pin_memory=pin)
    return buffer[:rows]


def vram():
    """This process's CUDA caching allocator in MB, {'allocated_mb', 'reserved_mb'}, or None before CUDA is used.
    The CUDA context (about 0.3 GB) comes on top of reserved."""
    if not torch.cuda.is_initialized():
        return None
    return dict(allocated_mb=round(torch.cuda.memory_allocated()/2**20), reserved_mb=round(torch.cuda.memory_reserved()/2**20))


def graph_class():
    """The CUDA graph backend: hexnet_graphs.ActorGraph, or with HEXO_TENSORRT=1 the experimental
    hexnet_tensorrt.TensorRTGraph."""
    if os.environ.get('HEXO_TENSORRT') == '1':
        from hexnet_tensorrt import TensorRTGraph
        return TensorRTGraph
    from hexnet_graphs import ActorGraph
    return ActorGraph


class DenseEvaluator:
    """Frozen bf16 evaluator with the NeuralEvaluator contract consumed by neural_search. With HEXO_STRIP=1 a HexNet with
    fused kernels on CUDA runs as the hexnet2 network that computes the same function.

    evaluate(histories) returns, in input order, dicts with 'actions' int64 [N, 2]
    in native legal order, 'logits' float32 [N], 'q' float32 [N] (V(s) broadcast),
    'player', 'remaining' and 'model_version'. With `flat`, batches packed by the native search queues
    (native_dense.submit) run on hexnet_flat's kernels.
    """
    def __init__(self, model, device='cuda', model_version=None, max_batch=512, cuda_graphs=False, flat=False):
        model = copy.deepcopy(model).requires_grad_(False)
        self.model_version = model_version or model_digest(model)
        self.device = torch.device(device)
        self.cuda = self.device.type == 'cuda'
        if self.cuda and model.net_kernels == 'fused' and os.environ.get('HEXO_STRIP') == '1':
            import hexnet2    # the same function on faster kernels
            if hexnet2.convertible(model):
                model = hexnet2.convert(model).requires_grad_(False).set_kernels('fused')
        self.memory_format = memory_format(model.config, self.cuda and model.net_kernels == 'fused')
        self.model = model.to(self.device, memory_format=self.memory_format).eval()
        self.max_batch = max_batch
        self.staging = {}
        self.free = []  # staging sets of finished split forwards; one in flight keeps its own until it is collected
        self.graph = None
        if cuda_graphs and self.cuda and not hasattr(model, 'launch'):    # hexnet2 prepares its own launches
            self.graph = graph_class()(self.model)
        self.flat = None
        if flat and self.cuda:
            from hexnet_flat import Engine
            self.flat = Engine(self.model, self.device)

    def predict(self, planes):
        with torch.autocast(self.device.type, torch.bfloat16, enabled=self.cuda):
            return self.graph(planes) if self.graph is not None else self.model(planes, planes[:, 3:4], aux=False)

    def copy_predictions(self, planes, destination):
        """Write one packed batch; CUDA callers own and fence the host destination."""
        if self.cuda and callable(getattr(self.graph, 'copy_predictions', None)):
            self.graph.copy_predictions(planes, destination)
        else:
            out = self.predict(planes)
            destination.copy_(torch.cat((out['policy'], out['far'][:, None],
                                        out['value_logit'][:, None]), 1), non_blocking=True)

    @torch.inference_mode()
    def evaluate_leaves(self, leaves):
        from neural_search import native
        return self.evaluate(hexcrop.encode_leaves(native, leaves, rectangular=True))

    @torch.inference_mode()
    def evaluate(self, histories):
        samples = [h if isinstance(h, hexcrop.Sample) else hexcrop.encode(h, rectangular=True) for h in histories]
        result = [None]*len(samples)
        for shape, indices in hexcrop.group_by_shape(samples).items():
            for start in range(0, len(indices), self.max_batch):
                chunk = indices[start:start+self.max_batch]
                host = staging_buffer(self.staging, shape, len(chunk), (len(hexcrop.PLANES), *shape), torch.uint8, self.cuda)
                np.stack([samples[i].planes for i in chunk], out=host.numpy())
                x = host.to(self.device, non_blocking=True)
                if not (self.cuda and callable(getattr(self.graph, 'copy_predictions', None))):
                    x = x.to(memory_format=self.memory_format, dtype=torch.bfloat16 if self.cuda else torch.float32)
                out = self.predict(x)
                packed = (out['packed'] if 'packed' in out else torch.cat((out['policy'], out['far'][:, None], out['value_logit'][:, None]), 1)).cpu().numpy()
                if not np.isfinite(packed).all():
                    raise FloatingPointError('Nonfinite dense model predictions')
                for row, i in zip(packed, chunk):
                    s = samples[i]
                    logits = row[np.maximum(s.cells, 0)]
                    if s.far:
                        logits[s.cells < 0] = row[-2]-np.log(s.far)
                    result[i] = dict(actions=s.actions, logits=logits,
                                     q=np.full(len(logits), np.tanh(row[-1]/2), np.float32),
                                     player=s.player, remaining=s.remaining, model_version=self.model_version)
        return result
