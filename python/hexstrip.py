"""Strip batches of hex boards and the residual block of hexnet2: a PyTorch reference and fused CUDA kernels.

A Strip packs samples of one width and any heights into N = rows*width cells, stacked vertically, instead of padding
them to one canvas. Activations are [N, channels]. The last column and the last row of every sample are padding, so
hex neighbours are fixed linear offsets and the kernels test no edges (hexstrip.cu).

block() is the pre-activation block of hexnet with its batch norms folded into channel scales and biases:
    y = conv1(relu(x*scale1 + bias1)*mask), plus in a pooled block a sample bias, linear in the mean and max of relu(y)
    z = v + line(v), v = y*mask
    out = x + conv2(relu(z*scale2 + bias2)*mask)
On CUDA with bf16 activations it runs as three to five kernels forward and seven to ten backward; every other device
or dtype uses the reference, which defines the function and its gradient.
"""
import functools
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

TAPS = ((-1, 0), (-1, 1), (0, -1), (0, 0), (0, 1), (1, -1), (1, 0))    # (dy, dx); tap 6-t is opposite to tap t
AXES = ((1, 0), (0, 1), (1, -1))    # (dx, dy)
REACH = 5    # a line covers the cells at -REACH..REACH along each axis: every six-window through its centre
OWN, OPPONENT, LEGAL, CROP, TURN, PREVIOUS, TWO = 1, 2, 4, 8, 16, 32, 64    # bits of a cell code
INPUTS = 32    # channels of features()
SLABS = 16     # independent partial sums of a weight gradient; more would only cost memory


class Layout:
    """Where the samples of a strip lie: `heights` rows each (the last one padding) of `width` cells (the last one padding).

    rows int32 [R, 4]: the row's sample, the lowest and highest row offset within REACH that stay inside the sample, 0;
    first int32 [samples+1]: the first cell of every sample."""

    def __init__(self, heights, width, device='cpu'):
        heights = np.asarray(heights, np.int64)
        start = np.concatenate(([0], heights.cumsum()))
        sample, row = np.repeat(np.arange(len(heights)), heights), np.arange(start[-1])
        rows = np.stack((sample, np.maximum(-REACH, start[sample]-row), np.minimum(REACH, start[sample+1]-1-row),
                         np.zeros_like(row)), 1)
        self.samples, self.width, self.cells = len(heights), width, int(start[-1])*width
        self.rows = torch.from_numpy(rows.astype(np.int32)).to(device, non_blocking=True)
        self.first = torch.from_numpy((start*width).astype(np.int32)).to(device, non_blocking=True)

    @functools.cached_property
    def sample(self):
        """The sample of every cell, int64 [N]."""
        return self.rows[:, 0].long().repeat_interleave(self.width, output_size=self.cells)

    @functools.cached_property
    def neighbours(self):
        """[N, 7] cell under each tap, N outside the strip."""
        p = torch.arange(self.cells, device=self.rows.device)[:, None]
        q = p+torch.tensor([dy*self.width+dx for dy, dx in TAPS], device=p.device)
        return torch.where((q >= 0) & (q < self.cells), q, self.cells)

    @functools.cached_property
    def lines(self):
        """[N, 3, 11] cell under each line tap, N outside the sample."""
        p = torch.arange(self.cells, device=self.rows.device)
        x, reach = p % self.width, self.rows[p//self.width]
        out = torch.full((self.cells, len(AXES), 2*REACH+1), self.cells, device=p.device)
        for a, (dx, dy) in enumerate(AXES):
            for d in range(-REACH, REACH+1):
                inside = (x+d*dx >= 0) & (x+d*dx < self.width) & (d*dy >= reach[:, 1]) & (d*dy <= reach[:, 2])
                out[:, a, d+REACH] = torch.where(inside, p+d*(dx+dy*self.width), self.cells)
        return out


class Strip:
    """Boards on a Layout: codes uint8 [N] (the bits above). count [samples] divides pooled sums; by default it is the
    number of cells inside each crop, at least 1."""

    def __init__(self, layout, codes, count=None):
        self.layout, self.codes = layout, codes
        self.mask = (codes & CROP).ne(0).to(torch.uint8)
        if count is None:
            count = torch.zeros(layout.samples, device=codes.device).index_add_(0, layout.sample, self.mask.float()).clamp_min(1)
        self.count = count

    def __len__(self):
        return self.layout.cells


# Reference operations: differentiable, any device and dtype.

def _padded(x):
    return torch.cat((x, x.new_zeros(1, x.shape[1])))


def conv_reference(strip, x, weight):
    """weight [CO, 7, CI] over x [N, CI], which is zero on padding."""
    x = _padded(x)
    return sum(x[strip.layout.neighbours[:, t]] @ weight[:, t].T for t in range(len(TAPS)))


def line_reference(strip, v, taps):
    """v + the depthwise line convolutions taps [C, 3, 11] of v, which is zero on padding."""
    x = _padded(v)
    return v+sum(x[strip.layout.lines[:, a, i]]*taps[:, a, i] for a in range(len(AXES)) for i in range(2*REACH+1))


def pool_reference(strip, y):
    """[samples, 2C]: mean and max of relu(y) over the crop."""
    y, sample, samples = F.relu(y)*strip.mask[:, None], strip.layout.sample, strip.layout.samples
    total = y.new_zeros(samples, y.shape[1]).index_add(0, sample, y)
    top = y.new_zeros(samples, y.shape[1]).index_reduce(0, sample, y, 'amax')
    return torch.cat((total/strip.count[:, None], top), 1)


def block_reference(strip, x, scale1, bias1, weight1, taps, pool_weight, pool_bias, scale2, bias2, weight2, *, store=None,
                    middle=False):
    """The block's definition, or its z with `middle`. `store` is applied to every stored activation (tests round them
    like the kernels)."""
    store, mask = store or (lambda v: v), strip.mask[:, None]
    y = store(conv_reference(strip, store(F.relu(x*scale1+bias1)*mask), weight1))
    if pool_weight is not None:
        y = store(y+F.linear(pool_reference(strip, y), pool_weight, pool_bias)[strip.layout.sample])
    z = store(line_reference(strip, y*mask, taps))
    return z if middle else store(x+conv_reference(strip, store(F.relu(z*scale2+bias2)*mask), weight2))


def features_reference(strip):
    """[N, INPUTS] input channels; hexstrip.cu documents them."""
    codes, n, device = strip.codes.long(), len(strip), strip.codes.device
    bit = lambda b: (codes & b).ne(0)
    out = torch.zeros(n, INPUTS, device=device)
    for i, b in enumerate((OWN, OPPONENT, LEGAL, CROP)):
        out[:, i] = bit(b)
    out[:, 4], out[:, 5], out[:, 6], out[:, 7] = ~bit(TWO), bit(TWO), bit(TURN), bit(PREVIOUS)
    stones = [_padded(bit(b).long()[:, None])[:, 0] for b in (OWN, OPPONENT, CROP)]
    best = []
    windows = torch.zeros(n, 2, 4, device=device)
    for a in range(len(AXES)):
        own, theirs, inside = (s[strip.layout.lines[:, a]].unfold(1, 6, 1).sum(2) for s in stones)    # [N, 6 windows]
        for side, (mine, other) in enumerate(((own, theirs), (theirs, own))):
            live = (inside == 6) & (other == 0)
            best.append(torch.where(live, mine, 0).amax(1))
            for k in range(4):
                windows[:, side, k] += (live & (mine >= k+2)).sum(1)
    best = torch.stack(best, 1)
    out[:, 8:11], out[:, 11:14] = best[:, ::2]/6, best[:, 1::2]/6
    most = torch.stack((best[:, ::2].amax(1), best[:, 1::2].amax(1)), 1)
    empty = ~(bit(OWN) | bit(OPPONENT))
    out[:, 14:16], out[:, 16:18] = (most >= 4)*empty[:, None], (most >= 5)*empty[:, None]
    out[:, 18:26] = windows.flatten(1)/18
    return out*strip.mask[:, None]


# Fused operations: CUDA, bf16 activations, fp32 parameters. Launches follow PyTorch's current stream, so temporaries
# may be released as soon as the launch returns.

@functools.lru_cache(None)
def kernel(name, **constants):
    import hexcuda
    source = Path(__file__).with_name('hexstrip.cu').read_text(encoding='utf-8')
    return hexcuda.Module(source, **{name.upper().replace('_', ''): 1}, **constants).kernel(name)


def fused(x):
    return x.is_cuda and x.dtype == torch.bfloat16


def _ceil(a, b):
    return -(-a//b)


@functools.lru_cache(None)
def _pack_index(outputs, inputs, device):
    """Positions in a flat [CO, 7, CI] weight of the entries of its packed form [CO/16, CI/16, 7, 32 lanes, 4, 2]."""
    o, c, t, lane, r, h = torch.meshgrid(*(torch.arange(n, device=device) for n in (outputs//16, inputs//16, 7, 32, 4, 2)),
                                         indexing='ij')
    # The b fragments of mma.m16n8k16 (hexstrip.cu): register r covers output columns (r//2)*8+lane//4 and the input
    # rows (r%2)*8+2*(lane%4) (low half) and the next one (high half).
    o = o*16+(r//2)*8+lane//4
    c = c*16+(r % 2)*8+2*(lane % 4)+h
    return ((o*7+t)*inputs+c).flatten()


def pack(weight):
    """A [CO, 7, CI] weight as the bf16 fragments `conv` reads."""
    outputs, _, inputs = weight.shape
    return weight.reshape(-1)[_pack_index(outputs, inputs, weight.device)].to(torch.bfloat16)


def pack_transposed(weight):
    """The weight of the transposed convolution (its input gradient), packed."""
    return pack(weight.permute(2, 1, 0).flip(1))


def pack_taps(taps):
    """Line taps [C, 3, 11] as the [3, 11, C] array `line` reads."""
    return taps.permute(1, 2, 0).contiguous()


def _outputs_per_block(channels):
    return next(n for n in (80, 64, 48, 32) if channels % n == 0)


def _conv(strip, x, packed, outputs, *, scale=None, bias=None, add=None, forward_input=None):
    """Y [N, outputs]; with forward_input also the per-channel partial sums [parts, 2, outputs] (hexstrip.cu)."""
    n, inputs = x.shape
    outs, back = _outputs_per_block(outputs), forward_input is not None
    run = kernel('conv', CI=inputs, CO=outputs, CELLS=128, OUTS=outs, PASS=32, INPUT=int(scale is not None and not back),
                 OUTPUT=2*back+(add is not None))
    y = torch.empty((n, outputs), device=x.device, dtype=torch.bfloat16)
    blocks = _ceil(n, 128)
    partial = torch.empty((blocks*2, 2, outputs), device=x.device) if back else None
    run((outputs//outs, blocks), (2*outs*2,), x, strip.mask, scale, bias, packed, add, forward_input, partial, y,
        n, strip.layout.width)
    return (y, partial) if back else y


def conv(strip, x, packed, outputs, scale=None, bias=None, add=None):
    """Convolution of x, or of relu(x*scale + bias)*mask, plus `add`."""
    return _conv(strip, x, packed, outputs, scale=scale, bias=bias, add=add)


def conv_input_grad(strip, grad, packed, x, scale, bias, add=None):
    """(input gradient plus `add`, scale gradient, bias gradient) of conv(strip, x, _, _, scale, bias) for the output
    gradient `grad`; `packed` is pack_transposed(weight)."""
    out, partial = _conv(strip, grad, packed, x.shape[1], scale=scale, bias=bias, add=add, forward_input=x)
    bias_grad, scale_grad = partial.sum(0)
    return out, scale_grad, bias_grad


def conv_weight_grad(strip, x, grad, scale=None, bias=None):
    """[CO, 7, CI] weight gradient of conv for the output gradient `grad`, zero on padding."""
    (n, inputs), outputs = x.shape, grad.shape[1]
    chunk = 32
    ring = 1 << (chunk+2*strip.layout.width).bit_length()
    groups = 2 if inputs % 64 == 0 and ring <= 256 else 1    # shared memory
    slab = max(1, _ceil(n, SLABS*chunk))*chunk
    slabs = _ceil(n, slab)
    run = kernel('wgrad', CI=inputs, CO=outputs, GROUPS=groups, CHUNK=chunk, RING=ring, INPUT=int(scale is not None))
    partial = torch.empty((slabs, outputs, 7, inputs), device=x.device)
    run((inputs//(32*groups), outputs//32, slabs), (7*groups*32,), x, strip.mask, scale, bias, grad, partial, n,
        strip.layout.width, slab)
    return partial.sum(0)


def _line_rows(width):
    """Rows of a line tile: it and its halo must fit in 48 KB of shared memory."""
    rows = next((r for r in (16, 8, 4, 2) if (r+2*REACH)*(width+4)*32 <= 48*1024), None)
    if rows is None:
        raise ValueError(f'Strips of width {width} are too wide for the fused line kernels')
    return rows


def _line(strip, y, taps, shift=None, reverse=False):
    n, c = y.shape
    rows, tile = n//strip.layout.width, _line_rows(strip.layout.width)
    run = kernel('line', C=c, WIDTH=strip.layout.width, ROWS=tile, BIAS=int(shift is not None), REVERSE=int(reverse))
    z = torch.empty_like(y)
    run((c//16, _ceil(rows, tile)), (tile*32,), y, strip.mask, strip.layout.rows, shift, taps, z, rows)
    return z


def line(strip, y, taps, shift=None):
    """v + line(v) for v = (y + shift[sample])*mask; taps from pack_taps, shift [samples, C]."""
    return _line(strip, y, taps, shift)


def line_input_grad(strip, grad, taps):
    """The gradient of line for v, masked; taps from pack_taps, `grad` zero on padding."""
    return _line(strip, grad, taps, reverse=True)


def line_taps_grad(strip, y, grad, shift=None):
    n, c = y.shape
    rows, tile = n//strip.layout.width, _line_rows(strip.layout.width)
    tiles = max(1, _ceil(rows, tile*32))
    slabs = _ceil(rows, tile*tiles)
    run = kernel('line_grad', C=c, WIDTH=strip.layout.width, ROWS=tile, BIAS=int(shift is not None))
    partial = torch.empty((slabs*4, 3, 11, c), device=y.device)
    run((c//16, slabs), (384,), y, strip.mask, strip.layout.rows, shift, grad, partial, rows, tiles)
    return partial.sum(0).permute(2, 0, 1)


def pool(strip, y):
    """(mean and max of relu(y) over the crop [samples, 2C], the number of cells holding each max [samples, C])."""
    c = y.shape[1]
    out, ties = torch.empty((strip.layout.samples, 2*c), device=y.device), torch.empty((strip.layout.samples, c), device=y.device)
    kernel('pool', C=c, MAX=1)((c//32, strip.layout.samples), (128,), y, strip.mask, strip.layout.first, strip.count, out, ties)
    return out, ties


def sample_sum(strip, x):
    """[samples, C] sums of x over the crop."""
    c = x.shape[1]
    out = torch.empty((strip.layout.samples, c), device=x.device)
    kernel('pool', C=c, MAX=0)((c//32, strip.layout.samples), (128,), x, strip.mask, strip.layout.first, None, out, None)
    return out


def add_pool_grad(strip, y, stats, ties, grad, out):
    """out += the gradient of pool for y, given `grad` [samples, 2C] of its statistics."""
    n, c = y.shape
    kernel('pool_grad', C=c)((_ceil(n*(c//8), 256),), (256,), y, strip.mask, strip.layout.rows, strip.count, stats, ties,
                             grad, out, n, strip.layout.width)


class _Block(torch.autograd.Function):
    @staticmethod
    def forward(ctx, strip, x, scale1, bias1, weight1, taps, pool_weight, pool_bias, scale2, bias2, weight2):
        c = x.shape[1]
        stats = ties = shift = None
        y = conv(strip, x, pack(weight1), c, scale1, bias1)
        if pool_weight is not None:
            stats, ties = pool(strip, y)
            shift = F.linear(stats, pool_weight, pool_bias)
        z = line(strip, y, pack_taps(taps), shift)
        out = conv(strip, z, pack(weight2), c, scale2, bias2, add=x)
        ctx.strip = strip
        ctx.save_for_backward(x, y, z, stats, ties, shift, scale1, bias1, weight1, taps, pool_weight, scale2, bias2, weight2)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        strip = ctx.strip
        x, y, z, stats, ties, shift, scale1, bias1, weight1, taps, pool_weight, scale2, bias2, weight2 = ctx.saved_tensors
        d_weight2 = conv_weight_grad(strip, z, grad, scale2, bias2)
        d_z, d_scale2, d_bias2 = conv_input_grad(strip, grad, pack_transposed(weight2), z, scale2, bias2)
        d_taps = line_taps_grad(strip, y, d_z, shift)
        d_y = line_input_grad(strip, d_z, pack_taps(taps))
        del d_z
        d_pool_weight = d_pool_bias = None
        if pool_weight is not None:
            d_pool_bias = sample_sum(strip, d_y)    # per sample here: the gradient of shift
            d_pool_weight = d_pool_bias.T @ stats
            add_pool_grad(strip, y, stats, ties, d_pool_bias @ pool_weight, d_y)
            d_pool_bias = d_pool_bias.sum(0)
        d_weight1 = conv_weight_grad(strip, x, d_y, scale1, bias1)
        d_x, d_scale1, d_bias1 = conv_input_grad(strip, d_y, pack_transposed(weight1), x, scale1, bias1, add=grad)
        return (None, d_x, d_scale1, d_bias1, d_weight1, d_taps, d_pool_weight, d_pool_bias, d_scale2, d_bias2, d_weight2)


def pack_block(scale1, bias1, weight1, taps, pool_weight, pool_bias, scale2, bias2, weight2):
    """The parameters of a frozen block as frozen_block takes them."""
    return scale1, bias1, pack(weight1), pack_taps(taps), pool_weight, pool_bias, scale2, bias2, pack(weight2)


def frozen_block(strip, x, scale1, bias1, weight1, taps, pool_weight, pool_bias, scale2, bias2, weight2):
    """The fused block for inference, with pack_block's parameters."""
    c = x.shape[1]
    y = conv(strip, x, weight1, c, scale1, bias1)
    shift = None if pool_weight is None else F.linear(pool(strip, y)[0], pool_weight, pool_bias)
    return conv(strip, line(strip, y, taps, shift), weight2, c, scale2, bias2, add=x)


class _Stem(torch.autograd.Function):
    """conv of the input features, which need no gradient."""
    @staticmethod
    def forward(ctx, strip, x, weight):
        ctx.strip = strip
        ctx.save_for_backward(x)
        return conv(strip, x, pack(weight), len(weight))

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        return None, None, conv_weight_grad(ctx.strip, ctx.saved_tensors[0], grad)


class _Pool(torch.autograd.Function):
    @staticmethod
    def forward(ctx, strip, y):
        stats, ties = pool(strip, y)
        ctx.strip = strip
        ctx.save_for_backward(y, stats, ties)
        return stats

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        y, stats, ties = ctx.saved_tensors
        out = torch.zeros_like(y)
        add_pool_grad(ctx.strip, y, stats, ties, grad, out)
        return None, out


class _Activate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, strip, x, scale, bias):
        n, c = x.shape
        out = torch.empty_like(x)
        kernel('activate', C=c, BACK=0)((_ceil(n*(c//8), 256),), (256,), x, strip.mask, scale, bias, None, None, out, n)
        ctx.strip = strip
        ctx.save_for_backward(x, scale, bias)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        x, scale, bias = ctx.saved_tensors
        n, c = x.shape
        blocks = _ceil(n, 2048)
        out, partial = torch.empty_like(x), torch.empty((blocks*8, 2, c), device=x.device)
        kernel('activate', C=c, BACK=1)((c//8, blocks), (256,), x, ctx.strip.mask, scale, bias, grad, partial, out, n)
        d_bias, d_scale = partial.sum(0)
        return None, out, d_scale, d_bias


# Dispatching operations used by hexnet2.

def features(strip, dtype=torch.bfloat16):
    if not strip.codes.is_cuda or dtype != torch.bfloat16:
        return features_reference(strip).to(dtype)
    n = len(strip)
    out = torch.empty((n, INPUTS), device=strip.codes.device, dtype=dtype)
    kernel('features')((_ceil(n, 128),), (128,), strip.codes, out, n, strip.layout.width)
    return out


def stem(strip, x, weight):
    """conv of features(strip) with weight [C, 7, INPUTS]."""
    return _Stem.apply(strip, x, weight) if fused(x) else conv_reference(strip, x, weight)


def block(strip, x, *parameters):
    """The residual block; parameters as in block_reference."""
    return _Block.apply(strip, x, *parameters) if fused(x) else block_reference(strip, x, *parameters)


def activate(strip, x, scale, bias):
    """relu(x*scale + bias)*mask."""
    return _Activate.apply(strip, x, scale, bias) if fused(x) else F.relu(x*scale+bias)*strip.mask[:, None]


def pooled(strip, y):
    """[samples, 2C] fp32 mean and max of relu(y) over the crop."""
    return _Pool.apply(strip, y) if fused(y) else pool_reference(strip, y)
