"""Strip batches of hex boards and the residual block of hexnet2: a PyTorch reference and fused CUDA kernels.

A Strip packs samples of one width and any heights into N = rows*width cells, stacked vertically, instead of padding
them to one canvas. Activations are [N, channels]. The last column and the last row of every sample are padding, so
hex neighbours are fixed linear offsets and the kernels test no edges (hexstrip.cu).

block() is the pre-activation block of hexnet with its batch norms folded into channel scales and biases:
    y = conv1(relu(x*scale1 + bias1)*mask), plus in a pooled block a sample bias, linear in the mean and max of relu(y)
    z = v + line(v), v = y*mask
    out = x + conv2(relu(z*scale2 + bias2)*mask)
On CUDA with bf16 activations it runs as three to five kernels forward and seven to ten backward; every other device
or dtype uses the reference, which defines the function and its gradient. The kernels multiply in fp16. Its range is
small, so every kernel that reads a gradient also takes its peak (`peak`, or recorded by the kernel that wrote it) and
scales by a power of two: results do not depend on the size of the loss. Frozen networks (frozen_block) store fp16
activations, which are more exact and need fewer conversions.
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
HEAD = 32                         # channels of an attention head
WAVES = (4., 8., 16., 32., 64.)    # wavelengths of its position code in cells
INPUTS = 32    # channels of features()
SLABS = 16     # independent partial sums of a weight gradient; more would only cost memory
SHARED = 48*1024    # bytes of shared memory a CUDA block may use


def band(width):
    """The rows a line kernel takes at once, as many as their TILE (hexstrip.cu) fits in shared memory; 0 for strips too wide."""
    return next((r for r in (16, 8, 4) if ((r+2*REACH)*(width+4)+8)*32 <= SHARED), 0)


class Layout:
    """Where the samples of a strip lie: `heights` rows each (the last one padding) of `width` cells (the last one padding).

    rows int32 [R, 4]: the row's sample, the lowest and highest row offset within REACH that stay inside the sample, and
    its place in the sample;
    first int32 [samples+1]: the first cell of every sample;
    tiles int32 [T, 4]: runs of at most `band` rows of one sample: the first row, the sample, its first row and its end."""

    def __init__(self, heights, width, device='cpu'):
        heights = np.asarray(heights, np.int64)
        start = np.concatenate(([0], heights.cumsum()))
        sample, row = np.repeat(np.arange(len(heights)), heights), np.arange(start[-1])
        self.band = band(width)
        counts = -(-heights//self.band) if self.band else np.zeros_like(heights)
        owner = np.repeat(np.arange(len(heights)), counts)
        tile = np.arange(len(owner))-np.repeat(counts.cumsum()-counts, counts)
        tiles = np.stack((start[owner]+tile*self.band, owner, start[owner], start[owner+1]), 1)
        rows = np.stack((sample, np.maximum(-REACH, start[sample]-row), np.minimum(REACH, start[sample+1]-1-row),
                         row-start[sample]), 1)
        self.samples, self.width, self.cells = len(heights), width, int(start[-1])*width
        self.rows = torch.from_numpy(rows.astype(np.int32)).to(device, non_blocking=True)
        self.first = torch.from_numpy((start*width).astype(np.int32)).to(device, non_blocking=True)
        self.tiles = torch.from_numpy(tiles.astype(np.int32)).to(device, non_blocking=True)

    @functools.cached_property
    def squares(self):
        """int32 [T, 4] runs of at most 64 cells of one sample: the first cell, their number, the sample, 0."""
        return _runs(np.diff(self.first.cpu().numpy()), self.first.cpu().numpy(), self.first.device)

    @functools.cached_property
    def sample(self):
        """The sample of every cell, int64 [N]."""
        return self.rows[:, 0].long().repeat_interleave(self.width, output_size=self.cells)

    def total(self, x, how='sum'):
        """[samples, ...] the sum, or the 'max', of x [N, ...] over the cells of every sample. On CUDA it takes a fraction of
        the time of index_add, whose atomic additions to a few rows wait for each other."""
        return torch.segment_reduce(x, how, offsets=self.first, axis=0, unsafe=True)    # unsafe: skips a check that waits for the GPU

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


def _runs(sizes, starts, device, step=64):
    """Tiles[t] = (start + k*step, at most step, owner, 0) covering `sizes[owner]` places from `starts[owner]` on."""
    counts = -(-sizes//step)
    owner = np.repeat(np.arange(len(sizes)), counts)
    offset = (np.arange(len(owner))-np.repeat(counts.cumsum()-counts, counts))*step
    tiles = np.stack((starts[owner]+offset, np.minimum(step, sizes[owner]-offset), owner, np.zeros_like(owner)), 1)
    return torch.from_numpy(tiles.astype(np.int32)).to(device)


class Strip:
    """Boards on a Layout: codes uint8 [N] (the bits above). count [samples] divides pooled sums; by default it is the
    number of cells inside each crop, at least 1."""

    def __init__(self, layout, codes, count=None):
        self.layout, self.codes = layout, codes
        self.mask = (codes & CROP).ne(0).to(torch.uint8)
        if count is None:
            count = layout.total(self.mask.float()).clamp_min(1)
        self.count = count

    def __len__(self):
        return self.layout.cells

    @functools.cached_property
    def stones(self):
        """(tokens int32 [N], count int32 [samples]): the cells with stones, sample s's from layout.first[s] on. CUDA only."""
        layout = self.layout
        cells, count = (torch.empty(n, dtype=torch.int32, device=self.codes.device) for n in (layout.cells, layout.samples))
        kernel('tokens')((layout.samples,), (256,), self.codes, layout.first, cells, count, OWN | OPPONENT)
        return cells, count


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


def rotary(strip, x, sign=1.):
    """The position code of attention: channel pair j < 15 of every head turns by the cell's column, row or their sum (its
    place along the three hex axes) for j % 3 = 0, 1, 2, at wavelength WAVES[j // 3]."""
    p = torch.arange(len(strip), device=x.device)
    column, row = p % strip.layout.width, strip.layout.rows[p//strip.layout.width, 3]
    place = torch.stack((column, row, column+row), 1).to(x.dtype)
    angle = sign*2*np.pi*place[:, None]/torch.tensor(WAVES, device=x.device, dtype=x.dtype)[:, None]
    angle = F.pad(angle.flatten(1), (0, 1))[:, None]
    a, b = x.view(len(x), -1, HEAD//2, 2).unbind(-1)
    return torch.stack((a*angle.cos()-b*angle.sin(), a*angle.sin()+b*angle.cos()), -1).flatten(1)


def attention_reference(strip, x, scale, bias, query, key, value, out):
    """x + the attention of every cell to the stones of its board: heads of HEAD channels over (x*scale + bias)*mask,
    matrices [C, C]."""
    h = (x*scale+bias)*strip.mask[:, None]
    q, k, v = (y.view(len(x), -1, HEAD) for y in (rotary(strip, h @ query.T), rotary(strip, h @ key.T), h @ value.T))
    stone, first, parts = (strip.codes & (OWN | OPPONENT)).ne(0), strip.layout.first.tolist(), []
    for a, b in zip(first, first[1:]):
        at = a+stone[a:b].nonzero()[:, 0]
        weight = torch.einsum('ihc,jhc->hij', q[a:b], k[at])/HEAD**.5
        parts.append(torch.einsum('hij,jhc->ihc', weight.softmax(2), v[at]).flatten(1))
    return x+torch.cat(parts) @ out.T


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


# Fused operations: CUDA, bf16 activations, fp32 parameters; those of a forward pass also take fp16 activations. Launches
# follow PyTorch's current stream, so temporaries may be released as soon as the launch returns.

@functools.lru_cache(None)
def kernel(name, **constants):
    import hexcuda
    flag = name.upper().replace('_', '')
    return hexcuda.Module(source(flag), **{flag: 1}, **constants).kernel(name)


@functools.lru_cache(None)
def source(flag):
    """hexstrip.cu without the sections of other kernels, so that changing one kernel recompiles that one alone."""
    out, depth, wanted = [], 0, True
    for line in Path(__file__).with_name('hexstrip.cu').read_text(encoding='utf-8').splitlines():
        depth += line.startswith('#if')
        if depth == 1 and line.startswith(('#ifdef', '#if defined')):
            wanted = flag in line.split()
        if wanted:
            out.append(line)
        if line.startswith('#endif'):
            depth -= 1
            wanted |= not depth
    return '\n'.join(out)


def fused(x):
    return x.is_cuda and x.dtype == torch.bfloat16


def halved(x):
    return x.is_cuda and x.dtype == torch.float16


def _ceil(a, b):
    return -(-a//b)


def pack(weight, transposed=False):
    """A [CO, 7, CI] weight as `conv` reads it, or the weight of its transposed convolution, the input gradient. With one
    tap instead of seven, as the kernel `policy` reads it."""
    outputs, taps, inputs = weight.shape[::-1] if transposed else weight.shape
    out = torch.empty(weight.numel(), device=weight.device, dtype=torch.float16)
    kernel('pack', CI=inputs, CO=outputs, TAPS=taps, TRANSPOSED=int(transposed))((_ceil(weight.numel()//2, 256),), (256,), weight, out)
    return out


def kept(weight, make, *options):
    """make(weight, *options), kept on the weight until its next update: all strips of a training step share it."""
    version, made = getattr(weight, 'made', (None, None))
    if version != weight._version:
        made = {}
        weight.made = weight._version, made
    if (make, *options) not in made:
        made[make, *options] = make(weight, *options)
    return made[make, *options]


def pack_taps(taps):
    """Line taps [C, 3, 11] as the fp16 [3, 11, C] array `line` reads."""
    return torch.empty((3, 11, len(taps)), device=taps.device, dtype=torch.float16).copy_(taps.permute(1, 2, 0))


def peak(x):
    """The largest magnitude in x [N, C], fp32 [1]: the fp16 kernels scale a gradient by it."""
    n, c = x.shape
    out = torch.zeros(1, device=x.device)
    kernel('peak', C=c)((min(384, _ceil(n*(c//8), 256)),), (256,), x, out, n)
    return out


def conv_kernel(inputs, outputs, width, *, normed, back=False, add=False, half=False):
    """The kernel `conv` for strips of `width` cells. It keeps five warps with 96 registers each on every scheduler."""
    return kernel('conv', CI=inputs, CO=outputs, SPAN=_ceil(64+2*width, 32)*32, HALF=int(half), INPUT=int(normed),
                  OUTPUT=2*back+add, RESIDENT=max(1, 640//outputs))


def _conv(strip, x, packed, outputs, *, scale=None, bias=None, add=None, forward_input=None, top=None):
    """Y [N, outputs]; with forward_input (Y, the per-channel partial sums [blocks, 2, outputs], the peak of Y)."""
    n, inputs = x.shape
    back, blocks = forward_input is not None, _ceil(n, 64)
    run = conv_kernel(inputs, outputs, strip.layout.width, normed=scale is not None and not back, back=back, add=add is not None,
                      half=halved(x))
    y = torch.empty((n, outputs), device=x.device, dtype=x.dtype)
    partial = torch.empty((blocks, 2, outputs), device=x.device) if back else None
    record = torch.zeros(1, device=x.device) if back else None
    run((blocks,), (outputs,), x, strip.mask, scale, bias, top, packed, add, forward_input, partial, y, record, n,
        strip.layout.width)
    return (y, partial, record) if back else y


def conv(strip, x, packed, outputs, scale=None, bias=None, add=None):
    """Convolution of x, or of relu(x*scale + bias)*mask, plus `add`; scale and bias in fp16 for fp16 activations."""
    return _conv(strip, x, packed, outputs, scale=scale, bias=bias, add=add)


def conv_input_grad(strip, grad, packed, x, scale, bias, add=None, top=None):
    """(input gradient plus `add`, its peak, scale gradient, bias gradient) of conv(strip, x, _, _, scale, bias) for the
    output gradient `grad` with peak `top`; `packed` is pack(weight, transposed=True)."""
    out, partial, record = _conv(strip, grad, packed, x.shape[1], scale=scale, bias=bias, add=add, forward_input=x,
                                 top=peak(grad) if top is None else top)
    bias_grad, scale_grad = partial.sum(0)
    return out, record, scale_grad, bias_grad


def conv_weight_grad(strip, x, grad, scale=None, bias=None, top=None):
    """[CO, 7, CI] weight gradient of conv for the output gradient `grad`, zero on padding, with peak `top`."""
    (n, inputs), outputs = x.shape, grad.shape[1]
    chunk, wide = 32, 32 if outputs % 64 else 64
    slab = max(1, _ceil(n, SLABS*chunk))*chunk
    slabs = _ceil(n, slab)
    run = kernel('wgrad', CI=inputs, CO=outputs, WIDE=wide, CHUNK=chunk, RING=1 << (chunk+2*strip.layout.width).bit_length(),
                 INPUT=int(scale is not None), RESIDENT=2 if wide == 64 else 3)
    partial = torch.empty((slabs, outputs, 7, inputs), device=x.device)
    run((inputs//32, outputs//wide, slabs), (224,), x, strip.mask, scale, bias, grad, peak(grad) if top is None else top,
        partial, n, strip.layout.width, slab)
    return partial.sum(0)


def line_kernel(name, channels, width, **constants):
    """(a line kernel for strips of `width` cells, the rows of its tiles)."""
    rows = band(width)
    if not rows:
        raise ValueError(f'Strips of width {width} are too wide for the fused line kernels')
    return kernel(name, C=channels, WIDTH=width, ROWS=rows, **constants), rows


def _line(strip, name, y, **constants):
    """(the kernel, its grid and block) for a line kernel over y."""
    run, rows = line_kernel(name, y.shape[1], strip.layout.width, **constants)
    return run, (y.shape[1]//16, len(strip.layout.tiles)), (rows*8,)


def line(strip, y, taps, shift=None):
    """v + line(v) for v = (y + shift[sample])*mask; taps from pack_taps, shift [samples, C]."""
    run, *size = _line(strip, 'line', y, BIAS=int(shift is not None), REVERSE=0, HALF=int(halved(y)))
    z = torch.empty_like(y)
    run(*size, y, strip.mask, strip.layout.tiles, shift, None, taps, z, None)
    return z


def line_input_grad(strip, grad, taps, top=None):
    """(the gradient of line for v, masked, and its peak); taps from pack_taps, `grad` zero on padding, with peak `top`."""
    run, *size = _line(strip, 'line', grad, BIAS=0, REVERSE=1)
    out, record = torch.empty_like(grad), torch.zeros(1, device=grad.device)
    run(*size, grad, strip.mask, strip.layout.tiles, None, peak(grad) if top is None else top, taps, out, record)
    return out, record


def line_taps_grad(strip, y, grad, shift=None, top=None):
    """[C, 3, 11] gradient of line for its taps, for the output gradient `grad`, zero on padding, with peak `top`."""
    run, *size = _line(strip, 'line_grad', y, BIAS=int(shift is not None))
    partial = torch.empty((len(strip.layout.tiles), 3, 11, y.shape[1]), device=y.device)
    run(*size, y, strip.mask, strip.layout.tiles, shift, grad, peak(grad) if top is None else top, partial)
    return partial.sum(0).permute(2, 0, 1)


def pool(strip, y):
    """(mean and max of relu(y) over the crop [samples, 2C], the number of cells holding each max [samples, C])."""
    c = y.shape[1]
    out, ties = torch.empty((strip.layout.samples, 2*c), device=y.device), torch.empty((strip.layout.samples, c), device=y.device)
    kernel('pool', C=c, MAX=1, NORM=0, HALF=int(halved(y)))((c//32, strip.layout.samples), (128,), y, strip.mask, strip.layout.first,
                                                            strip.count, out, ties)
    return out, ties


def sample_sum(strip, x):
    """[samples, C] sums of x over the crop."""
    c = x.shape[1]
    out = torch.empty((strip.layout.samples, c), device=x.device)
    kernel('pool', C=c, MAX=0, NORM=0)((c//32, strip.layout.samples), (128,), x, strip.mask, strip.layout.first, None, out, None)
    return out


def add_pool_grad(strip, y, stats, ties, grad, out):
    """out += the gradient of pool for y, given `grad` [samples, 2C] of its statistics. Returns the peak of the sum."""
    c, record = y.shape[1], torch.zeros(1, device=y.device)
    kernel('pool_grad', C=c)((c//32, strip.layout.samples), (256,), y, strip.mask, strip.layout.first, strip.count, stats, ties,
                             grad, out, record)
    return record


class _Block(torch.autograd.Function):
    @staticmethod
    def forward(ctx, strip, x, scale1, bias1, weight1, taps, pool_weight, pool_bias, scale2, bias2, weight2):
        c = x.shape[1]
        stats = ties = shift = None
        y = conv(strip, x, kept(weight1, pack), c, scale1, bias1)
        if pool_weight is not None:
            stats, ties = pool(strip, y)
            shift = F.linear(stats, pool_weight, pool_bias)
        z = line(strip, y, kept(taps, pack_taps), shift)
        out = conv(strip, z, kept(weight2, pack), c, scale2, bias2, add=x)
        ctx.strip = strip
        ctx.save_for_backward(x, y, z, stats, ties, shift, scale1, bias1, weight1, taps, pool_weight, scale2, bias2, weight2)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        strip = ctx.strip
        x, y, z, stats, ties, shift, scale1, bias1, weight1, taps, pool_weight, scale2, bias2, weight2 = ctx.saved_tensors
        top = getattr(grad, 'peak', None)    # set below by the next block: autograd passes the same tensor on
        top = peak(grad) if top is None else top
        d_weight2 = conv_weight_grad(strip, z, grad, scale2, bias2, top)
        d_z, top, d_scale2, d_bias2 = conv_input_grad(strip, grad, kept(weight2, pack, True), z, scale2, bias2, top=top)
        d_taps = line_taps_grad(strip, y, d_z, shift, top)
        d_y, top = line_input_grad(strip, d_z, kept(taps, pack_taps), top)
        del d_z
        d_pool_weight = d_pool_bias = None
        if pool_weight is not None:
            d_pool_bias = sample_sum(strip, d_y)    # per sample here: the gradient of shift
            d_pool_weight = d_pool_bias.T @ stats
            top = add_pool_grad(strip, y, stats, ties, d_pool_bias @ pool_weight, d_y)
            d_pool_bias = d_pool_bias.sum(0)
        d_weight1 = conv_weight_grad(strip, x, d_y, scale1, bias1, top)
        d_x, d_x_peak, d_scale1, d_bias1 = conv_input_grad(strip, d_y, kept(weight1, pack, True), x, scale1, bias1, add=grad, top=top)
        d_x.peak = d_x_peak
        return (None, d_x, d_scale1, d_bias1, d_weight1, d_taps, d_pool_weight, d_pool_bias, d_scale2, d_bias2, d_weight2)


def pack_block(scale1, bias1, weight1, taps, pool_weight, pool_bias, scale2, bias2, weight2):
    """The parameters of a frozen block as frozen_block takes them."""
    scale1, bias1, scale2, bias2 = (v.to(torch.float16) for v in (scale1, bias1, scale2, bias2))
    return scale1, bias1, pack(weight1), pack_taps(taps), pool_weight, pool_bias, scale2, bias2, pack(weight2)


def frozen_block(strip, x, scale1, bias1, weight1, taps, pool_weight, pool_bias, scale2, bias2, weight2):
    """The fused block for inference on fp16 activations, with pack_block's parameters."""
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
        return conv(strip, x, kept(weight, pack), len(weight))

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


class _Spread(torch.autograd.Function):
    @staticmethod
    def forward(ctx, strip, values):
        ctx.strip = strip
        return values.to(torch.bfloat16)[strip.layout.sample]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        return None, sample_sum(ctx.strip, grad)    # in fp32; indexing alone would add up thousands of cells in bf16


def _activate(strip, x, scale, bias, linear=0):
    """relu(x*scale + bias)*mask, without the relu when `linear`."""
    n, c = x.shape
    out = torch.empty_like(x)
    kernel('activate', C=c, BACK=0, LINEAR=linear, HALF=int(halved(x)))((_ceil(n*(c//8), 256),), (256,), x, strip.mask, scale, bias, None, None, None,
                                                   out, n)
    return out


def _activate_grad(strip, x, scale, bias, grad, add=None, linear=0):
    """(input gradient plus `add`, scale gradient, bias gradient) of _activate."""
    n, c = x.shape
    blocks = _ceil(n, 2048)
    out, partial = torch.empty_like(x), torch.empty((blocks*8, 2, c), device=x.device)
    kernel('activate', C=c, BACK=1, LINEAR=linear)((c//8, blocks), (256,), x, strip.mask, scale, bias, grad, add, partial, out, n)
    d_bias, d_scale = partial.sum(0)
    return out, d_scale, d_bias


class _Activate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, strip, x, scale, bias):
        ctx.strip = strip
        ctx.save_for_backward(x, scale, bias)
        return _activate(strip, x, scale, bias)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        return None, *_activate_grad(ctx.strip, *ctx.saved_tensors, grad)


@functools.lru_cache(None)
def _frequencies(device):
    with torch.inference_mode(False):
        return 2*np.pi/torch.tensor(WAVES, device=device)


def _rotate(strip, x, sign=1.):
    """rotary(strip, x, sign), in place."""
    n, c = x.shape
    kernel('rotate', C=c)((_ceil(n*(c//8), 256),), (256,), x, strip.layout.rows, _frequencies(x.device), n, strip.layout.width, sign)
    return x


def _attend(strip, x, scale, bias, query, key, value):
    """The attention's intermediate values: h, q, k, v, its output o and each head's log normalisers."""
    n, c = x.shape
    h = _activate(strip, x, scale, bias, 1)
    q, k, v = (F.linear(h, w.to(h.dtype)) for w in (query, key, value))
    _rotate(strip, q), _rotate(strip, k)
    o, total = torch.empty_like(x), torch.empty((n, c//HEAD), device=x.device)
    cells, count = strip.stones
    kernel('attend', C=c)((c//HEAD, len(strip.layout.squares)), (128,), q, k, v, cells, strip.layout.first, count, strip.layout.squares,
                          o, total)
    return h, q, k, v, o, total


class _Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, strip, x, scale, bias, query, key, value, out):
        h, q, k, v, o, total = _attend(strip, x, scale, bias, query, key, value)
        ctx.strip = strip
        ctx.save_for_backward(x, h, q, k, v, o, total, scale, bias, query, key, value, out)
        return torch.addmm(x, o, out.to(x.dtype).T)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        strip, layout = ctx.strip, ctx.strip.layout
        x, h, q, k, v, o, total, scale, bias, query, key, value, out = ctx.saved_tensors
        n, c = x.shape
        cells, count = strip.stones
        d_out, d_o = grad.T @ o, grad @ out.to(grad.dtype)
        d_q, d_k, d_v = torch.empty_like(q), torch.zeros_like(k), torch.zeros_like(v)
        dots, heads = torch.empty_like(total), c//HEAD
        kernel('attend_q', C=c)((heads, len(layout.squares)), (128,), q, k, v, o, total, d_o, cells, layout.first, count,
                                layout.squares, d_q, dots)
        tiles = _runs(count.cpu().numpy(), np.zeros(layout.samples, np.int64), x.device)
        kernel('attend_kv', C=c)((heads, len(tiles)), (128,), q, k, v, total, d_o, dots, cells, layout.first, tiles, d_k, d_v)
        _rotate(strip, d_q, -1.), _rotate(strip, d_k, -1.)
        d_h = sum(d @ w.to(d.dtype) for d, w in ((d_q, query), (d_k, key), (d_v, value)))
        d_x, d_scale, d_bias = _activate_grad(strip, x, scale, bias, d_h, grad, 1)
        return (None, d_x, d_scale, d_bias, *((d.T @ h).float() for d in (d_q, d_k, d_v)), d_out.float())


def frozen_attention(strip, x, scale, bias, query, key, value, out):
    """The attention layer for inference on fp16 activations; its own kernels compute in bf16."""
    return torch.addmm(x, _attend(strip, x.to(torch.bfloat16), scale, bias, query, key, value)[4].to(x.dtype), out.to(x.dtype).T)


# Dispatching operations used by hexnet2.

def features(strip, dtype=torch.bfloat16):
    if not strip.codes.is_cuda or dtype not in (torch.bfloat16, torch.float16):
        return features_reference(strip).to(dtype)
    n = len(strip)
    out = torch.empty((n, INPUTS), device=strip.codes.device, dtype=dtype)
    kernel('features', HALF=int(halved(out)))((_ceil(n, 128),), (128,), strip.codes, out, n, strip.layout.width)
    return out


def stem(strip, x, weight):
    """conv of features(strip) with weight [C, 7, INPUTS]."""
    return _Stem.apply(strip, x, weight) if fused(x) else conv_reference(strip, x, weight)


def block(strip, x, *parameters):
    """The residual block; parameters as in block_reference."""
    return _Block.apply(strip, x, *parameters) if fused(x) else block_reference(strip, x, *parameters)


def attention(strip, x, *parameters):
    """The attention layer; parameters as in attention_reference."""
    return _Attention.apply(strip, x, *parameters) if fused(x) else attention_reference(strip, x, *parameters)


def activate(strip, x, scale, bias):
    """relu(x*scale + bias)*mask."""
    if halved(x):
        return _activate(strip, x, scale, bias)
    return _Activate.apply(strip, x, scale, bias) if fused(x) else F.relu(x*scale+bias)*strip.mask[:, None]


def spread(strip, values, like):
    """values [samples, C] on every cell of their sample, in the dtype of `like`; no gradient from padding cells."""
    return _Spread.apply(strip, values) if fused(like) else values.to(like.dtype)[strip.layout.sample]


def pooled(strip, y):
    """[samples, 2C] fp32 mean and max of relu(y) over the crop."""
    if halved(y):
        return pool(strip, y)[0]
    return _Pool.apply(strip, y) if fused(y) else pool_reference(strip, y)
