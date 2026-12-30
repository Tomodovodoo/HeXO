"""The solo engine: a frozen HexNet or HexNet2 on hexnet_solo.cu, one position per thread block and 8-bit convolutions.

It has hexnet_flat.Engine's interface and is faster with full batches: 75,600 positions a second instead of 53,200 on an RTX 3070 Ti,
for six blocks of 96 channels. A small batch leaves most of its blocks' processors without a position, so batches of up to FEW go to
the flat engine, which spreads every position over all of them. Its predictions differ a little more from the network's: rounding
a weight to eight bits moves it by up to a 254th of the largest one of its output. Rounded one by one, those errors add up to a shift
of whole channels, so `settle` lets every weight make up for the errors of the ones before it, as far as their inputs move
together (GPTQ, https://arxiv.org/abs/2210.17323). How they move, and the range of every channel, comes from the network's activations
on the positions in hexnet_solo.npz, which were drawn from self-play.
"""
import ctypes as C
import functools
from pathlib import Path
import weakref
import numpy as np
import torch
from torch.nn import functional as F
import hexnet_flat
import hexstrip
from hexnet2 import HALO, VALUES, HexNet2, convert
from hexnet_flat import NO_DOUBT, _release, fits, fragments, heads, line_taps, norm_affine
from neural_search import native, bind, ptr, checked

SOURCE, BOARDS = Path(__file__).with_suffix('.cu'), Path(__file__).with_suffix('.npz')
SHARED, RESIDENT = 51200, 2    # bytes of a block's shared memory; the blocks that share an SM's 100 KB
UNIT = 36          # hexnet_solo.cu's byte for a feature of one
LARGEST = 1.5      # an activation's byte 255, in units of the channel's largest value on the positions
FEW = 48           # rows of a batch up to which the flat engine is the faster one
LIMIT = 2**22      # of a sum of products, which hexnet_solo.cu reads as the low bits of a binary32

bind('hxf_solo', ptr, C.c_char_p, C.c_uint64, C.c_int, C.c_int, C.c_int, C.c_int)
bind('hxf_beside', None, ptr, ptr, C.c_int)


def options(model):
    policy, value = heads(model)
    return f'-DPOLICY_HIDDEN={policy}', f'-DVALUE_HIDDEN={value}', f'-DSHARED_BYTES={SHARED}', f'-DRESIDENT={RESIDENT}'


def available(model, device):
    """Whether the engine runs `model` on `device`, as hexnet_flat.available."""
    return hexnet_flat.available(model, device, fits, options, SOURCE)


@functools.lru_cache(4)
def positions(margin, near=False, group=16):
    """[(heights, width, codes)] of strips with the positions in hexnet_solo.npz as a network with this margin sees them, `group`
    boards of similar width in each."""
    data = np.load(BOARDS)
    start, inset, boards = 0, HALO-margin, []
    for height, width, remaining in data['shapes'].tolist():
        cells = data['cells'][start:start+height*width].reshape(height, width)[inset:height-inset, inset:width-inset]
        start += height*width
        codes = cells & 7 | hexstrip.CROP | (cells & 8)//8*hexstrip.TURN | (cells & 16)//16*hexstrip.PREVIOUS | (remaining == 2)*hexstrip.TWO
        if near:
            codes = codes*hexstrip.near(torch.from_numpy(cells & 3 != 0)[None], margin)[0].numpy()
        boards.append(codes.astype(np.uint8))
    boards.sort(key=lambda b: b.shape[1])
    strips = []
    for i in range(0, len(boards), group):
        part = boards[i:i+group]
        width = part[-1].shape[1]+1
        padded = [np.pad(b, ((0, 1), (0, width-b.shape[1]))) for b in part]
        strips.append(([len(b) for b in padded], width, np.concatenate(padded).reshape(-1)))
    return strips


@torch.no_grad()
def activations(net):
    """({key: largest [I]}, {key: moment [7*I, 7*I]}) of the inputs of every convolution of a HexNet2, 'stem' or (block, 0 or 1): the
    largest value of each channel, and the mean of x x' over the cells' seven taps of all channels, tap by tap."""
    device, largest, moments, cells = net.stem.device, {}, {}, 0

    def seen(key, strip, x):
        taps = hexstrip._padded(x)[strip.layout.neighbours][strip.mask.bool()].flatten(1)
        largest[key] = torch.maximum(largest.get(key, x.new_zeros(x.shape[1])), x.amax(0))
        moments[key] = moments.get(key, 0)+(taps.T @ taps).double()
        return x
    for heights, width, codes in positions(net.config.margin, net.config.near):
        strip = hexstrip.Strip(hexstrip.Layout(heights, width, device), torch.from_numpy(codes).to(device))
        mask = strip.mask[:, None]
        cells += int(strip.mask.sum())
        x = hexstrip.conv_reference(strip, seen('stem', strip, hexstrip.features_reference(strip)*mask), net.stem.float())
        for i, block in enumerate(net.blocks):
            scale1, bias1, weight1, taps, pool, pool_bias, scale2, bias2, weight2 = (p if p is None else p.float() for p in block.parameters_in_order())
            y = hexstrip.conv_reference(strip, seen((i, 0), strip, F.relu(x*scale1+bias1)*mask), weight1)
            if pool is not None:
                y = y+F.linear(hexstrip.pool_reference(strip, y), pool, pool_bias)[strip.layout.sample]
            z = hexstrip.line_reference(strip, y*mask, taps)
            x = x+hexstrip.conv_reference(strip, seen((i, 1), strip, F.relu(z*scale2+bias2)*mask), weight2)
    return {k: v.cpu().double().numpy() for k, v in largest.items()}, {k: v.cpu().numpy()/cells for k, v in moments.items()}


def settle(weight, reach, moment, damping=.01):
    """(bytes [7*I, O], gain [O]) for a weight [O, 7, I] whose input byte 255 stands for reach[i]: gain times the sum of the products is the
    convolution. `moment` as activations() gives it."""
    outputs, inputs = weight.shape[0], 7*weight.shape[2]
    step = np.tile(reach/255, 7)
    exact = weight.reshape(outputs, inputs)*step
    gain = np.maximum(np.abs(exact).max(1), 1e-12)/127
    moment = moment/np.outer(step, step)
    moment[np.diag_indices(inputs)] += damping*np.trace(moment)/inputs+1e-9
    order = np.argsort(-np.diag(moment), kind='stable')
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(torch.from_numpy(moment[np.ix_(order, order)])))    # numpy would start a thread for every CPU
    answer = torch.linalg.cholesky(inverse).T.numpy()    # row i: what the weights after i do about its error
    while True:
        left, rounded = exact[:, order], np.zeros((outputs, inputs))
        for i in range(inputs):
            rounded[:, i] = np.clip(np.rint(left[:, i]/gain), -127, 127)
            left[:, i:] -= ((left[:, i]-rounded[:, i]*gain)/answer[i, i])[:, None]*answer[i, i:]
        most = 255*np.maximum(np.maximum(rounded, 0).sum(1), -np.minimum(rounded, 0).sum(1))
        if (most < LIMIT).all():
            break
        gain = gain*np.where(most < LIMIT, 1, 1.01*most/LIMIT)
    out = np.empty((inputs, outputs), np.int8)
    out[order] = rounded.T
    return out, gain


def byte_fragments(matrix):
    """The mma.m16n8k32 B fragments of bytes [K, O]: [O/48][K/32][3 pairs of tiles][32 lanes][2 tiles][8]."""
    lane = np.arange(32)
    rows = (lane & 3)[:, None]*4+np.array([0, 1, 2, 3, 16, 17, 18, 19])
    k, o = matrix.shape
    tiles = matrix.reshape(k//32, 32, o//8, 8).transpose(0, 2, 1, 3)[:, :, rows, (lane >> 2)[:, None]]
    return tiles.reshape(k//32, o//48, 3, 2, 32, 8).transpose(1, 0, 2, 4, 3, 5)


def pack_weights(model):
    """hexnet_solo.cu's `weights`: its Plan, then every part at a multiple of 128 bytes."""
    if not fits(model):
        raise ValueError(f'The solo engine does not compute this network: {model.config}')
    strips = isinstance(model, HexNet2)
    net = model if strips else convert(model).to(next(model.parameters()).device)
    largest, moments = activations(net)
    get = lambda t: t.detach().cpu().float().numpy()
    hidden, parts = heads(net)[0], []
    size = -(-(32+32*len(net.blocks))//128)*128

    def add(part):
        nonlocal size
        at, part = size, np.ascontiguousarray(part)
        parts.append((at, part))
        size += -(-part.nbytes//128)*128
        return at//16

    def conv(weight, key, reach):
        matrix, gain = settle(get(weight).astype(np.float64), reach, moments[key])
        return add(byte_fragments(matrix)), add(gain.astype(np.float32))

    def head(layer, row=0):
        """The weights and the bias of one of a layer's outputs: most of them are for training."""
        return get(layer.weight)[row], get(layer.bias)[row:row+1]
    stem, layers = conv(net.stem, 'stem', np.full(hexstrip.INPUTS, 255/UNIT)), []
    for i, block in enumerate(net.blocks):
        reach = [np.maximum(largest[i, j], 1e-3)*LARGEST for j in (0, 1)]
        norms = [add((norm_affine(norm)/r).astype(np.float16)) for norm, r in zip((block.norm1, block.norm2), reach)]
        pool = -1 if block.pool is None else add(np.concatenate((get(block.pool.weight).ravel(), get(block.pool.bias))))
        layers += [norms[0], *conv(block.conv1, (i, 0), reach[0]), pool, add(line_taps(get(block.taps)).astype(np.float16)),
                   norms[1], *conv(block.conv2, (i, 1), reach[1])]
    win, win_bias = head(net.value)
    doubt, doubt_bias = head(net.value, VALUES.index('doubt')) if strips else (np.zeros_like(win), np.float32([NO_DOUBT]))
    plan = [*stem, len(net.blocks), add(norm_affine(net.norm).astype(np.float16)),
            add(fragments(get(net.policy_hidden.weight).T, hidden//8)),
            add(np.concatenate((get(net.policy_hidden.bias), *head(net.spatial)))),
            add(np.concatenate((*head(net.far), np.zeros(3, np.float32), get(net.value_hidden.weight).ravel(), get(net.value_hidden.bias),
                                win, doubt, win_bias, doubt_bias, np.zeros(2, np.float32), get(net.policy_context.weight).ravel()))),
            net.config.margin if net.config.near else 0]
    blob = np.zeros(size, np.uint8)
    for at, part in [(0, np.array(plan+layers, np.int32)), *parts]:
        blob[at:at+part.nbytes] = part.reshape(-1).view(np.uint8)
    return blob


def _close(pointer, few, *memory):
    _release(pointer)
    if few is not None:
        few.close()


class Engine:
    """One frozen network on one CUDA device, with hexnet_flat.Engine's interface. Its weights take about two seconds to prepare.
    Batches of up to `few` rows go to a flat engine if that computes the network.

    A pass takes up to CELLS cells, a larger batch several. Every batch under way has about 520 bytes of device memory for each of its cells."""
    CELLS = 131072

    def __init__(self, model, device='cuda', few=FEW):
        self.device = torch.device(device)
        index = torch.cuda.current_device() if self.device.index is None else self.device.index
        major, minor = torch.cuda.get_device_capability(index)
        weights = torch.from_numpy(pack_weights(model)).to(self.device)
        torch.cuda.synchronize(index)   # the engine reads them on its own streams
        inset = HALO-model.config.margin if isinstance(model, HexNet2) else 0    # crops hold all legal cells
        self.ptr = native.hxf_solo(hexnet_flat.kernels(f'sm_{major}{minor}', options(model), SOURCE), weights.data_ptr(), self.CELLS, SHARED, inset, index)
        checked(self.ptr)
        self.few = hexnet_flat.Engine(model, self.device) if few and hexnet_flat.available(model, self.device) else None
        if self.few is not None:
            native.hxf_beside(self.ptr, self.few.ptr, few)
        self.close = weakref.finalize(self, _close, self.ptr, self.few, weights)

    submit, stats = hexnet_flat.Engine.submit, hexnet_flat.Engine.stats
