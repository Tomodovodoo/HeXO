"""The flat engine: a frozen HexNet or HexNet2 on hand-written CUDA kernels, fed by the native search queues.

hexnet_flat.cu holds the kernels and their data layout, src/hexnet_cuda.cpp packs, launches and decodes batches.
`Engine` computes the same function as the network in binary16 over crop cells alone, so a batch of mixed crop sizes
is one dense run of cells instead of padded canvases.
"""
import ctypes as C
import hashlib
import os
from pathlib import Path
import warnings
import weakref
import numpy as np
import torch
from hexnet2 import HALO, HexNet2
from neural_search import native, bind, ptr, checked

SOURCE = Path(__file__).with_suffix('.cu')
CHANNELS, INPUTS, REACH = 96, 32, 5
# A convolution block: each warp accumulates 16*ROWS cells by 8*TILES outputs, ROW_WARPS by WARPS warps cover the block.
ROWS, TILES, ROW_WARPS, WARPS = 2, 6, 4, 2
# A line block: LINE_THREADS runs of LINE_RUN cells in one channel group.
LINE_RUN, LINE_THREADS = 9, 128
OPTIONS = f'-DTILES={ROWS},{TILES},{ROW_WARPS},{WARPS}', f'-DLINE_RUN={LINE_RUN}'
SHAPE = 16*ROWS*ROW_WARPS, 32*ROW_WARPS*WARPS, LINE_RUN, LINE_THREADS
ALIGN = 256

bind('hxf_arena', C.c_int64, C.c_int, C.c_int)
bind('hxf_new', ptr, C.c_char_p, C.c_uint64, ptr, C.c_int, C.c_uint64, C.c_int, C.c_int, ptr, C.c_int)
bind('hxf_free', None, ptr)
bind('hxf_submit', C.c_int, ptr, ptr)
bind('hxf_ready', C.c_int, ptr, C.c_int)
bind('hxf_wait', C.c_int, ptr, C.c_int)
bind('hxf_collect', C.c_int, ptr, C.c_int, C.c_int)
bind('hxf_stats', None, ptr, ptr)


def supports(model):
    """Whether the kernels compute this network: a HexNet2 without attention, or the pre-activation HexNet with a line
    convolution in every block, of 96 channels and with heads of a size that fits the kernels."""
    c, (policy, value) = model.config, heads(model)
    fits = c.channels == CHANNELS and policy in (32, 64, 128) and value % 32 == 0 and policy+value < 384
    if isinstance(model, HexNet2):
        return fits and not c.attended
    return fits and c.block == 'pre' and c.line_length == 2*REACH+1 and all(c.lined(i) for i in range(c.blocks))


def heads(model):
    """Hidden channels of the policy and of the value head."""
    c = model.config
    return c.policy_hidden if isinstance(model, HexNet2) else c.head_channels, c.value_hidden


def options(model):
    """What the kernels of this network are compiled with."""
    policy, value = heads(model)
    return *OPTIONS, f'-DPOLICY_HIDDEN={policy}', f'-DVALUE_HIDDEN={value}', f'-DHEXNET2={int(isinstance(model, HexNet2))}'


def fragments(matrix, tiles):
    """The binary16 mma.m16n8k16 B fragments of a [K, O] matrix: [O/(8*tiles)][K/16][tiles/2][32 lanes][2 tiles][4]."""
    lane = np.arange(32)
    rows = (lane & 3)[:, None]*2+np.array([0, 1, 8, 9])
    k, o = matrix.shape
    tile = matrix.astype(np.float16).reshape(k//16, 16, o//8, 8).transpose(0, 2, 1, 3)
    lanes = tile[:, :, rows, (lane >> 2)[:, None]]                  # [K/16, O/8, 32, 4]
    lanes = lanes.reshape(k//16, o//(8*tiles), tiles//2, 2, 32, 4)
    return lanes.transpose(1, 0, 2, 4, 3, 5)


def hex_taps(weight, inputs):
    """A HexConv weight [O, I, 3, 3] as [7*inputs, O]: the seven unmasked taps row by row, channels padded to `inputs`."""
    o, i = weight.shape[:2]
    out = np.zeros((7, inputs, o), np.float32)
    out[:, :i] = weight.reshape(o, i, 9)[:, :, 1:8].transpose(2, 1, 0)
    return out.reshape(7*inputs, o)


def line_taps(weight):
    """A LineConv weight [C, 3, 11] as [31, C]: per axis offsets -5..-1 and 1..5, then the centre taps plus identity."""
    side = np.delete(weight, REACH, 2)
    return np.concatenate((side.transpose(1, 2, 0).reshape(-1, weight.shape[0]), 1+weight[:, :, REACH].sum(1)[None]))


def norm_affine(norm):
    """An evaluation batch norm or a hexnet2.Affine as [2, C]: scale and bias."""
    if hasattr(norm, 'inverse'):
        return np.stack([p.detach().cpu().double().numpy() for p in norm()])
    mean, var, weight, bias = (getattr(norm, k).detach().cpu().double().numpy()
                               for k in ('running_mean', 'running_var', 'weight', 'bias'))
    scale = weight/np.sqrt(var+norm.eps)
    return np.stack((scale, bias-mean*scale))


def pack_weights(model):
    """(bytes, offsets): every kernel's weights in one buffer at ALIGN-ed offsets, named as the launch plan reads them."""
    if not supports(model):
        raise ValueError(f'The flat engine does not compute this network: {model.config}')
    get = lambda t: t.detach().cpu().float().numpy()
    strips, hidden = isinstance(model, HexNet2), heads(model)[0]

    def conv(layer, inputs=CHANNELS):
        """HexNet2 keeps its seven taps [O, 7, I] in the order of hex_taps."""
        weight = get(layer).transpose(1, 2, 0).reshape(7*inputs, -1) if strips else hex_taps(get(layer.weight), inputs)
        return fragments(weight, TILES)

    def first(layer):
        """The weights and the bias of a layer's first output: HexNet2's other heads are for training."""
        return get(layer.weight).reshape(len(layer.bias), -1)[0], get(layer.bias)[:1]
    parts = {'stem': conv(model.stem, INPUTS)}
    for i, block in enumerate(model.blocks):
        parts[f'{i}.norm1'] = norm_affine(block.norm1).astype(np.float16)
        parts[f'{i}.conv1'] = conv(block.conv1)
        if block.pool is not None:
            parts[f'{i}.pool'] = np.concatenate((get(block.pool.weight).ravel(), get(block.pool.bias)))
        parts[f'{i}.line'] = line_taps(get(block.taps if strips else block.line.weight)).astype(np.float16)
        parts[f'{i}.norm2'] = norm_affine(block.norm2).astype(np.float16)
        parts[f'{i}.conv2'] = conv(block.conv2)
    parts['norm'] = norm_affine(model.norm).astype(np.float16)
    parts['policy'] = fragments(get(model.policy_hidden.weight).reshape(hidden, CHANNELS).T, hidden//8)
    parts['policy_tail'] = np.concatenate((get(model.policy_hidden.bias), *first(model.spatial if strips else model.policy)))
    parts['value'] = np.concatenate((*first(model.far), np.zeros(3, np.float32),
                                     get(model.value_hidden.weight).ravel(), get(model.value_hidden.bias),
                                     *first(model.value), np.zeros(3, np.float32),
                                     get(model.policy_context.weight).ravel() if strips else np.zeros(0, np.float32)))
    offsets, size = {}, 0
    for name, value in parts.items():
        offsets[name] = size
        size += -(-value.nbytes//ALIGN)*ALIGN
    blob = np.zeros(size, np.uint8)
    for name, value in parts.items():
        blob[offsets[name]:offsets[name]+value.nbytes] = np.ascontiguousarray(value).reshape(-1).view(np.uint8)
    return blob, offsets


def compile_source(source, architecture, options=()):
    """The cubin of a CUDA C++ source for one GPU architecture ('sm_86'), from torch's own NVRTC library."""
    folder = Path(torch.__file__).parent/'lib'
    library = next(iter(sorted(folder.glob('nvrtc64_*_0.dll'))+sorted(folder.glob('libnvrtc*.so*'))), None)
    if library is None:
        raise RuntimeError('torch ships no NVRTC library')
    rtc = C.CDLL(str(library))
    program, size = C.c_void_p(), C.c_size_t()
    arguments = [o.encode() for o in (f'--gpu-architecture={architecture}', '--std=c++17', '-default-device', *options)]
    if rtc.nvrtcCreateProgram(C.byref(program), source.encode(), SOURCE.name.encode(), 0, None, None):
        raise RuntimeError('NVRTC rejected the kernel source')
    try:
        if rtc.nvrtcCompileProgram(program, len(arguments), (C.c_char_p*len(arguments))(*arguments)):
            rtc.nvrtcGetProgramLogSize(program, C.byref(size))
            log = C.create_string_buffer(size.value)
            rtc.nvrtcGetProgramLog(program, log)
            raise RuntimeError('Flat kernels do not compile:\n'+log.value.decode(errors='replace'))
        rtc.nvrtcGetCUBINSize(program, C.byref(size))
        cubin = C.create_string_buffer(size.value)
        rtc.nvrtcGetCUBIN(program, cubin)
        return cubin.raw
    finally:
        rtc.nvrtcDestroyProgram(C.byref(program))


def kernels(architecture, options):
    """compile_source of hexnet_flat.cu, kept on disk by source, options, architecture and torch build."""
    source = SOURCE.read_text(encoding='utf-8')
    key = hashlib.sha256(repr((source, architecture, tuple(options), torch.__version__)).encode()).hexdigest()[:24]
    folder = Path(os.environ.get('TRITON_CACHE_DIR') or Path.home()/'.triton'/'cache')/'hexnet_flat'
    path = folder/f'{key}.cubin'
    try:
        return path.read_bytes()
    except OSError:
        pass
    cubin = compile_source(source, architecture, options)
    folder.mkdir(parents=True, exist_ok=True)
    pending = folder/f'{key}.{os.getpid()}.tmp'
    pending.write_bytes(cubin)
    try:
        os.replace(pending, path)
    except PermissionError:     # Windows: another actor holds the identical file open
        pending.unlink(missing_ok=True)
    return cubin


def available(model, device):
    """Whether the engine runs `model` on `device`: a network it computes, on a CUDA device its kernels compile for (a
    warning says when they do not). The first call for a GPU architecture compiles them, which takes several seconds."""
    device = torch.device(device)
    if device.type != 'cuda' or not supports(model):
        return False
    major, minor = torch.cuda.get_device_capability(device)
    try:
        kernels(f'sm_{major}{minor}', options(model))
    except (RuntimeError, OSError) as error:
        warnings.warn(f'Search runs on the network\'s modules, which is slower: {error}', RuntimeWarning, stacklevel=2)
        return False
    return True


def launch_order(offsets, blocks):
    """The blob offsets in the order src/hexnet_cuda.cpp reads them; -1 for a block without pooling."""
    names = ['stem', *(f'{i}.{part}' for i in range(blocks) for part in ('norm1', 'conv1', 'pool', 'line', 'norm2', 'conv2')),
             'norm', 'policy', 'policy_tail', 'value']
    return np.array([offsets.get(name, -1) for name in names], np.int64)


def _release(pointer, *memory):
    """Free the native engine, which waits for its flights, while its device memory still exists."""
    native.hxf_free(pointer)


class Engine:
    """One frozen network on one CUDA device. `submit` may be called from any thread.

    CELLS and POSITIONS bound a pass; a larger batch runs as several. The pass buffers take about 660 bytes per cell.
    """
    CELLS, POSITIONS = 65536, 1024

    def __init__(self, model, device='cuda'):
        self.device = torch.device(device)
        index = torch.cuda.current_device() if self.device.index is None else self.device.index
        major, minor = torch.cuda.get_device_capability(index)
        blob, offsets = pack_weights(model)
        image = kernels(f'sm_{major}{minor}', options(model))
        weights = torch.from_numpy(blob).to(self.device)
        arena = torch.empty(native.hxf_arena(self.CELLS, self.POSITIONS), dtype=torch.uint8, device=self.device)
        torch.cuda.synchronize(index)   # the engine reads the weights on its own stream
        inset = HALO-model.config.margin if isinstance(model, HexNet2) else 0    # crops hold all legal cells
        order, shape = launch_order(offsets, len(model.blocks)), np.array((*SHAPE, inset), np.int32)
        self.ptr = native.hxf_new(image, weights.data_ptr(), order.ctypes.data, len(model.blocks), arena.data_ptr(),
                                  self.CELLS, self.POSITIONS, shape.ctypes.data, index)
        checked(self.ptr)
        self.close = weakref.finalize(self, _release, self.ptr, weights, arena)

    def submit(self, rows):
        """Launch a native_dense.PackedRows batch and return its Flight, or None when the kernels cannot take a row."""
        number = native.hxf_submit(self.ptr, rows.ptr)
        checked(number)
        return Flight(self, rows, number) if number > 0 else None

    def stats(self):
        out = np.empty(7, np.int64)
        native.hxf_stats(self.ptr, out.ctypes.data)
        return dict(zip(('batches', 'rows', 'cells', 'passes', 'submit_ns', 'wait_ns', 'decode_ns'), map(int, out)))


class Flight:
    """A submitted batch with native_dense.Forward's contract: `event`, collect() and close()."""
    def __init__(self, engine, rows, number):
        self.engine, self.rows, self.number = engine, rows, number

    @property
    def event(self):
        return self

    def query(self):
        """Whether the predictions have landed in host memory."""
        status = native.hxf_ready(self.engine.ptr, self.number)
        if status < 0:
            checked(False)
        return bool(status)

    def synchronize(self):
        checked(native.hxf_wait(self.engine.ptr, self.number))

    def _finish(self, decode):
        number, self.number = self.number, 0
        if number:
            checked(native.hxf_collect(self.engine.ptr, number, decode))

    def collect(self):
        """Wait for the predictions, decode them into the batch and return it."""
        self._finish(True)
        return self.rows

    def close(self):
        """Wait for the device, discard the predictions and close the batch."""
        try:
            self._finish(False)
        finally:
            self.rows.close()
