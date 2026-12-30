"""Inference of a frozen hexnet2 on native batches of search leaves (native_dense), in tight strips instead of canvases.

gumbel_batch.cpp cuts a batch into a few strips of boards with similar widths. They are uploaded together, and every strip
runs through the network as one prepared sequence of CUDA launches: all activations live in buffers that never move, so only
the addresses of the strip's own arrays, its size and with it the grids differ between two launches, and a single native
call issues them. Unlike CUDA graphs this needs no captures and does not pad batches to captured sizes.

HexNet2.heads computes the strips of a network, device or width that has no kernels.
"""
import ctypes as C
import threading

import numpy as np
import torch

import hexnet
from hexnet2 import HALO, VALUES
import hexstrip
from hexstrip import INPUTS, Layout, Strip
from neural_search import native, bind, ptr, checked

bind('hxgp_strips', C.c_int, ptr, C.c_int, C.c_int, C.c_int, C.c_int64, C.c_int64, ptr, C.c_int)
bind('hxgp_strip_draw', C.c_int, ptr, C.c_int, C.c_int, ptr, ptr, ptr, ptr, ptr, ptr)
bind('hxgp_strip_read', C.c_int, ptr, C.c_int, ptr, ptr, ptr)
bind('hxgp_launch', C.c_int, ptr, ptr, ptr, C.c_int, ptr)

CELLS = 65536     # of one strip; the largest board of hexcrop fits
BOARDS = 4096     # of one batch
STEP = 4          # strip widths are multiples of it
FIXED = 4096      # what a forward costs besides its cells, in cells
PER_CELLS, PER_BOARDS, PER_TILES = range(3)    # what the varying side of a launch's grid counts
USED = [VALUES.index('value'), VALUES.index('doubt')]    # what the search takes of the values
UNSEEN = -1e30    # the policy of a cell that the network does not see: gumbel_feed.hpp


class Step(C.Structure):
    """One launch, as gumbel_batch.cpp declares it."""
    _fields_ = [('function', C.c_void_p), ('parameters', C.c_void_p)]+[
        (name, C.c_int32) for name in ('fixed', 'axis', 'measure', 'unit', 'block', 'reserved')]


class StripEngine:
    """The buffers and prepared launches of one frozen model."""

    def __init__(self, model):
        config = model.config
        self.inset, self.near, self.device = HALO-config.margin, config.near, model.stem.device
        self.fused = self.device.type == 'cuda' and model.net_kernels == 'fused'
        self.lock, self.stream, self.programs = threading.Lock(), None, {}
        self.input, self.output = (torch.empty(0, dtype=t, device=self.device) for t in (torch.uint8, torch.float32))
        if self.fused:
            c, wide = config.channels, config.policy_hidden+config.value_hidden
            self.x, self.y, self.z = (torch.empty((CELLS, c), dtype=torch.float16, device=self.device) for _ in range(3))
            self.pooled, self.shift, self.hidden = (torch.empty((BOARDS, n), device=self.device) for n in (2*c, c, wide))
            # What differs between launches: the addresses of the strip's arrays and its size.
            self.arrays = {k: C.c_void_p() for k in ('codes', 'mask', 'first', 'count', 'owner', 'tiles', 'policy', 'far', 'value')}
            self.sizes = {k: C.c_int() for k in ('cells', 'width', 'boards')}

    def __deepcopy__(self, memo):
        return None    # a copied model prepares its own

    def prepare(self, model, widths=range(12, 52, STEP)):
        """Load the kernels for these strip widths, before a clock runs; those for others load when one first occurs."""
        with self.lock, self._current(), torch.inference_mode():
            for width in widths if self.fused else ():
                self._program(model, width)

    def _current(self):
        """Makes the model's GPU the current one, whose kernels hexstrip then takes."""
        return torch.cuda.device(self.device if self.device.type == 'cuda' else -1)

    @torch.inference_mode()
    def launch(self, model, rows, staging):
        """Queue the forwards of every undecoded row of a native_dense.PackedRows on the current stream. Returns functions
        that decode them, to be called once the stream has passed; until then the host buffers in `staging` are taken."""
        if rows.count > BOARDS:
            raise ValueError(f'A batch of {rows.count} rows; the engine takes {BOARDS}')
        shapes = np.empty((rows.count, 3), np.int32)
        count = native.hxgp_strips(rows.ptr, self.inset, self.near, STEP, CELLS, FIXED, shapes.ctypes.data, len(shapes))
        checked(count >= 0)
        strips, size, results = [], 0, 0
        for width, height, boards in shapes[:count].tolist():
            band, places = hexstrip.band(width), {}
            for name, length in (('codes', height*width), ('mask', height*width), ('first', 4*boards+4), ('count', 4*boards),
                                 ('owner', 4*height), ('tiles', 16*(height//(band or height)+boards+1))):
                places[name], size = size, size+(length+63)//64*64
            strips.append((width, height, boards, band, places, results))
            results += height*width+(1+len(USED))*boards
        cuda = self.device.type == 'cuda'
        host = hexnet.staging_buffer(staging, 'strips', size, (), torch.uint8, cuda)
        answer = hexnet.staging_buffer(staging, 'answers', results, (), torch.float32, cuda)
        tiles = [native.hxgp_strip_draw(rows.ptr, i, band or height, *(host.data_ptr()+places[k] for k in (
            'codes', 'mask', 'first', 'count', 'owner', 'tiles'))) for i, (_, height, _, band, places, _) in enumerate(strips)]
        checked(min(tiles, default=0) >= 0)
        with self.lock, self._current():
            stream = torch.cuda.current_stream(self.device) if cuda else None
            if self.stream is not None and self.stream != stream:
                stream.wait_stream(self.stream)    # the buffers may still serve launches there
            self.stream = stream
            if len(self.input) < size:
                self.input = torch.empty(2*size, dtype=torch.uint8, device=self.device)
            if len(self.output) < results:
                self.output = torch.empty(2*results, device=self.device)
            self.input[:size].copy_(host, non_blocking=True)
            for (width, height, boards, band, places, at), runs in zip(strips, tiles):
                n = height*width
                mask = self.input[places['mask']:][:n]
                if self.fused and band:
                    base = self.output.data_ptr()+4*at
                    places = {k: self.input.data_ptr()+v for k, v in places.items()} | dict(policy=base, far=base+4*n, value=base+4*(n+boards))
                    self._run(model, width, n, boards, runs, places)
                else:
                    first = host[places['first']:][:4*boards+4].view(torch.int32).numpy()
                    part = lambda name, length: self.input[places[name]:][:length]
                    out = model.heads(Strip(Layout(np.diff(first)//width, width, self.device), part('codes', n),
                                                 part('count', 4*boards).view(torch.float32)), policy_only=True)
                    self.output[at:at+n+(1+len(USED))*boards] = torch.cat((out['spatial'][:, 0], out['far'][:, 0], out['value'][:, USED].flatten()))
                if self.near:
                    self.output[at:at+n].masked_fill_(mask == 0, UNSEEN)
            answer.copy_(self.output[:results], non_blocking=True)

        def decoder(index, n, boards, at):
            base = answer.data_ptr()+4*at
            return lambda: checked(native.hxgp_strip_read(rows.ptr, index, base, base+4*n, base+4*(n+boards)))
        return [decoder(i, height*width, boards, at) for i, (width, height, boards, _, _, at) in enumerate(strips)]

    def _run(self, model, width, n, boards, tiles, places):
        import hexcuda
        steps = self._program(model, width)
        for name, address in places.items():
            self.arrays[name].value = address
        self.sizes['cells'].value, self.sizes['width'].value, self.sizes['boards'].value = n, width, boards
        hexcuda.bind(hexcuda.context(self.device.index))
        hexcuda.check(native.hxgp_launch(hexcuda.launcher(), self.stream.cuda_stream, steps, len(steps), (C.c_int32*3)(n, boards, tiles)),
                      'launch of a strip')

    def _program(self, model, width):
        """The launches of a forward for strips of `width` cells."""
        if width not in self.programs:
            self.programs[width] = self._assemble(model, width)
        return self.programs[width][0]

    def _assemble(self, model, width):
        """The array of launches, and what must stay alive for them."""
        import hexcuda
        config, arrays = model.config, self.arrays
        c, h, v = config.channels, config.policy_hidden, config.value_hidden
        n, across, boards = (self.sizes[k] for k in ('cells', 'width', 'boards'))
        codes, mask, first, count = (arrays[k] for k in ('codes', 'mask', 'first', 'count'))
        steps, alive = [], []

        def add(kernel, block, measure, unit, *args, fixed=1, axis=0):
            values, pointers = hexcuda.parameters(args)
            alive.append((kernel, args, values, pointers))
            steps.append(Step(kernel.handle, C.cast(pointers, C.c_void_p), fixed, axis, measure, unit, block))

        def conv(x, weight, y, scale=None, bias=None, add_=None, inputs=c):
            run = hexstrip.conv_kernel(inputs, c, width, normed=scale is not None, add=add_ is not None, half=True)
            add(run, c, PER_CELLS, 64, x, mask, scale, bias, None, weight, add_, None, None, y, None, n, across)

        def pool(x, *norm):
            run = hexstrip.kernel('pool', C=c, MAX=1, NORM=int(bool(norm)), HALF=1)
            add(run, 128, PER_BOARDS, 1, x, mask, first, count, self.pooled, None, *norm, fixed=c//32, axis=1)

        def dense(x, layer, y, stride, relu=0, bias=None):
            outputs, inputs = layer[0].shape
            run = hexstrip.kernel('dense', CI=inputs, CO=outputs, FROM=stride, RELU=relu)
            add(run, 256, PER_BOARDS, 8, x, layer[0].T.contiguous(), layer[1], y, boards, fixed=-(-outputs//32), axis=1)
        stem, *blocks = model._pack()
        add(hexstrip.kernel('features', HALF=1), 128, PER_CELLS, 128, codes, self.y, n, across)
        conv(self.y, stem, self.x, inputs=INPUTS)
        for scale1, bias1, weight1, taps, pool_weight, pool_bias, scale2, bias2, weight2 in blocks:
            conv(self.x, weight1, self.y, scale1, bias1)
            shift = None
            if pool_weight is not None:
                pool(self.y), dense(self.pooled, (pool_weight, pool_bias), self.shift, 2*c)
                shift = self.shift
            line, rows = hexstrip.line_kernel('line', c, width, BIAS=int(shift is not None), REVERSE=0, HALF=1)
            add(line, rows*8, PER_TILES, 1, self.y, mask, arrays['tiles'], shift, None, taps, self.z, None, fixed=c//16, axis=1)
            conv(self.z, weight2, self.x, scale2, bias2, add_=self.x)    # each cell reads its own sum before writing it
        norm = [p.to(torch.float16) for p in model.norm()]
        pool(self.x, *norm)
        # One layer for the policy's context, which includes the bias of its hidden units, and the hidden units of the value.
        dense(self.pooled, (torch.cat((model.policy_context.weight, model.value_hidden.weight)),
                            torch.cat((model.policy_hidden.bias, model.value_hidden.bias))), self.hidden, 2*c)
        dense(self.pooled, (model.far.weight[:1], model.far.bias[:1]), arrays['far'], 2*c)
        dense(self.hidden[:, h:], (model.value.weight[USED], model.value.bias[USED]), arrays['value'], h+v, relu=1)
        add(hexstrip.kernel('policy', C=c, H=h, FROM=h+v), 128, PER_CELLS, 64, self.x, *norm, hexstrip.pack(model.policy_hidden.weight[:, None]),
            self.hidden, arrays['owner'], model.spatial.weight[0].contiguous(), model.spatial.bias[:1], arrays['policy'], n, across)
        return (Step*len(steps))(*steps), alive
