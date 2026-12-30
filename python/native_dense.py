"""Native-owned crop batches. Python launches forwards; C++ packs and decodes rows."""
import ctypes as C
import time
import weakref
import numpy as np
import torch
import hexnet
from neural_search import native, bind, ptr, checked


bind('hxgp_new', ptr, ptr, ptr, C.c_int, C.c_int)
bind('hxgp_new_rect', ptr, ptr, ptr, C.c_int, C.c_int)
bind('hxgp_shape', C.c_int, ptr, C.c_int, ptr)
bind('hxgp_free', None, ptr)
bind('hxgp_groups', C.c_int, ptr)
bind('hxgp_mixed', C.c_int, ptr)
bind('hxgp_group', C.c_int, ptr, C.c_int, ptr)
bind('hxgp_pack', C.c_int, ptr, C.c_int, ptr, C.c_int64)
bind('hxgp_decode', C.c_int, ptr, C.c_int, C.c_int, C.c_int, ptr, C.c_int64)
bind('hxgp_outputs', C.c_int, ptr, ptr)
bind('hxgp_doubts', C.c_int, ptr, ptr)
bind('hxgp_costs_new', ptr)
bind('hxgp_costs_free', None, ptr)
bind('hxgp_costs_learn', C.c_int, ptr, ptr, C.c_int)
bind('hxgp_costs_stats', None, ptr, ptr)
bind('hxgp_plan', C.c_int, ptr, ptr, ptr, C.c_int, C.c_int)
bind('hxgp_plan_rect', C.c_int, ptr, ptr, ptr, C.c_int, C.c_int)
bind('hxgp_plan_rect_steps', C.c_int, ptr, ptr, ptr, C.c_int, C.c_int)
_quarantined = []  # Keep host storage alive when GPU completion cannot be established.


class PackingCosts:
    """One bounded native cost model for a frozen evaluator's graph lifetime."""
    def __init__(self):
        self.ptr = native.hxgp_costs_new()
        if not self.ptr:
            checked(False)
        self._free = weakref.finalize(self, native.hxgp_costs_free, self.ptr)
        self.fitted, self.calls = False, 0

    def sample(self):
        self.calls += 1
        return not self.fitted or self.calls % 8 == 0

    def learn(self, observations):
        rows = np.ascontiguousarray(observations, np.float64).reshape(-1, 3)
        status = native.hxgp_costs_learn(self.ptr, rows.ctypes.data, len(rows))
        checked(status)
        self.fitted = status == 2

    def stats(self):
        out = np.empty(4, np.float64)
        native.hxgp_costs_stats(self.ptr, out.ctypes.data)
        return dict(samples=int(out[0]), cell_ms=out[1], launch_ms=out[2], fitted=bool(out[3]))


class PackedRows:
    def __init__(self, trees, requests, merge_cells=32768, *, rectangular=False):
        trees, requests = np.ascontiguousarray(trees, np.uintp), np.ascontiguousarray(requests, np.int32)
        if trees.ndim != 1 or requests.ndim != 1 or len(trees) != len(requests):
            raise ValueError('Invalid packed batch handles')
        create = native.hxgp_new_rect if rectangular else native.hxgp_new
        self.ptr = create(trees.ctypes.data, requests.ctypes.data, len(requests), merge_cells)
        if not self.ptr:
            checked(False)
        self.count = len(requests)
        self._groups()

    @classmethod
    def from_native(cls, pointer, count):
        """Adopt an immutable service snapshot; close() owns its native deletion."""
        batch = cls.__new__(cls)
        batch.ptr, batch.count = pointer, count
        batch._groups()
        return batch

    def _groups(self):
        self.mixed = bool(native.hxgp_mixed(self.ptr))
        self.groups = []
        for index in range(native.hxgp_groups(self.ptr)):
            info = np.empty(3, np.int64)
            checked(native.hxgp_shape(self.ptr, index, info.ctypes.data))
            height, width, count = map(int, info)
            self.groups.append((height if height == width else (height, width), count))

    def plan(self, costs, limits, step, max_cells=None):
        if not self.ptr:
            raise ValueError('Packed batch closed')
        caps = np.ascontiguousarray([(side, side, cap) if isinstance(side, int) else (*side, cap)
                                     for side, cap in limits], np.int64).reshape(-1, 3)
        if max_cells is None:
            checked(native.hxgp_plan_rect(self.ptr, costs.ptr, caps.ctypes.data, len(caps), step))
        else:
            outer = [max(1, min(step, int(cap), max_cells//(int(h)*int(w)))) for h, w, cap in caps]
            caps = np.ascontiguousarray(np.c_[caps, outer], np.int64)
            checked(native.hxgp_plan_rect_steps(self.ptr, costs.ptr, caps.ctypes.data, len(caps), step))
        self._groups()

    def pack(self, index, output):
        side, count = self._group(index)
        height, width = (side, side) if isinstance(side, int) else side
        if output.dtype != np.uint8 or not output.flags.c_contiguous or not output.flags.writeable or output.shape != (count, 8, height, width):
            raise ValueError('Packed planes require a writable contiguous uint8 group')
        checked(native.hxgp_pack(self.ptr, index, output.ctypes.data, output.size))

    def decode(self, index, start, output):
        side, _ = self._group(index)
        height, width = (side, side) if isinstance(side, int) else side
        if output.dtype != np.float32 or not output.flags.c_contiguous or output.ndim != 2 or output.shape[1] != height*width+2:
            raise ValueError('Packed predictions require contiguous float32 rows')
        checked(native.hxgp_decode(self.ptr, index, start, len(output), output.ctypes.data, output.size))

    def _group(self, index):
        if not self.ptr or index < 0 or index >= len(self.groups):
            raise ValueError('Invalid or closed packed group')
        return self.groups[index]

    def outputs(self):
        if not self.ptr:
            raise ValueError('Packed batch closed')
        result = (ptr*4)()
        checked(native.hxgp_outputs(self.ptr, result))
        return result

    def doubts(self):
        """The squared error the network expects of each row's value as a win probability; 0 from one that does not say."""
        if not self.ptr:
            raise ValueError('Packed batch closed')
        result = np.empty(self.count)
        checked(native.hxgp_doubts(self.ptr, result.ctypes.data))
        return result

    def close(self):
        if self.ptr:
            native.hxgp_free(self.ptr)
            self.ptr = None


def take_staging(evaluator):
    """Check out a free host staging set. A launcher thread and its caller may both submit."""
    try:
        return evaluator.free.pop()
    except IndexError:
        return {}


class Forward:
    """A submitted batch owns its staging until the GPU's completion event finishes."""
    def __init__(self, evaluator, rows):
        self.evaluator, self.rows = evaluator, rows
        self.staging = take_staging(evaluator)
        self.chunks, self.strips, self.event = [], [], None
        self.costs, self.observations = None, {}

    def fence(self):
        """Let the batch complete when the GPU has passed this point of the current stream."""
        if self.evaluator.cuda:
            event = torch.cuda.Event(blocking=True)
            event.record()
            self.event = event
        return self

    def release(self):
        if self.evaluator.cuda and self.event is None:
            if self not in _quarantined:
                _quarantined.append(self)
            raise RuntimeError('GPU completion fence not established')
        if self.event is not None:
            try:
                self.event.synchronize()
            except BaseException:
                if self not in _quarantined:
                    _quarantined.append(self)
                raise
        self.chunks.clear()
        self.strips.clear()
        self.observations.clear()
        if self.staging is not None:
            self.evaluator.free.append(self.staging)
            self.staging = None
        if self in _quarantined:
            _quarantined.remove(self)

    def collect(self):
        try:
            if self.event is not None:
                self.event.synchronize()
            for decode in self.strips:
                decode()
            for index, start, output in self.chunks:
                began = time.perf_counter() if index in self.observations else 0.
                self.rows.decode(index, start, output.numpy())
                if index in self.observations:
                    self.observations[index][5] += (time.perf_counter()-began)*1000
            if self.costs is not None:
                samples = [[cells, launches, begin.elapsed_time(end)+pack_ms+decode_ms]
                           for cells, launches, begin, end, pack_ms, decode_ms in self.observations.values()]
                if samples:
                    self.costs.learn(samples)
            return self.rows
        finally:
            self.release()

    def close(self):
        try:
            self.release()
        finally:
            self.rows.close()


@torch.inference_mode()
def submit(evaluator, rows, max_cells=48*48*48):
    if evaluator.flat is not None:
        flight = evaluator.flat.submit(rows)
        if flight is not None:
            return flight
    handle = Forward(evaluator, rows)
    copy_predictions = getattr(evaluator, 'copy_predictions', None)
    launch = getattr(getattr(evaluator, 'model', None), 'launch', None)
    try:
        if launch is not None:    # hexnet2 takes tight strips instead of canvases
            handle.strips = launch(rows, handle.staging)
            return handle.fence()
        graph = evaluator.graph
        if evaluator.cuda and graph is not None and getattr(evaluator, 'packing_adaptive', True):
            costs = getattr(graph, 'packing_costs', None)
            if costs is None:
                costs = graph.packing_costs = PackingCosts()
            if rows.mixed:
                shapes = [(side, side) if isinstance(side, int) else side for side, _ in rows.groups]
                # A compatible union can amortize launches without dropping any row or legal cell.
                canvases = {(max(a[0], b[0]), max(a[1], b[1])) for a in shapes for b in shapes}
                limits = [] if graph.budget_exhausted else [(h if h == w else (h, w),
                          graph._limit(h if h == w else (h, w), graph.max_batch))
                          for h, w in sorted(canvases) if graph.supports((h, w))]
                rows.plan(costs, limits, evaluator.max_batch, max_cells)
            handle.costs = costs
        observe = handle.costs is not None and handle.costs.sample()
        # The planner can split a canvas into several groups to avoid graph padding.
        # Reserve them together. Uploads and deferred decodes both need disjoint rows.
        remaining = {}
        for side, count in rows.groups:
            remaining[side] = remaining.get(side, 0) + count
        for index, (side, count) in enumerate(rows.groups):
            height, width = (side, side) if isinstance(side, int) else side
            needed = remaining[side]
            remaining[side] -= count
            host = hexnet.staging_buffer(handle.staging, ('planes', side), needed, (8, height, width),
                                         torch.uint8, evaluator.cuda)[-count:]
            result = hexnet.staging_buffer(handle.staging, ('out', side), needed, (height*width+2,),
                                           torch.float32, evaluator.cuda)[-count:]
            began = time.perf_counter() if observe else 0.
            rows.pack(index, host.numpy())
            pack_ms = (time.perf_counter()-began)*1000 if observe else 0.
            graphed = evaluator.graph is not None and evaluator.graph.supports(side)
            step = max(1, min(evaluator.max_batch, max_cells//(height*width)))
            if graphed:
                step = min(step, graph._limit(side, graph.max_batch))
            if observe and graphed:
                pieces = [cap for start in range(0, count, step)
                          for _, cap in graph._segments(min(step, count-start), graph._limit(side, graph.max_batch), side)]
                if all((side, cap) in graph.graphs for cap in pieces):
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    begin.record()
                    handle.observations[index] = [sum(pieces)*height*width, len(pieces), begin, end, pack_ms, 0.]
            for start in range(0, count, step):
                size = min(step, count-start)
                x = host[start:start+size].to(evaluator.device, non_blocking=True)
                if not (evaluator.cuda and copy_predictions is not None
                        and callable(getattr(graph, 'copy_predictions', None))):
                    x = x.to(memory_format=evaluator.memory_format, dtype=torch.bfloat16 if evaluator.cuda else torch.float32)
                target = result[start:start+size]
                if copy_predictions is not None:
                    copy_predictions(x, target)
                else:
                    out = evaluator.predict(x)
                    packed = out['packed'] if 'packed' in out else torch.cat((out['policy'],
                        out['far'][:, None], out['value_logit'][:, None]), 1)
                    target.copy_(packed, non_blocking=True)
                handle.chunks.append((index, start, target))
            if index in handle.observations:
                handle.observations[index][3].record()
        return handle.fence()
    except BaseException as error:
        # A failure may follow an asynchronous copy. Do not recycle its host buffer early.
        if handle not in _quarantined:
            _quarantined.append(handle)
        try:
            if not getattr(error, 'gpu_unfenced', False):
                handle.fence()
            handle.close()
        except BaseException as cleanup_error:
            if hasattr(error, 'add_note'):
                error.add_note(f'packed submission cleanup failed: {cleanup_error}')
        finally:
            handle.rows.close()
        raise
