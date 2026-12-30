/* A near HexNet2 on WebGPU, from the weight file of the CPU kernel (simd.mjs) and with shaders of its own
 * (gpu-shader.mjs). One submission evaluates up to 64 boards of any shape. Only the cells that the network draws go
 * through its layers, so nothing is padded and no shape needs a pipeline of its own. Two submissions can be under way,
 * each with its own description of the boards and its own readback buffer. */
import {compact} from './encode.mjs';
import shader from './gpu-shader.mjs';
import {Kernel} from './simd.mjs';

const BOARDS = 64, CELLS = 256 * 256, C = 96, POLICY = 32, VALUE = 128;
const WORDS = 6 * BOARDS + 4 * CELLS, READ = 4 * (2 * BOARDS + CELLS), PARAMS = 64;
const UNSEEN = Math.fround(-1e30);   // the policy of a cell that the network does not draw (gumbel_feed.hpp)
/** How far a prediction may lie from the CPU kernel's, whose weights are rounded to 16 bits, on a working GPU. */
const DRIFT = .005;

/** The offsets of a network's tensors and its weights as floats, every tensor on a boundary of four. */
export function unpack(bytes) {
  const [magic, inset, depth, pooled, policy, value, near] = new Uint32Array(bytes, 0, 7);
  if (magic !== 0x32535848 || inset !== 4 || near !== 4 || depth !== 6 || policy !== POLICY || value !== VALUE)
    throw new Error('Not a near network of 6 blocks of 96 channels');
  const data = new Float32Array(bytes.byteLength / 2 + 12);   // at most a float for every 16-bit weight, and the alignment
  let pos = 28, top = 0;
  const take = (Type, length) => {
    const start = pos;
    pos += length * Type.BYTES_PER_ELEMENT;
    if (pos > bytes.byteLength) throw new Error('Truncated weights');
    return new Type(bytes, start, length);
  };
  const floats = count => {
    const base = top;
    data.set(take(Float32Array, count), top);
    top += count + 3 & ~3;
    return base;
  };
  // The file holds pairs of inputs within tiles of 12 outputs (export_simd). The shader reads [tap, input, output].
  const conv = inputs => {
    const k = 7 * inputs, base = top, weights = take(Int16Array, C * k), scales = take(Float32Array, C);
    let from = 0;
    for (let tile = 0; tile < C; tile += 12) for (let i = 0; i < k; i += 2) for (let o = tile; o < tile + 12; o++) {
      data[base + i * C + o] = weights[from++] * scales[o];
      data[base + i * C + C + o] = weights[from++] * scales[o];
    }
    top += C * k;
    return base;
  };
  const linear = (inputs, outputs) => floats((inputs + 1) * outputs);
  const stem = conv(32), blocks = Array.from({length: depth}, (_, i) => ({norm1: floats(2 * C), conv1: conv(C),
    line: floats(33 * C), pool: pooled >> i & 1 ? linear(2 * C, C) : null, norm2: floats(2 * C), conv2: conv(C)}));
  const net = {inset, near, stem, blocks, norm: floats(2 * C), context: linear(2 * C, POLICY), hidden: linear(C, POLICY),
    policy: linear(POLICY, 1), far: linear(2 * C, 1), valueHidden: linear(2 * C, VALUE), value: linear(VALUE, 1)};
  if (pos !== bytes.byteLength) throw new Error('Weights left over');
  return {net, weights: data.subarray(0, top)};
}

/** The dispatches of one submission: {entry, tile, y, words}, where a workgroup covers `tile` cells, or one board when
 * it is 0. The residual write of a layer already applies the next layer's norm and activation. Without a drawn cell only
 * the board heads run, whose biases still give a far logit and a value. */
export function program(net, cells = true) {
  const heads = [net.context, net.hidden, net.policy, net.far, net.valueHidden, net.value], steps = [];
  let readY = 0;
  const add = (entry, tile, y = 1, matrix = 0, affine = 0, kind = 0) =>
    steps.push({entry, tile, y, words: [readY, matrix / 4, affine / 4, kind, ...heads.map(at => at / 4)]});
  const conv = (matrix, affine, kind) => { add('hexConv', 32, 3, matrix, affine, kind); readY ^= 1; };
  if (cells) {
    add('prepare', 64);
    conv(net.stem, net.blocks[0].norm1, 0);
    net.blocks.forEach((block, i) => {
      conv(block.conv1, 0, 1);
      if (block.pool != null) add('boardPool', 0, 1, block.pool);
      add('lineAct', 4, 1, block.line, block.norm2, Number(block.pool != null));
      readY ^= 1;
      conv(block.conv2, net.blocks[i + 1]?.norm1 ?? net.norm, 2);
    });
  }
  add('headPool', 0);
  if (cells) add('policyHead', 4);
  return steps;
}

/** How many of `boards` from `first` on fit into one submission. */
export function fit(boards, first, inset) {
  let end = first, area = 0;
  while (end < boards.length && end - first < BOARDS) {
    const {width, height} = boards[end], size = Math.max(0, width - 2 * inset) * Math.max(0, height - 2 * inset);
    if (width > 256 || height > 256) throw new Error('A board wider than the network takes');
    if (area + size > CELLS) break;
    area += size; end++;
  }
  return end - first;
}

/**
 * Describes `boards` for the shaders in `meta`: six words a board (its first cell, its cells, its grid, width, height and
 * the stones left in the turn), three a drawn cell (board, place in the grid, the crop's bits), then the grids, which hold
 * each cell's number from 1 and 0 where nothing is drawn. Drawn are the cells within `near` steps of a stone. A board's
 * crop is its own `crop` or lies at `pointer` in the memory of `native`. Returns {cells, words}.
 */
export function draw(meta, boards, {inset, near}, native) {
  const count = boards.length, sizes = boards.map(b => [Math.max(0, b.width - 2 * inset), Math.max(0, b.height - 2 * inset)]);
  const area = sizes.reduce((sum, [w, h]) => sum + w * h, 0), grids = 6 * count + 3 * area;
  meta.fill(0, grids, grids + area);
  let cells = 0, base = grids;
  boards.forEach((board, b) => {
    const [w, h] = sizes[b], stride = board.width, origin = inset * (stride + 1), first = cells;
    const crop = board.crop ?? native.view(Uint8Array, board.pointer, stride * board.height);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      if (!(crop[origin + y * stride + x] & 3)) continue;
      for (let d = Math.max(-near, -y); d <= Math.min(near, h - 1 - y); d++) {
        const row = base + (y + d) * w;
        meta.fill(1, row + Math.max(0, x - near, x - near - d), row + Math.min(w, x + near + 1, x + near - d + 1));
      }
    }
    for (let cell = 0; cell < w * h; cell++) {
      if (!meta[base + cell]) continue;
      const x = cell % w;
      meta.set([b, cell, crop[origin + (cell - x) / w * stride + x]], 6 * count + 3 * cells);
      meta[base + cell] = ++cells;
    }
    meta.set([first, cells - first, base, w, h, board.remaining], 6 * b);
    base += w * h;
  });
  const gap = 3 * (area - cells);   // the grids move up to the last drawn cell
  meta.copyWithin(grids - gap, grids, grids + area);
  for (let b = 0; b < count; b++) meta[6 * b + 2] -= gap;
  return {cells, words: grids - gap + area};
}

/** The promise of `submit()`, which rejects with any error the device found in it. The scopes are taken off again before
 * anything else can run, so that two submissions do not see each other's errors. */
async function checked(device, submit) {
  const kinds = ['validation', 'out-of-memory', 'internal'];
  for (const kind of kinds) device.pushErrorScope(kind);
  let work;
  try { work = submit(); } catch (error) { work = Promise.reject(error); }
  const [done, ...scopes] = await Promise.allSettled([work, ...kinds.map(() => device.popErrorScope())]);
  for (const scope of scopes) if (scope.reason || scope.value) throw scope.reason ?? new Error(scope.value.message);
  if (done.status === 'rejected') throw done.reason;
  return done.value;
}

function buffer(device, size, usage) {
  if (size > device.limits.maxBufferSize || (usage & GPUBufferUsage.STORAGE && size > device.limits.maxStorageBufferBindingSize))
    throw new Error('The adapter cannot hold this many cells');
  return device.createBuffer({size, usage});
}

/** What one submission owns: the description of its boards and the buffer its result is read from. */
class Slot {
  constructor(device) {
    this.packet = new Uint32Array(2 + WORDS);
    this.read = buffer(device, READ, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
    this.waiting = 0;
    this.last = Promise.resolve();
  }
  /** Runs `work(this)` after what the slot already has, and at once when it has nothing. */
  add(work) {
    const result = this.waiting++ ? this.last.then(() => work(this)) : work(this), done = () => { this.waiting--; };
    this.last = result.then(done, done);
    return result;
  }
}

/** The logits of legal `cells` (places on the board, or -1 outside) from `drawn(cell)`, where a cell that the network
 * does not draw is UNSEEN: all of those share the far logit. */
function legalLogits(cells, far, drawn) {
  const logits = Float64Array.from(cells, cell => cell < 0 ? UNSEEN : drawn(cell)), unseen = logits.filter(x => x === UNSEEN).length;
  return unseen ? logits.map(x => x === UNSEEN ? far - Math.log(unseen) : x) : logits;
}

export class GpuNetwork {
  static async create({native, bytes, version}) {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error('No WebGPU adapter');
    const device = await adapter.requestDevice();
    try {
      const network = await checked(device, () => new GpuNetwork(device, native, version, unpack(bytes)).compile());
      await network.verify(bytes);
      return network;
    } catch (error) { device.destroy(); throw error; }
  }

  constructor(device, native, version, {net, weights}) {
    Object.assign(this, {device, native, version, net, precision: 'fp32', threads: 1, timings: null, inFlight: 2,
      closed: false, closing: null, fault: null, scratch: 0, capacity: 0, pipelines: {}});
    device.lost.then(info => { this.fault ??= new Error(`WebGPU device lost: ${info.message}`); });
    device.addEventListener('uncapturederror', event => { this.fault ??= new Error(event.error.message); });
    const {STORAGE, COPY_DST, COPY_SRC, UNIFORM} = GPUBufferUsage, stride = Math.max(PARAMS, device.limits.minUniformBufferOffsetAlignment);
    this.steps = [program(net), program(net, false)];   // of boards with drawn cells, and without any
    const steps = this.steps.flat(), params = new Uint32Array(steps.length * stride / 4);
    steps.forEach((step, i) => { step.offset = i * stride; params.set(step.words, step.offset / 4); });
    this.buffers = [buffer(device, params.byteLength, UNIFORM | COPY_DST), buffer(device, weights.byteLength, STORAGE | COPY_DST),
      buffer(device, 4 * (2 + WORDS), STORAGE | COPY_DST), null, null, null, buffer(device, 4 * BOARDS * C, STORAGE),
      buffer(device, READ, STORAGE | COPY_SRC), null];
    device.queue.writeBuffer(this.buffers[0], 0, params);
    device.queue.writeBuffer(this.buffers[1], 0, weights);
    this.slots = [new Slot(device), new Slot(device)];
  }

  async compile() {
    const {device} = this, module = device.createShaderModule({code: shader});
    this.layout = device.createBindGroupLayout({entries: this.buffers.map((_, binding) => ({binding, visibility: GPUShaderStage.COMPUTE,
      buffer: binding ? {type: binding <= 2 ? 'read-only-storage' : 'storage'} : {type: 'uniform', hasDynamicOffset: true, minBindingSize: PARAMS}}))});
    const layout = device.createPipelineLayout({bindGroupLayouts: [this.layout]});
    await Promise.all([...new Set(this.steps.flat().map(step => step.entry))].map(async entryPoint => {
      this.pipelines[entryPoint] = await device.createComputePipelineAsync({layout, compute: {module, entryPoint}});
    }));
    return this;
  }

  /** Compares this device with the CPU kernel, which reads the same weights, so that no driver plays that computes wrongly. */
  async verify(bytes) {
    const histories = [[[0, 0]], [[0, 0], [1, 0]], [[0, 0], [1, 0], [0, 1], [5, 0], [6, 0]], [[0, 0], [6, 0], [6, 7], [12, 7], [11, 8]]];
    const leaves = histories.map(history => ({history, actions: this.native.legal(history)})), found = await this.evaluate(leaves);
    const kernel = new Kernel(this.native, bytes);
    const odds = logits => { const p = logits.map(x => Math.exp(x - Math.max(...logits))), sum = p.reduce((a, b) => a + b); return p.map(x => x / sum); };
    try {
      leaves.forEach(({history, actions}, i) => {
        const board = compact(history, actions, this.net.inset), output = kernel.output(board, kernel.forward(board));
        const a = odds(legalLogits(board.cells, output[0], cell => output[2 + cell])), b = odds(found[i].logits);
        const off = Math.max(Math.abs(Math.tanh(output[1] / 2) - found[i].q[0]), ...a.map((x, j) => Math.abs(x - b[j])));
        if (!(off < DRIFT)) throw new Error(`This GPU computes the network wrongly (off by ${off})`);
      });
    } finally { kernel.close(); }
  }

  /** Room for the activations of `cells` cells. */
  reserve(cells) {
    if (this.group && cells <= this.capacity) return;
    this.capacity = 2 ** Math.ceil(Math.log2(Math.max(1024, cells)));
    for (const [binding, words] of [[3, C], [4, C], [5, C], [8, 40]]) {
      this.buffers[binding]?.destroy();   // what is already submitted still finishes
      this.buffers[binding] = buffer(this.device, 4 * words * this.capacity, GPUBufferUsage.STORAGE);
    }
    this.group = this.device.createBindGroup({layout: this.layout, entries: this.buffers.map((buffer, binding) =>
      ({binding, resource: binding ? {buffer} : {buffer, size: PARAMS}}))});
  }

  /** Sends the boards that `slot` describes. Resolves when their result can be read. */
  submit(slot, count, {cells, words}) {
    if (this.fault) throw this.fault;
    this.reserve(cells);
    const {device, buffers} = this, encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
    for (const step of this.steps[cells ? 0 : 1]) {
      pass.setPipeline(this.pipelines[step.entry]);
      pass.setBindGroup(0, this.group, [step.offset]);
      pass.dispatchWorkgroups(step.tile ? Math.ceil(cells / step.tile) : count, step.y);
    }
    pass.end();
    const size = 4 * (2 * count + cells);
    encoder.copyBufferToBuffer(buffers[7], 0, slot.read, 0, size);
    slot.packet[0] = count;
    slot.packet[1] = cells;
    device.queue.writeBuffer(buffers[2], 0, slot.packet, 0, 2 + words);
    device.queue.submit([encoder.finish()]);
    return slot.read.mapAsync(GPUMapMode.READ, 0, size);
  }

  /** One submission: `take(meta, output)` gets the boards' description (draw) and the logits, far and value of every
   * board and then the policy of every drawn cell. Returns false when it was stopped. A failure of the device names the
   * session stage, so that the page goes on with the CPU kernel (engine-worker.mjs). */
  async forward(slot, boards, stop, take) {
    if (this.closed || stop()) return false;
    const meta = slot.packet.subarray(2), count = boards.length, drawn = draw(meta, boards, this.net, this.native);
    try {
      let output;
      try {
        await checked(this.device, () => this.submit(slot, count, drawn));
        if (this.fault) throw this.fault;
        output = new Float32Array(slot.read.getMappedRange(0, 4 * (2 * count + drawn.cells)));
        if (!output.every(Number.isFinite)) throw new Error('Nonfinite network predictions');
      } catch (error) {
        this.fault ??= error;
        throw Object.assign(new Error(error.message), {stage: {name: 'session', provider: 'webgpu'}});
      }
      if (this.closed || stop()) return false;
      take(meta, output);
      return true;
    } finally { if (slot.read.mapState === 'mapped') slot.read.unmap(); }
  }

  /** All of `boards` in as many submissions as they need: `take(first, count, meta, output)` for each. Resolves once none
   * is under way any more, to false when one was stopped. */
  async run(boards, stop, take) {
    const parts = [];
    for (let first = 0, count; first < boards.length; first += count) {
      count = fit(boards, first, this.net.inset);
      const from = first, part = boards.slice(first, first + count), [a, b] = this.slots;
      parts.push((a.waiting <= b.waiting ? a : b).add(slot => this.forward(slot, part, stop, (meta, output) => take(from, part.length, meta, output))));
    }
    const done = await Promise.allSettled(parts), failed = done.find(part => part.status === 'rejected');
    if (failed) throw failed.reason;
    return done.every(part => part.value);
  }

  /** Predictions [{logits, q}] for leaves [{history, actions}], as hexnet.DenseEvaluator.evaluate gives them. */
  async evaluate(leaves) {
    const boards = leaves.map(({history, actions}) => compact(history, actions, this.net.inset)), result = [];
    const whole = await this.run(boards, () => false, (first, count, meta, output) => {
      for (let b = 0; b < count; b++) {
        const {cells} = boards[first + b], grid = meta[6 * b + 2];
        const logits = legalLogits(cells, output[2 * b], cell => meta[grid + cell] ? output[2 * count + meta[grid + cell] - 1] : UNSEEN);
        result[first + b] = {logits, q: new Float64Array(cells.length).fill(Math.tanh(output[2 * b + 1] / 2))};
      }
    });
    if (!whole) throw new Error('The network was closed');
    return result;
  }

  /** The rows of a search's NativeBatch (search.mjs), which takes each board's logits as the CPU kernel writes them. */
  async evaluateNative(batch, {stop = () => batch.owner.done()} = {}) {
    const boards = batch.crops(), {inset} = this.net;
    this.scratch ||= this.native.alloc(4 * (2 + CELLS));
    batch.inference = {rows: 0, physical: 0, forwards: 0};
    return this.run(boards, stop, (first, count, meta, output) => {
      for (let b = 0; b < count; b++) {
        const [from, cells, , w, h] = meta.subarray(6 * b, 6 * b + 5), row = this.native.view(Float32Array, this.scratch, 2 + w * h);
        row.fill(UNSEEN, 2);
        row.set(output.subarray(2 * b, 2 * b + 2));
        for (let n = from; n < from + cells; n++) row[2 + meta[6 * count + 3 * n + 1]] = output[2 * count + n];
        batch.decodeBoard(boards[first + b].row, inset, this.scratch);
      }
      batch.inference.rows += count; batch.inference.physical += count; batch.inference.forwards++;
    });
  }

  /** Mean ms of `repeats` evaluations of `count` boards of side `size`, whose cells are all drawn. */
  async time(count, size, repeats) {
    const crop = Uint8Array.from({length: size * size}, (_, i) => i % size % 4 || (i / size | 0) % 4 ? 4 : 1);
    const boards = new Array(count).fill({crop, height: size, width: size, remaining: 2}), run = () => this.run(boards, () => false, () => {});
    await run();
    const start = performance.now();
    for (let i = 0; i < repeats; i++) await run();
    return (performance.now() - start) / repeats;
  }

  close() {
    this.closed = true;
    return this.closing ??= Promise.all(this.slots.map(slot => slot.last)).then(() => {
      if (this.scratch) this.native.m._free(this.scratch);
      this.device.destroy();
    });
  }
}
