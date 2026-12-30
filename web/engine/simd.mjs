/* SIMD inference on native, unpadded byte crops. A focused search has one
 * to eight leaves in flight. Evaluate one here, the others on sibling workers. */
import {compact} from './encode.mjs';
import {nextTask} from './tasks.mjs';

const UNSEEN = Math.fround(-1e30);  // the policy of a cell that the network does not draw (gumbel_feed.hpp)

/** A network in one instance of gumbel.wasm. The weight buffer is borrowed
 * by C++, and the output buffer belongs to the network until its next call. */
export class Kernel {
  constructor(native, bytes) {
    this.n = native;
    this.weights = native.alloc(bytes.byteLength);
    native.view(Uint8Array, this.weights, bytes.byteLength).set(new Uint8Array(bytes));
    this.ptr = native.m._hxnet_new(this.weights, bytes.byteLength);
    if (!this.ptr) { native.m._free(this.weights); throw new Error(native.error()); }
    this.inset = new Uint32Array(bytes, 0, 2)[1];
    this.scratch = native.alloc(4 * (256 * 256 + 2));
  }
  forward({pointer, crop, height, width, remaining}) {
    if (crop) {
      if (crop.length !== height * width || crop.length > 256 * 256) throw new Error('Invalid SIMD board');
      this.n.view(Uint8Array, this.scratch, crop.length).set(crop);
      pointer = this.scratch;
    }
    const result = this.n.m._hxnet_forward(this.ptr, pointer, height, width, remaining);
    this.n.checked(result);
    return result;
  }
  output(board, pointer) {
    const d = 2 * this.inset;
    return this.n.view(Float32Array, pointer, 2 + Math.max(0, board.height - d) * Math.max(0, board.width - d));
  }
  close() {
    this.n.m._hxnet_free(this.ptr);
    this.n.m._free(this.weights);
    this.n.m._free(this.scratch);
  }
}

/** One outstanding board per helper. Only a byte per crop cell goes out
 * and one float per active cell plus two head logits comes back. */
class Helper {
  constructor() {
    this.worker = new Worker(new URL('./simd-worker.mjs', import.meta.url), {type: 'module'});
    this.worker.onmessage = ({data}) => {
      const {resolve, reject} = this.pending;
      this.pending = null;
      if (data.error) reject(new Error(data.error));
      else resolve(data);
    };
    this.worker.onerror = event => {
      this.error = new Error(event.message || 'Bubble inference worker failed');
      this.pending?.reject(this.error);
      this.pending = null;
    };
  }
  send(message, transfer = []) {
    if (this.error) return Promise.reject(this.error);
    if (this.pending) return Promise.reject(new Error('Bubble inference worker is busy'));
    return new Promise((resolve, reject) => {
      this.pending = {resolve, reject};
      this.worker.postMessage(message, transfer);
    });
  }
}

export class SimdNetwork {
  static async create(native, bytes, threads, version) {
    if (!Number.isInteger(threads) || threads < 1) throw new RangeError('Invalid SIMD thread count');
    threads = Math.min(threads, 8);
    const net = new SimdNetwork(native, bytes, threads, version);
    try {
      for (let i = 1; i < threads; i++) net.helpers.push(new Helper());
      await Promise.all(net.helpers.map(h => h.send({compiled: native.compiled, bytes})));
      return net;
    } catch (error) { net.close(); throw error; }
  }
  constructor(native, bytes, threads, version) {
    this.kernel = new Kernel(native, bytes);
    this.helpers = [];
    this.version = version;
    this.threads = threads;
    this.precision = 'int16';
    this.timings = null;
  }
  close() {
    if (this.closed) return;
    this.closed = true;
    for (const helper of this.helpers) helper.worker.terminate();
    this.kernel.close();
  }
  /** Raw policy requests and known proof edges are outside a NativeBatch. */
  async evaluate(leaves) {
    const kernel = this.kernel;
    return leaves.map(({history, actions}) => {
      const board = compact(history, actions, kernel.inset);
      const output = kernel.output(board, kernel.forward(board));
      const policy = Array.from(board.cells, i => i < 0 ? UNSEEN : output[i + 2]);
      const share = output[0] - Math.log(policy.filter(v => v === UNSEEN).length || 1);
      const logits = Float64Array.from(policy, v => v === UNSEEN ? share : v);
      return {logits, q: new Float64Array(logits.length).fill(Math.tanh(output[1] / 2))};
    });
  }
  async evaluateNative(batch, {stop = () => batch.owner.done()} = {}) {
    const kernel = this.kernel, boards = batch.crops();
    batch.inference = {rows: 0, physical: 0, forwards: 0};
    for (let first = 0; first < boards.length;) {
      if (stop()) return false;
      // Bound the combined activation workspace, as in the ONNX path.
      let end = first, cells = 0;
      while (end < boards.length && end - first < this.threads) {
        const {height, width} = boards[end];
        cells += height * width;
        if (end > first && cells > 64 * 32 * 32) break;
        end++;
      }
      const others = [];
      for (let j = first + 1; j < end; j++) {
        const {height, width, remaining, pointer} = boards[j];
        const crop = batch.n.view(Uint8Array, pointer, height * width).slice();
        others.push(this.helpers[j - first - 1].send({height, width, remaining, crop}, [crop.buffer]));
      }
      const board = boards[first];
      let results;
      try {
        batch.decodeBoard(board.row, kernel.inset, kernel.forward(board));
        results = await Promise.all(others);
      } catch (error) {
        await Promise.allSettled(others);
        throw error;
      }
      batch.inference.rows += end - first;
      batch.inference.physical += end - first;
      batch.inference.forwards++;
      if (stop()) return false;
      results.forEach((result, i) => {
        const other = boards[first + 1 + i], out = kernel.output(other, kernel.scratch);
        if (result.length !== out.length) throw new Error('Wrong SIMD prediction shape');
        out.set(result);
        batch.decodeBoard(other.row, kernel.inset, kernel.scratch);
      });
      first = end;
      if (end < boards.length) await nextTask();
    }
    return true;
  }
  async time(count, size, repeats) {
    // Stones four cells apart, so that a network which draws only the cells near them draws them all.
    const crop = Uint8Array.from({length: size * size}, (_, i) => i % size % 4 || (i / size | 0) % 4 ? 4 : 1);
    const board = {height: size, width: size, remaining: 2, crop};
    const run = async () => {
      for (let first = 0; first < count; first += this.threads) {
        const others = this.helpers.slice(0, count - first - 1).map(h => h.send(board));
        this.kernel.forward(board);
        await Promise.all(others);
      }
    };
    await run();
    const start = performance.now();
    for (let i = 0; i < repeats; i++) await run();
    return (performance.now() - start) / repeats;
  }
}
