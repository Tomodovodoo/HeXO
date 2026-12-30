/* Bubble running in the browser: the page-side handle of worker.mjs. */

import {WEBGPU} from './device.mjs';

/** Work per stone and root query nodes per level on WebGPU, from Quick to Deep four times the served page's
 * (python/play.py PRESETS): the search there is batched (worker.mjs BATCHED). */
export const GPU_PRESETS = {lightning: {simulations: 16, solver_nodes: 1024}, quick: {simulations: 256, solver_nodes: 2048},
  standard: {simulations: 1024, solver_nodes: 4096}, strong: {simulations: 2048, solver_nodes: 8192},
  deep: {simulations: 4096, solver_nodes: 16384}, dangerous: {simulations: 65536, solver_nodes: 4000000}};
/** The same levels on WebAssembly, as the CPU server's ladder (python/play.py CPU_PRESETS). */
export const CPU_PRESETS = {lightning: {simulations: 4, solver_nodes: 512}, quick: {simulations: 8, solver_nodes: 1024},
  standard: {simulations: 16, solver_nodes: 2048}, strong: {simulations: 32, solver_nodes: 4096},
  deep: {simulations: 64, solver_nodes: 8192}, dangerous: {simulations: 1024, solver_nodes: 131072}};
/** The ladder of this device: GPU_PRESETS on WebGPU, CPU_PRESETS on WebAssembly. */
export const PRESETS = WEBGPU ? GPU_PRESETS : CPU_PRESETS;
/** Initial milliseconds per two-stone turn until notePace has measured this
 * device. See docs/web-engine.md for the timings of the 6x96 network, and of ONNX on a CPU without its kernels. */
export function turnTimes(presets) {
  return presets === GPU_PRESETS ? {lightning: 50, quick: 170, standard: 620, strong: 1150, deep: 2200}
    : FAST_CPU ? {lightning: 40, quick: 40, standard: 120, strong: 210, deep: 460}
    : {lightning: 270, quick: 500, standard: 1100, strong: 1900, deep: 3400};
}

/** The proof workers of every Bubble search with solver nodes, the solver preset included: half the browser's threads
 * less one, from 1 to 8, so the page's main thread and inference keep the other half. */
export const PROOF_WORKERS = Math.max(1, Math.min(8, Math.floor((globalThis.navigator?.hardwareConcurrency || 4) / 2) - 1));

/**
 * Registers ../coi-sw.js (cross-origin isolation for static hosts that cannot send headers) and reloads once, so
 * ONNX Runtime's WebAssembly backend can use threads. Resolves false when the page is already isolated or cannot be.
 */
export async function isolate() {
  const workers = globalThis.navigator?.serviceWorker, script = new URL('../coi-sw.js', import.meta.url).href;
  if (globalThis.crossOriginIsolated || !workers || !isSecureContext || workers.controller?.scriptURL === script) return false;
  let registration;
  try {
    registration = await workers.register(script);
  } catch (error) {   // a host that refuses service workers still gets the engine, without WASM threads
    console.warn('Bubble (browser): no cross-origin isolation,', error.message);
    return false;
  }
  if (registration.active?.scriptURL === script) { location.reload(); return true; }
  const reload = worker => worker?.addEventListener('statechange', () => { if (worker.state === 'activated') location.reload(); });
  reload(registration.installing || registration.waiting);
  registration.addEventListener('updatefound', () => reload(registration.installing));
  return true;
}

import {EngineWorker} from './engine-worker.mjs';
import {json, workerUrl} from './assets.mjs';
import {deviceThreads, loadFiles, modelFiles, probe} from './network.mjs';

const BUNDLED = 'strip/manifest.json';

/** A released six-block strip comes first, since our own kernels run it. The bundled one also works in a checkout with no
 * exported models. A saved checkpoint always wins in the UI. */
async function networks() {
  const released = await json('model/networks.json').then(found => found.data.networks, () => []);
  // Keep the original single-manifest layout working for local exports.
  if (!released.length && await json('model/manifest.json').then(() => true, () => false)) return released;
  const strip = released.find(n => n.strip?.blocks === 6 && n.strip.channels === 96 && n.strip.margin === 4 && (n.strip.near || !WEBGPU));
  if (strip) return [strip, ...released.filter(n => n !== strip)];
  if (released.length && WEBGPU || released.some(n => n.name === '6x96')) return released;
  const bundled = await json(BUNDLED).then(found => found.data, () => null);
  if (!bundled?.strip) return released;
  const first = {name: '6x96', path: BUNDLED, model_version: bundled.model_version, strip: bundled.strip};
  return [first, ...released];
}
export const NETWORKS = await networks();
/** Spend some of the SIMD speedup on search. Small devices keep Lightning. */
export const FAST_CPU = !WEBGPU && Boolean(NETWORKS[0]?.strip) && deviceThreads() >= 4;

/** The manifest of network `name` relative to web/engine: the newest when null, model/manifest.json without a list. */
export function networkManifest(name = null) {
  const network = name === null ? NETWORKS[0] : NETWORKS.find(n => n.name === name);
  if (name !== null && !network) throw new Error(`Bubble has no network ${name}`);
  return network ? network.path ?? `model/${network.manifest}` : 'model/manifest.json';
}

export class BubbleEngine extends EngineWorker {
  /** `model` is the default manifest's path under web/engine; `prefer` 'wasm', 'webgpu-fp32' or 'webgpu-fp16' narrows the device choice. */
  constructor({model = networkManifest(), prefer = null, threads = null} = {}) {
    super(workerUrl('worker.mjs'), 'Bubble (browser)', {model, prefer, threads});
  }

  /** A static play session already compiled the search binary for its game rules. */
  load(progress, compiled) {
    if (compiled) this.options.compiled = compiled;
    return super.load(progress);
  }

  /** Files for startup and the seat's selected checkpoints, including CPU fallback. */
  async files(chosen = []) {
    const {provider, precisions} = await probe(this.options.prefer), {prefer} = this.options;
    const models = new Set([this.options.model, ...chosen.filter(name => NETWORKS.some(n => n.name === name)).map(networkManifest)]);
    const exports = await Promise.all([...models].map(model => modelFiles(precisions, model, provider, provider === 'webgpu' && !prefer)));
    const files = exports.flatMap(m => m.files);
    if (exports.every(m => m.own)) return files;
    return [...await loadFiles(provider, prefer || exports.every(m => m.simd)), ...files];
  }

  /**
   * Bubble's turn at `history` ([[q, r], ...]) with `budget` {simulations, solver_nodes, optional ms (a budget in
   * time: the turn's clock, simulations its ceiling), q_range_floor and
   * checkpoint, a NETWORKS name} (a PRESETS entry or a custom budget): the fields of python/play.py evaluate. Every stone runs the hybrid
   * scheduler (worker.mjs playTurn): `simulations` is its work per stone, and `solver_nodes` above 0 adds the root
   * queries at that node budget and the owner's proof frontier on PROOF_WORKERS proof workers (`solver_workers`
   * overrides the count). Optional solver_ms (the SOLVER preset) spends up to that long on proof work alone before the
   * turn (worker.mjs proveRoot). Under a clock `options.ms` is the turn's time and the budget a ceiling (see
   * worker.mjs). `options.line`, a seat's game key, continues that game's search graph; `options.known` is the game's
   * proof table (proof.mjs Proofs.list()) the turn may use. Checked local proof reuse is on by default;
   * `options.proofStamps = false` disables it. Aborting `signal` cancels it (rejects with an AbortError).
   */
  turn(history, budget, options = {}) {
    return this.call({type: 'turn', history, model: budget.checkpoint ? networkManifest(budget.checkpoint) : this.options.model,
      simulations: budget.simulations, solverNodes: budget.solver_nodes, solverWorkers: budget.solver_workers ?? PROOF_WORKERS,
      solverSlice: budget.solver_slice_ms ?? 8, solverTable: budget.solver_table_mb ?? 4, proveMs: budget.solver_ms ?? 0,
      proofStamps: options.proofStamps ?? true,
      batchSize: budget.batch_size, choice: options.choice ?? 'policy', qRangeFloor: budget.q_range_floor ?? 0,
      ms: options.ms ?? budget.ms ?? null, line: options.line ?? null, kind: options.kind ?? null,
      known: options.known ?? null, replay: options.replay ?? []}, options);
  }

  /** Loads network `checkpoint` (a NETWORKS name, the default when null) and starts the PROOF_WORKERS proof workers, so
   * a timed turn does not spend its clock on either. */
  prepare(checkpoint = null, options = {}) {
    return this.call({type: 'use', model: checkpoint ? networkManifest(checkpoint) : this.options.model, proofWorkers: PROOF_WORKERS}, options);
  }

  /** Network predictions [{actions, logits, q}] for each history, as hexnet.DenseEvaluator gives them (q broadcast). */
  evaluate(histories, options = {}) {
    return this.call({type: 'evaluate', histories}, options);
  }

  /** Forward latency in ms per batch, {size: {batch: ms}}. */
  bench(options = {}) {
    return this.call({type: 'bench', ...options});
  }
}
