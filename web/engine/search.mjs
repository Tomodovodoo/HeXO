/* Native Gumbel search (gumbel.wasm): trees and game graphs (the hxg_* ABI of src/gumbel.cpp), and the native graph
 * owner (src/gumbel_owner.cpp, the hybrid scheduler) that schedules their searches and proof frontier. */
import {nextTask} from './tasks.mjs';

export const GRAPH_LIMIT = 4096;  // expanded nodes a GameGraph keeps between searches, about 6 KB each

export class Native {
  /** The static page, search and inference workers can all instantiate one
   * compiled module. Each instance still owns its heap. */
  static async load(createModule, compiled) {
    if (!compiled) {
      const url = new URL('./gumbel.wasm', import.meta.url);
      if (url.protocol === 'file:') return new Native(await createModule());
      const response = await fetch(url);
      if (!response.ok) throw new Error(`gumbel.wasm: ${response.status}`);
      compiled = response.headers.get('Content-Type') === 'application/wasm'
        ? await WebAssembly.compileStreaming(response) : await WebAssembly.compile(await response.arrayBuffer());
    }
    const native = new Native(await createModule({instantiateWasm: (imports, ready) => ready(new WebAssembly.Instance(compiled, imports))}));
    native.compiled = compiled;
    return native;
  }
  /** Wraps an instantiated gumbel.mjs module. */
  constructor(module) {
    this.m = module;
  }
  view(type, pointer, length) {
    return new type(this.m.HEAPU8.buffer, pointer, length);
  }
  alloc(bytes) {
    return this.m._malloc(Math.max(8, bytes));
  }
  error() {
    return this.m.UTF8ToString(this.m._hxg_error());
  }
  checked(ok) {
    if (!ok) throw new Error(this.error());
  }
  /** Copies pairs [[q, r], ...] into a new int64 buffer; the caller frees it. */
  cells(points) {
    const pointer = this.alloc(16 * points.length), out = this.view(BigInt64Array, pointer, 2 * points.length);
    points.forEach(([q, r], i) => { out[2 * i] = BigInt(q); out[2 * i + 1] = BigInt(r); });
    return pointer;
  }
  /** Reads `count` int64 pairs at `pointer` as [[q, r], ...]. */
  pairs(pointer, count) {
    const data = this.view(BigInt64Array, pointer, 2 * count), out = new Array(count);
    for (let i = 0; i < count; i++) out[i] = [Number(data[2 * i]), Number(data[2 * i + 1])];
    return out;
  }
  /** neural_search.forced_line: the placements that finish an open game which `winner` wins by fours within `plies`, or []. */
  forcedLine(history, winner, plies) {
    const stones = this.cells(history), out = this.alloc(16 * Math.max(0, plies));
    try {
      const count = this.m._hxg_forced_line(stones, history.length, winner, plies, out);
      this.checked(count >= 0);
      return this.pairs(out, count);
    } finally {
      this.m._free(stones);
      this.m._free(out);
    }
  }
  board(history, read) {
    const board = this.m._hx_new();
    try {
      for (const [q, r] of history) if (!this.m._hx_play(board, BigInt(q), BigInt(r))) throw new Error(`Illegal placement: ${q}, ${r}`);
      return read(board);
    } finally {
      this.m._hx_free(board);
    }
  }
  /** {winner, player, remaining} of a placement history, from the engine's own rules. */
  game(history) {
    return this.board(history, b => ({winner: this.m._hx_winner(b), player: this.m._hx_player(b), remaining: this.m._hx_remaining(b)}));
  }
  /** Legal moves of a placement history in native (sorted) order. */
  legal(history) {
    return this.board(history, b => {
      const count = this.m._hx_moves(b, 0, 0), pointer = this.alloc(24 * count);
      try {
        this.m._hx_moves(b, pointer, count);
        const data = this.view(BigInt64Array, pointer, 3 * count), out = new Array(count);
        for (let i = 0; i < count; i++) out[i] = [Number(data[3 * i]), Number(data[3 * i + 1])];
        return out;
      } finally {
        this.m._free(pointer);
      }
    });
  }
}

/** Evaluation cache keyed like neural_search.EvaluationCache: colored stones, turn context and model version. */
export class EvaluationCache {
  constructor(capacity = 4096) {
    this.capacity = capacity;
    this.entries = new Map();
  }
  key(history, version) {
    const size = history.length, start = size % 2 || size === 0 ? size : size - 1;
    const stones = history.map(([q, r], i) => [q, r, ((i + 1) >> 1) % 2]).sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
    const previous = history.slice(Math.max(0, start - 2), start).map(p => [...p]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    return JSON.stringify([version, ((size + 1) >> 1) % 2, size % 2 ? 2 : 1, stones, history.slice(start, size), previous]);
  }
  get(key) {
    const value = this.entries.get(key);
    if (value !== undefined) { this.entries.delete(key); this.entries.set(key, value); }
    return value;
  }
  put(key, value) {
    this.entries.delete(key);
    this.entries.set(key, value);
    while (this.entries.size > this.capacity) this.entries.delete(this.entries.keys().next().value);
  }
}

/** Leaves that a second batch must have while the first is evaluated: a GPU takes about as long for one as for these. */
const FULL = 16;

/** The settings of how a tree searches, with their native setters: python/neural_search.py's of the same names. */
const SETTINGS = {qRangeFloor: '_hxg_q_range_floor', gumbelScale: '_hxg_gumbel_scale', puct: '_hxg_puct', urgency: '_hxg_urgency',
  threatNodes: '_hxg_threat_nodes', rootNoise: '_hxg_root_noise', roundBarrier: '_hxg_round_barrier', inFlight: '_hxg_in_flight'};

/**
 * One persistent search tree, read and settled from JavaScript and searched by a NativeOwner. `settings` are those
 * of `configure`. `limit`, when given, makes the tree a shared game graph keeping at most that many expanded nodes (see GameGraph).
 * `archiveBytes` optionally retains up to 256 dormant expansions under a payload/index allowance of at least 64 KiB;
 * active nodes and allocator residency are separate. `archiveForward` releases permanent colour conflicts with
 * the primary played board at safe owner points; leave it false to retain analysis for undo.
 */
export class NeuralSearch {
  constructor(native, {seed = 1740, tactics = false, graph = false, history = [], limit = null, archiveBytes = 0, archiveForward = false, model = null, ...settings} = {}) {
    this.n = native;
    this.m = native.m;
    this.model = model;
    this.ptr = this.m._hxg_new(BigInt(seed));
    if (!this.ptr) throw new Error('Native tree allocation failed');
    this.history = [];
    native.checked(this.m._hxg_tactics(this.ptr, tactics ? 1 : 0));
    native.checked(this.m._hxg_graph(this.ptr, graph ? 1 : 0));
    if (limit !== null) native.checked(this.m._hxg_share(this.ptr, BigInt(limit)));
    if (archiveBytes) native.checked(this.m._hxg_archive(this.ptr, BigInt(archiveBytes)));
    if (archiveForward) native.checked(this.m._hxg_archive_forward(this.ptr, 1));
    this.configure(settings);
    for (const point of history) this.advance(point);
  }
  /** Changes how the tree searches, from its next search on; its other settings stay. */
  configure(settings) {
    for (const [name, value] of Object.entries(settings)) {
      if (!(name in SETTINGS)) throw new TypeError(`Unknown search setting ${name}`);
      this.n.checked(this.m[SETTINGS[name]](this.ptr, Number(value)));
    }
  }
  close() {
    if (this.nativeOwner) throw new Error('Close the native owner before its graph');
    if (this.ptr) this.m._hxg_free(this.ptr);
    this.ptr = 0;
  }
  advance([q, r]) {
    if (this.nativeOwner) throw new Error('Close the native owner before advancing its graph');
    this.n.checked(this.m._hxg_advance(this.ptr, BigInt(q), BigInt(r)));
    this.history.push([q, r]);
  }
  /** [id, {history, actions}] of the next leaf; id 0 (nothing now) or -1 (an exact simulation) carries none. */
  request() {
    const id = this.m._hxg_next(this.ptr);
    if (id === -2) this.n.checked(0);
    if (id <= 0) return [id, null];
    const size = this.m._hxg_history(this.ptr, id, 0), count = this.m._hxg_legal(this.ptr, id, 0);
    const pointer = this.n.alloc(16 * Math.max(size, count));
    try {
      this.m._hxg_history(this.ptr, id, pointer);
      const history = this.n.pairs(pointer, size);
      this.m._hxg_legal(this.ptr, id, pointer);
      return [id, {history, actions: this.n.pairs(pointer, count)}];
    } finally {
      this.m._free(pointer);
    }
  }
  fulfill(id, actions, prediction) {
    const n = actions.length, a = this.n.cells(actions), l = this.n.alloc(8 * n), q = this.n.alloc(8 * n);
    try {
      this.n.view(Float64Array, l, n).set(prediction.logits);
      this.n.view(Float64Array, q, n).set(prediction.q);
      this.n.checked(this.m._hxg_fulfill(this.ptr, id, a, l, q, n));
    } finally {
      this.m._free(a); this.m._free(l); this.m._free(q);
    }
  }
  /**
   * Settles the root's stones `edges` (proof.mjs Proofs.edges) before a search, as python/play.py TurnSearch.request:
   * evaluates the root through `cache` (else `evaluate([{history, actions}])`, resolving to [{logits, q}]) when it has no
   * edges yet, then marks each edge exact for its winner within its distance, the stone itself included
   * (hxg_mark_exact): the mover's losses first, then its wins from the shortest. Later marks can tighten an already proven root and its stored parents.
   * Resolves to the edges the tree did not take, keyed as `edges`: those that are not root edges.
   */
  async settle(edges, {evaluate, cache = new EvaluationCache(), version = 'web'}) {
    const unmarked = new Map(edges);
    if (!edges.size) return unmarked;
    if (!this.m._hxg_stats(this.ptr, 0, 0, 0, 0)) {
      this.n.checked(this.m._hxg_begin(this.ptr, 1, 1));
      try {
        const [id, leaf] = this.request();
        if (id > 0) {
          const key = cache.key(leaf.history, version);
          let prediction = cache.get(key);
          if (prediction === undefined) {
            const [found] = await evaluate([leaf]);
            prediction = {logits: Float64Array.from(found.logits), q: Float64Array.from(found.q)};
            cache.put(key, prediction);
          }
          this.fulfill(id, leaf.actions, prediction);
        }
      } finally {
        this.m._hxg_cancel(this.ptr);
      }
    }
    const mover = ((this.history.length + 1) >> 1) % 2, won = edge => edge.winner === mover ? 1 : 0;
    const order = [...edges].sort(([, a], [, b]) => won(a) - won(b) || a.distance - b.distance || a.action[0] - b.action[0] || a.action[1] - b.action[1]);
    for (const [key, {action: [q, r], winner, distance}] of order) {
      if (this.m._hxg_mark_exact(this.ptr, BigInt(q), BigInt(r), winner, distance)) unmarked.delete(key);
    }
    return unmarked;
  }
  /** Root statistics as NeuralSearch.result: action, actions, visits, values, completed_q, policy, scores, exact fields. */
  facts() {
    const capacity = 100000, buffer = this.n.alloc(8 * capacity);
    try {
      const used = this.m._hxg_facts(this.ptr, buffer, capacity), words = this.n.view(BigInt64Array, buffer, used), facts = [];
      for (let i = 0; i < used && facts.length < 2048;) {
        const count = Number(words[i++]), winner = Number(words[i++]), plies = Number(words[i++]), history = [];
        for (let j = 0; j < count; j++) history.push([Number(words[i++]), Number(words[i++])]);
        facts.push({history, winner, plies});
      }
      return facts;
    } finally { this.m._free(buffer); }
  }
  proveLoss(winner, plies) { this.n.checked(this.m._hxg_prove_loss(this.ptr, winner, plies)); }

  result(choice = 'gumbel', credits = null) {
    const m = this.m, n = m._hxg_stats(this.ptr, 0, 0, 0, 0);
    const a = this.n.alloc(16 * n), v = this.n.alloc(4 * n), q = this.n.alloc(8 * n), s = this.n.alloc(8 * n), p = this.n.alloc(8 * n);
    const c = this.n.alloc(8 * n);
    const creditBuffer = credits === null ? 0 : this.n.alloc(8 * n);
    try {
      m._hxg_stats(this.ptr, a, v, q, s);
      if (credits === null) m._hxg_policy(this.ptr, p);
      else {
        if (credits.length !== n) throw Error('Policy credits do not match root actions');
        this.n.view(BigUint64Array, creditBuffer, n).set(credits.map(BigInt));
        if (m._hxg_policy_credits(this.ptr, creditBuffer, n, p) < 0) this.n.checked(0);
      }
      m._hxg_q(this.ptr, c);
      const actions = this.n.pairs(a, n), visits = Array.from(this.n.view(Int32Array, v, n));
      const values = Array.from(this.n.view(Float64Array, q, n)), scores = Array.from(this.n.view(Float64Array, s, n));
      const policy = Array.from(this.n.view(Float64Array, p, n)), completed_q = Array.from(this.n.view(Float64Array, c, n));
      let selected = -1;
      scores.forEach((score, i) => { if (Number.isFinite(score) && (selected < 0 || score > scores[selected])) selected = i; });
      const winner = m._hxg_exact(this.ptr), mover = ((this.history.length + 1) >> 1) % 2;
      const proven = winner < 0 ? 0 : winner === mover ? 1 : -1;
      if (choice === 'policy' && !proven && policy.some(p => p > 0)) {
        selected = 0;
        policy.forEach((p, i) => { if (p > policy[selected]) selected = i; });
      }
      return {action: selected >= 0 ? actions[selected] : null, actions, visits, values, completed_q, policy, scores,
        completed: m._hxg_completed(this.ptr), exact_winner: winner, proven, node_value: m._hxg_value(this.ptr),
        proof_plies: proven ? m._hxg_distance(this.ptr) : 0,
        proof_action: proven > 0 ? actions.filter((_, i) => Number.isFinite(scores[i])) : []};
    } finally {
      for (const pointer of [a, v, q, s, p, c, creditBuffer]) m._free(pointer);
    }
  }
}

/**
 * One game's shared search graph (python/neural_search.py GameGraph): the store keeps every node the game's searches
 * expanded, a search reads each stored child's visits and value as its edge's, and `at(history)` moves the root to any
 * position.
 */
export class GameGraph extends NeuralSearch {
  /** `id` is unique to this graph, across reloads, so a session can tell a rebuilt graph from the one it searched. */
  constructor(native, options = {}) {
    super(native, {...options, limit: options.limit ?? GRAPH_LIMIT});
    this.id = globalThis.crypto.randomUUID();
  }
  /** Independent sampling into the same game store. All views belong to the same graph-owner worker. */
  view(history = this.history, seed = 1740) {
    if (this.nativeOwner) throw new Error('Graph already has a native owner');
    if (!this.ptr) throw new Error('Graph is closed');
    const cells = this.n.cells(history);
    try {
      const ptr = this.m._hxg_view(this.ptr, cells, history.length, BigInt(seed));
      this.n.checked(ptr);
      const view = Object.create(GameGraph.prototype);
      Object.assign(view, {n: this.n, m: this.m, ptr, history: history.map(p => [...p]), id: globalThis.crypto.randomUUID()});
      return view;
    } finally { this.m._free(cells); }
  }
  /** Current-root issued/completed/cancelled, view pending, lifetime retired results, live game views. */
  counters() {
    const pointer = this.n.alloc(48);
    try {
      this.m._hxg_view_counters(this.ptr, pointer);
      const values = Array.from(this.n.view(BigUint64Array, pointer, 6), Number);
      return Object.fromEntries(['issued', 'completed', 'cancelled', 'pending', 'retired', 'views'].map((name, i) => [name, values[i]]));
    } finally { this.m._free(pointer); }
  }
  /** Dormant payload/index estimates; excludes allocator pools and process memory. */
  archive() {
    const pointer = this.n.alloc(80);
    try {
      if (!this.m._hxg_archive_stats(this.ptr, pointer)) return null;
      const values = Array.from(this.n.view(BigInt64Array, pointer, 10), Number);
      return Object.fromEntries(['nodes', 'bytes', 'limit', 'retained', 'reused', 'discarded', 'compatible',
        'index_bytes', 'indexed_cells', 'focus_stones'].map((name, i) => [name, values[i]]));
    } finally { this.m._free(pointer); }
  }
  /** Direct completed comparison credits, excluding inherited visits, in result() action order. */
  credits() {
    const count = this.m._hxg_root_credits(this.ptr, 0), pointer = this.n.alloc(8 * count);
    try {
      this.m._hxg_root_credits(this.ptr, pointer);
      return Array.from(this.n.view(BigUint64Array, pointer, count), Number);
    } finally { this.m._free(pointer); }
  }
  /** Moves the root to the position after `history`, keeping every node's statistics. */
  at(history) {
    if (this.nativeOwner) throw new Error('Close the native owner before moving its graph');
    const cells = this.n.cells(history);
    try {
      this.n.checked(this.m._hxg_root_at(this.ptr, cells, history.length));
    } finally {
      this.m._free(cells);
    }
    this.history = history.map(([q, r]) => [q, r]);
  }
}

/** Immutable native row snapshots. Network.forward reads a JS-owned input copy,
 * so WASM memory growth while it awaits inference cannot detach that input. */
export class NativeBatch {
  constructor(owner, count) {
    this.owner = owner; this.n = owner.n; this.m = owner.m; this.count = count; this.ptr = 0;
    this.ids = this.n.alloc(8 * count);
    const trees = this.n.alloc(4 * count), requests = this.n.alloc(4 * count);
    try {
      this.n.checked(this.m._hxgf_take(owner.feed, count, this.ids, trees, requests, 0, 0, 0n));
      this.ptr = this.m._hxgp_new_rect(trees, requests, count, 0);
      this.n.checked(this.ptr);
      owner.batches.add(this);
      this.groups = [];
      const info = this.n.alloc(24);
      try {
        for (let i = 0; i < this.m._hxgp_groups(this.ptr); i++) {
          this.n.checked(this.m._hxgp_shape(this.ptr, i, info));
          const [height, width, rows] = Array.from(this.n.view(BigInt64Array, info, 3), Number);
          this.groups.push({size: Math.max(height, width), height, width, rows});
        }
      } finally { this.m._free(info); }
    } catch (error) {
      // A failed snapshot still leaves submitted feed IDs. Cancel detaches
      // subscribers; the caller then abandons only after inference has settled.
      if (this.ptr) this.m._hxgp_free(this.ptr);
      this.ptr = 0; this.m._free(this.ids); this.ids = 0; owner.cancel();
      owner.batches.delete(this);
      throw error;
    } finally { this.m._free(trees); this.m._free(requests); }
  }
  /** Borrow the byte crops until this batch is closed. Keep offsets, since
   * the graph or network can grow the heap between evaluations. */
  crops() {
    if (!this.ptr) throw new Error('Native batch is closed');
    const info = this.n.alloc(12), rows = [];
    try {
      for (let row = 0; row < this.count; row++) {
        const pointer = this.m._hxgp_crop(this.ptr, row, info);
        if (!pointer) continue;  // already completed, outside the encoder's span
        const [height, width, remaining] = this.n.view(Int32Array, info, 3);
        rows.push({row, pointer, height, width, remaining});
      }
    } finally { this.m._free(info); }
    return rows;
  }
  decodeBoard(row, inset, result) {
    if (!this.ptr) throw new Error('Native batch is closed');
    const [far, value] = this.n.view(Float32Array, result, 2);
    this.n.checked(this.m._hxgp_board_decode(this.ptr, row, inset, result + 8, far, value));
  }
  features(group, start, count) {
    if (!this.ptr) throw new Error('Native batch is closed');
    const {height, width} = this.groups[group];
    const length = count * 20 * height * width, buffer = this.n.alloc(4 * length);
    try {
      this.n.checked(this.m._hxgp_features(this.ptr, group, start, count, buffer, BigInt(length)));
      return this.n.view(Float32Array, buffer, length).slice();
    } finally { this.m._free(buffer); }
  }
  decode(group, start, count, {policy, far, value}) {
    if (!this.ptr) throw new Error('Native batch is closed');
    const {height, width} = this.groups[group], area = height * width;
    if (policy.length !== count * area || far.length !== count || value.length !== count) throw new Error('Wrong native prediction shape');
    // Allocate before making heap views, since any allocation may grow memory.
    const p = this.n.alloc(4 * policy.length), f = this.n.alloc(4 * count), v = this.n.alloc(4 * count);
    try {
      this.n.view(Float32Array, p, policy.length).set(policy);
      this.n.view(Float32Array, f, count).set(far);
      this.n.view(Float32Array, v, count).set(value);
      this.n.checked(this.m._hxgp_decode_split(this.ptr, group, start, count, p, f, v));
    } finally { this.m._free(p); this.m._free(f); this.m._free(v); }
  }
  install() {
    if (!this.ptr) throw new Error('Native batch is closed');
    // The feed can take the batch's immutable predictions directly. Expanding
    // them into a second legal list and broadcasting every Q is unnecessary.
    this.n.checked(this.m._hxgm_install_rows(this.owner.pool, this.ids, this.count, this.ptr));
    this.installed = true; this.close();
  }
  close() {
    if (this.ptr && !this.installed) this.owner.cancel();
    if (this.ptr) this.m._hxgp_free(this.ptr);
    this.ptr = 0;
    if (this.ids) this.m._free(this.ids);
    this.ids = 0; this.owner.batches.delete(this);
  }
}

/** The desktop C++ scheduler in one browser graph-owner worker. JavaScript
 * crosses the boundary per neural batch or immutable proof slice. A root comparison spends
 * `quantum` simulations on up to `samples` candidates. */
export class NativeOwner {
  constructor(graph, {capacity = 4096, quantum = 32, views = 8, depth = 8, samples = 16, work = 0, ms = 1000, seed = 1740} = {}) {
    if (!(graph instanceof GameGraph) || !graph.ptr || graph.nativeOwner) throw new Error('A free game graph is required');
    if (!work && !(ms > 0)) throw new Error('A work allowance or positive clock is required');
    this.graph = graph; this.n = graph.n; this.m = graph.m; this.batches = new Set(); this.busy = false; this.proofs = null;
    const source = this.n.alloc(4), version = new TextEncoder().encode(String(graph.model || 'web') + '\0'), name = this.n.alloc(version.length);
    try {
      this.n.view(Uint32Array, source, 1)[0] = graph.ptr; this.n.view(Uint8Array, name, version.length).set(version);
      this.pool = this.m._hxgm_new(source, 1, capacity, quantum, views, depth, BigInt(work || quantum), name, BigInt(seed), samples);
      this.n.checked(this.pool);
      if (ms && work) {
        const history = this.n.cells(graph.history);
        try { this.n.checked(this.m._hxgm_retarget(this.pool, 0, history, graph.history.length, BigInt(work), ms)); }
        finally { this.m._free(history); }
      } else if (ms) this.n.checked(this.m._hxgm_clock(this.pool, ms));
      this.ptr = this.m._hxgm_owner(this.pool, 0); this.feed = this.m._hxgm_feed(this.pool);
    } catch (error) {
      if (this.pool) this.m._hxgm_free(this.pool); this.pool = 0; throw error;
    } finally { this.m._free(source); this.m._free(name); }
    this.root = Object.assign(Object.create(NeuralSearch.prototype), {n: this.n, m: this.m, ptr: this.m._hxgo_root(this.ptr), history: graph.history, nativeOwner: this});
    graph.nativeOwner = this;
  }
  step(readyLimit = 64) {
    if (!this.ptr) throw new Error('Native owner is closed');
    this.n.checked(this.m._hxgm_ready_limit(this.pool, readyLimit));
    const progress = this.m._hxgm_step(this.pool);
    if (progress < 0) this.n.checked(0);
    return progress;
  }
  done() { return !this.ptr || Boolean(this.m._hxgm_done(this.pool)); }
  cancel() { if (this.ptr) { try { this.n.checked(this.m._hxgm_cancel(this.pool)); } finally { this.proofs?.cancelActive(); } } }
  admit() {
    if (!this.ptr) return false;
    if (this.m._hxg_exact(this.root.ptr) >= 0) this.cancel();
    const admitted = this.m._hxgm_admit(this.pool);
    if (admitted < 0) this.n.checked(0);
    if (this.m._hxg_exact(this.root.ptr) >= 0) { this.cancel(); return false; }
    return Boolean(admitted);
  }
  take(limit = 64) {
    if (!this.ptr) throw new Error('Native owner is closed');
    const info = this.n.alloc(16);
    try {
      if (!this.admit()) return null;
      this.n.checked(this.m._hxgf_layout(this.feed, limit, info));
      const count = Number(this.n.view(BigInt64Array, info, 2)[0]);
      return count ? new NativeBatch(this, count) : null;
    } finally { this.m._free(info); }
  }
  stats() {
    if (!this.ptr) throw new Error('Native owner is closed');
    const buffer = this.n.alloc(160);
    try {
      this.m._hxgo_stats(this.ptr, buffer);
      const values = Array.from(this.n.view(BigUint64Array, buffer, 20), Number);
      const names = ['ticks', 'completed', 'issued', 'cancelled', 'created', 'retired', 'candidates', 'active', 'pending', 'depth',
        'root_completed', 'deadline', 'step_ns', 'discover_ns', 'records', 'views', 'last_credits', 'root_passes', 'allocations', 'reclaimed'];
      this.m._hxgf_stats(this.feed, buffer);
      const feed = Array.from(this.n.view(BigInt64Array, buffer, 6), Number);
      return {...Object.fromEntries(names.map((name, i) => [name, values[i]])),
        ...Object.fromEntries(['neural_rows', 'joins', 'cache_hits', 'installed', 'tasks', 'subscribers'].map((name, i) => [name, feed[i]]))};
    } finally { this.m._free(buffer); }
  }
  result(choice = 'gumbel') {
    if (!this.ptr) throw new Error('Native owner is closed');
    if (choice !== 'policy' && choice !== 'gumbel') throw new Error('choice must be policy or gumbel');
    const credits = this.credits(), result = this.root.result(choice, credits), action = this.n.alloc(16);
    try {
      const found = this.m._hxgo_choice(this.ptr, action);
      if (found < 0) this.n.checked(0);
      const stats = this.stats();
      return {...result, action: choice === 'policy' ? result.action : found ? this.n.pairs(action, 1)[0] : null, completed: stats.root_completed,
        all_view_completed: stats.completed, root_credits: credits};
    } finally { this.m._free(action); }
  }
  credits() {
    const count = this.m._hxgo_root_credits(this.ptr, 0), buffer = this.n.alloc(8 * count);
    try {
      this.m._hxgo_root_credits(this.ptr, buffer);
      return Array.from(this.n.view(BigUint64Array, buffer, count), Number);
    } finally { this.m._free(buffer); }
  }
  close() {
    if (!this.ptr) return;
    if (this.busy || this.batches.size || this.proofs) throw new Error('Wait for native producers before closing their owner');
    this.cancel();
    this.n.checked(this.m._hxgf_abandon_all(this.feed));
    this.n.checked(this.m._hxgm_free(this.pool));
    this.ptr = this.pool = 0; this.root.ptr = 0; this.graph.nativeOwner = null;
    // The scheduler root owned archive focus. Reclaim it before this graph
    // advances, so permanent colour conflicts follow the played position.
    this.graph.at(this.graph.history);
  }
  /** Completes this owner's work with `network`. The tree goes on choosing leaves while a batch is evaluated, and a second
   * batch follows at once when the network takes one (`inFlight`) and FULL leaves or more wait for it. */
  async search({network, batchSize = 64, stop = () => false, onBatch = () => {}, choice = 'gumbel', proofs = null}) {
    if (this.busy || !this.ptr) throw new Error('Native owner is closed or already running');
    if (!(batchSize > 0)) throw new Error('Positive native batch size required');
    const frontier = proofs ? new NativeProofs(this, {...proofs, stop}) : null, started = performance.now();
    const flights = [];   // the batches under way, the oldest first
    this.busy = true; let batches = 0, largest = 0, networkMs = 0;
    const inference = {rows: 0, physical: 0, forwards: 0}, waiting = () => Number(this.m._hxgf_queued(this.feed));
    const choose = () => { const found = this.step(batchSize); frontier?.pump(); frontier?.check(); return found; };
    const launch = () => {
      const batch = this.take(batchSize);
      if (!batch) return;
      const flight = {batch, settled: false, whole: false, error: null};
      flights.push(flight);
      // Its rejection is kept at once, while the tree still works on the next batch. Every flight is awaited before its
      // buffers are released.
      flight.done = Promise.resolve(network.evaluateNative(batch, {stop: () => {
        if (stop()) this.cancel();
        return !this.admit();
      }})).then(whole => { flight.whole = whole !== false; }, error => { flight.error = error; }).then(() => { flight.settled = true; });
    };
    const land = async () => {
      const flight = flights[0], begin = performance.now();
      await flight.done;
      networkMs += performance.now() - begin;
      if (flight.error) throw flight.error;
      if (flight.batch.inference) for (const key of Object.keys(inference)) inference[key] += flight.batch.inference[key];
      await nextTask();
      if (stop()) this.cancel();
      // A batch that was cut short, or that a cancelled or proven view no longer waits for, is not installed.
      if (!flight.whole || !this.admit()) { this.cancel(); return false; }
      flight.batch.install(); flights.shift();
      batches++; largest = Math.max(largest, flight.batch.count);
      onBatch(this.stats());
      return true;
    };
    try {
      while (!this.done()) {
        if (stop()) { this.cancel(); break; }
        choose();
        if (this.done()) break;
        if (!flights.length) launch();
        if (!flights.length) { await nextTask(); continue; }
        while (!flights[0].settled && !this.done() && waiting() < batchSize) {
          if (stop()) { this.cancel(); break; }
          const found = choose();
          await nextTask();
          if (!found) break;
        }
        if (flights.length < (network.inFlight ?? 1) && !flights[0].settled && !this.done() && waiting() >= FULL) launch();
        if (!this.done() && !await land()) break;
      }
      await Promise.all(flights.map(flight => flight.done));
      const failed = flights.find(flight => flight.error);
      if (failed) throw failed.error;
      while (flights.length) flights.shift().batch.close();
      if (this.done()) this.n.checked(this.m._hxgf_abandon_all(this.feed));
      if (frontier) await frontier.close();
      return {...this.result(choice), scheduler: this.stats(), elapsed_ms: performance.now() - started,
        ...(frontier ? {proof_scheduler: frontier.finalStats, proof_records: frontier.records, neural_records: frontier.neuralRecords, solver_error: frontier.workerError} : {}),
        batches, largest, network_ms: networkMs, inference};
    } catch (error) {
      this.cancel(); throw error;
    } finally {
      // A callback can throw while a batch is still being evaluated from the tree's memory.
      await Promise.all(flights.map(flight => flight.done));
      try { for (const flight of flights) flight.batch.close(); } finally {
        try { if (frontier) await frontier.close(); } finally {
          this.busy = false;
          if (this.done()) this.n.checked(this.m._hxgf_abandon_all(this.feed));
        }
      }
    }
  }
}

/** Transport for the compiled proof frontier. query(worker, request) must keep
 * each worker's resident solver table and resolve only after its slice stops. */
export class NativeProofs {
  constructor(owner, {query, cancel = null, maxSlice = cancel ? 1000 : 64, workers = 1, slice = 8, table = 4, tasks = 256, stamps = false, endpoints = 8, budget = 1, stop = () => false} = {}) {
    if (!owner.pool || owner.proofs || typeof query !== 'function') throw new Error('A free native owner and proof transport are required');
    if (!Number.isInteger(endpoints) || endpoints < 0 || endpoints > 8) throw new Error('Neural frontier limit must be an integer from 0 to 8');
    if (maxSlice > 64 && typeof cancel !== 'function') throw new Error('Long solver slices require cooperative cancellation');
    this.owner = owner; this.n = owner.n; this.m = owner.m; this.query = query; this.workers = workers; this.stop = stop; this.signal = cancel;
    this.pending = new Map(); this.failure = null; this.workerError = null; this.closing = null; this.records = []; this.neuralRecords = [];
    this.ptr = this.m._hxpe_new(owner.pool, workers, workers, slice, table, tasks, Number(stamps), maxSlice);
    this.n.checked(this.ptr);
    try {
      this.n.checked(this.m._hxp_budget(this.ptr, budget));
      this.n.checked(this.m._hxp_neural(this.ptr, 0n, endpoints));
    }
    catch (error) { this.m._hxp_free(this.ptr); this.ptr = 0; throw error; }
    owner.proofs = this;
  }
  check() { if (this.failure) throw this.failure; }
  cancelActive() { for (const worker of this.pending.keys()) this.signal?.(worker); }
  offer(history, relevance = 1) {
    const cells = this.n.cells(history);
    try { this.n.checked(this.m._hxp_offer(this.ptr, 0, cells, history.length, relevance)); }
    finally { this.m._free(cells); }
  }
  complete(worker, id, found) {
    const data = found.info || Array(13).fill(0), cells = found.moves || [], text = new TextEncoder().encode((found.raw || '') + '\0');
    const info = this.n.alloc(104), moves = this.n.cells(cells), result = this.n.alloc(text.length);
    try {
      this.n.view(BigUint64Array, info, 13).set(data.map(BigInt)); this.n.view(Uint8Array, result, text.length).set(text);
      if (found.neural?.length) {
        const values = this.n.alloc(found.neural.length * 8);
        try {
          this.n.view(BigInt64Array, values, found.neural.length).set(found.neural.map(BigInt));
          this.n.checked(this.m._hxpe_neural(this.ptr, worker, id, values, found.neural.length));
        } finally { this.m._free(values); }
      }
      this.n.checked(this.m._hxpe_complete(this.ptr, worker, id, info, moves, cells.length, result, 0));
    } finally { this.m._free(info); this.m._free(moves); this.m._free(result); }
  }
  pump() {
    if (!this.ptr || this.closing) return;
    if (this.stop()) this.owner.cancel();
    const admitted = this.owner.admit();
    for (const worker of this.pending.keys()) if (this.m._hxpe_cancelled(this.ptr, worker)) this.signal?.(worker);
    if (!admitted) return;
    for (let worker = 0; worker < this.workers; worker++) {
      if (this.pending.has(worker)) continue;
      const id = this.m._hxpe_take(this.ptr, worker);
      if (id === 0xffffffffffffffffn) this.n.checked(0);
      if (!id) continue;
      const request = JSON.parse(this.m.UTF8ToString(this.m._hxpe_request(this.ptr, worker)));
      const cancelled = () => Boolean(this.closing || !this.ptr || this.m._hxpe_cancelled(this.ptr, worker));
      // Promise callbacks only deliver immutable completions. Installation and
      // renewed admission run through the single native pool between phases.
      const done = Promise.resolve().then(() => {
        if (!cancelled()) return this.query(worker, request, cancelled);
        const info = Array(13).fill(0), size = request.history.length;
        info[4] = 1; info[9] = Math.floor((size + 1) / 2) % 2; info[10] = !size || size % 2 === 0 ? 1 : 2;
        info[11] = request.attacker === 'defender' ? 1 : 0; info[12] = 1;
        return {info, moves: []};
      }).catch(error => {
        this.workerError = String(error.message || error);
        const info = Array(13).fill(0), size = request.history.length;
        info[9] = Math.floor((size + 1) / 2) % 2; info[10] = !size || size % 2 === 0 ? 1 : 2;
        info[11] = request.attacker === 'defender' ? 1 : 0; info[12] = 1;
        return {info, moves: [], raw: ''};
      }).then(found => {
        try { this.complete(worker, id, found); } catch (error) {
          this.failure ||= error;
          const info = Array(13).fill(0), size = request.history.length;
          info[9] = Math.floor((size + 1) / 2) % 2; info[10] = !size || size % 2 === 0 ? 1 : 2;
          info[11] = request.attacker === 'defender' ? 1 : 0; info[12] = 1;
          this.complete(worker, id, {info, moves: []});
        }
        this.pending.delete(worker);
        if (!this.closing && !this.failure) this.pump();
      }).catch(error => { this.failure ||= error; this.pending.delete(worker); });
      this.pending.set(worker, done);
    }
  }
  stats() {
    const out = this.n.alloc(128), times = this.n.alloc(40);
    try {
      this.m._hxp_stats(this.ptr, out, times);
      const values = Array.from(this.n.view(BigUint64Array, out, 16), Number), elapsed = Array.from(this.n.view(Float64Array, times, 5));
      this.m._hxp_neural_stats(this.ptr, out);
      const neural = Array.from(this.n.view(BigUint64Array, out, 6), Number);
      this.m._hxp_endpoint_queue_stats(this.ptr, out);
      const queue = Array.from(this.n.view(BigUint64Array, out, 9), Number);
      return {...Object.fromEntries(['ticks','submitted','started','finished','installed','cancelled','pruned','unknown','fresh_nodes','missing_fresh','queued','active','ready','tasks','facts','records'].map((name, i) => [name, values[i]])),
        neural_frontier: {...Object.fromEntries(['paths','candidates','rejected','bytes','install_ns','records'].map((name, i) => [name, neural[i]])),
          queue: Object.fromEntries(['pending','bytes','high_water','admitted','dropped','obsolete','blocked','admission_ns','oldest_age_ns'].map((name, i) => [name, queue[i]]))},
        ...Object.fromEntries(['worker_service_ms','worker_idle_ms','snapshot_ms','install_ms','owner_step_ms'].map((name, i) => [name, elapsed[i]]))};
    } finally { this.m._free(out); this.m._free(times); }
  }
  close() {
    if (!this.ptr) return this.closing || Promise.resolve();
    if (this.closing) return this.closing;
    this.m._hxp_cancel(this.ptr);
    this.cancelActive();
    this.closing = (async () => {
      await Promise.all([...this.pending.values()]);
      this.n.checked(this.m._hxp_drain(this.ptr)); this.finalStats = this.stats();
      for (let i = 0; i < this.finalStats.records; i++) this.records.push(JSON.parse(this.m.UTF8ToString(this.m._hxp_record(this.ptr, i))));
      for (let i = 0; i < this.finalStats.neural_frontier.records; i++) this.neuralRecords.push(JSON.parse(this.m.UTF8ToString(this.m._hxp_neural_record(this.ptr, i))));
      this.n.checked(this.m._hxp_free(this.ptr)); this.ptr = 0; this.owner.proofs = null;
      this.check();
    })();
    return this.closing;
  }
}

/**
 * Game graphs that follow games, one per line (a key the page changes on undo, a new or loaded game and, for a seat,
 * a seat change). `graph(line, history, options)` is the line's GameGraph moved to `history`; it is built afresh from
 * `options` (GameGraph's) when the line is new or `options` differ. The `limit` most recently used lines keep their
 * graphs.
 */
export class GameGraphs {
  constructor(native, limit = 3) {
    this.native = native;
    this.limit = limit;
    this.graphs = new Map();
  }
  graph(line, history, options) {
    const key = JSON.stringify(options);
    let kept = this.graphs.get(line);
    this.graphs.delete(line);
    if (kept && kept.key !== key) {
      kept.graph.close();
      kept = null;
    }
    kept ??= {key, graph: new GameGraph(this.native, {...options, history})};
    this.graphs.set(line, kept);
    for (const [old, {graph}] of this.graphs) {
      if (this.graphs.size <= this.limit) break;
      graph.close();
      this.graphs.delete(old);
    }
    kept.graph.at(history);
    return kept.graph;
  }
}
