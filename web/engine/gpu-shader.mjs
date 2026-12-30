/* The shaders of gpu.mjs, a module so that a page never mixes them with another version of their caller. A strip is the N
 * drawn cells of up to 64 boards of any shape, one after the other. The layers read and write 96 channels a cell as 24
 * vectors: the residual stays in `residual`, and the streams Y and Z swap their roles after each write. */
export default /* wgsl */`struct Layer {
  readY: u32,
  matrixBase: u32,  // offsets in vectors of four
  affineBase: u32,
  kind: u32,        // hexConv: stem / first / second, lineAct: has board bias
  contextBase: u32,
  hiddenBase: u32,
  policyBase: u32,
  farBase: u32,
  valueHiddenBase: u32,
  valueBase: u32,
}

@group(0) @binding(0) var<uniform> p: Layer;
@group(0) @binding(1) var<storage, read> weights: array<vec4<f32>>;
// [first, count, gridBase, width, height, remaining] per board, then
// [board, localFlat, nativeBits] per drawn cell, then per-board inner
// grids. gridBase is absolute. Grid zero means padding, otherwise id+1.
struct Strip {
  boards: u32,
  cells: u32,
  data: array<u32>,
}
@group(0) @binding(2) var<storage, read> geometry: Strip;
@group(0) @binding(3) var<storage, read_write> residual: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> streamY: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> streamZ: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> boardBias: array<f32>;  // [B,96]
@group(0) @binding(7) var<storage, read_write> logits: array<f32>;     // [B,2] far/value, then [N]
@group(0) @binding(8) var<storage, read_write> routes: array<u32>;     // [N,7+33], id+1 or zero

fn read4(i: u32) -> vec4<f32> {
  if (p.readY != 0u) { return streamY[i]; }
  return streamZ[i];
}

fn write4(i: u32, v: vec4<f32>) {
  if (p.readY != 0u) { streamZ[i] = v; } else { streamY[i] = v; }
}

fn cellInfo(cell: u32) -> u32 {
  return 6u * geometry.boards + 3u * cell;
}

fn gridCell(base: u32, w: u32, h: u32, x: i32, y: i32) -> u32 {
  if (u32(x) >= w || u32(y) >= h) { return 0u; }
  return geometry.data[base + u32(y) * w + u32(x)];
}

// Each 11-bit axis mask contains all six windows through the centre.
// A hole in the near mask invalidates a window even inside its bounding box.
@compute @workgroup_size(64)
fn prepare(@builtin(global_invocation_id) gid: vec3<u32>) {
  let cell = gid.x;
  if (cell >= geometry.cells) { return; }
  let info = cellInfo(cell);
  let board = geometry.data[info] * 6u;
  let pos = geometry.data[info + 1u];
  let code = geometry.data[info + 2u];
  let base = geometry.data[board + 2u];
  let w = geometry.data[board + 3u];
  let h = geometry.data[board + 4u];
  let remaining = geometry.data[board + 5u];
  let x = i32(pos % w);
  let y = i32(pos / w);
  let edge = cell * 40u;
  routes[edge + 3u] = cell + 1u;
  var ownBest = vec3<u32>(0u);
  var otherBest = vec3<u32>(0u);
  var ownCover = vec4<u32>(0u);
  var otherCover = vec4<u32>(0u);
  let thresholds = vec4<u32>(2u, 3u, 4u, 5u);
  for (var axis = 0u; axis < 3u; axis++) {
    // Axial directions (1,0), (0,1), (1,-1). The 7-tap order is
    // (-1,0),(-1,1),(0,-1),(0,0),(0,1),(1,-1),(1,0) in (dy,dx).
    let dx = select(1i, 0i, axis == 1u);
    let dy = select(0i, select(1i, -1i, axis == 2u), axis != 0u);
    let neg = select(2u, select(0u, 5u, axis == 2u), axis != 0u);
    var drawn = 0u;
    var own = 0u;
    var other = 0u;
    for (var t = 0u; t < 11u; t++) {
      let d = i32(t) - 5;
      let id = gridCell(base, w, h, x + d * dx, y + d * dy);
      routes[edge + 7u + 11u * axis + t] = id;
      if (t == 4u) { routes[edge + neg] = id; }
      if (t == 6u) { routes[edge + 6u - neg] = id; }
      if (id != 0u) {
        let bits = geometry.data[cellInfo(id - 1u) + 2u];
        drawn |= 1u << t;
        own |= (bits & 1u) << t;
        other |= ((bits >> 1u) & 1u) << t;
      }
    }
    for (var s = 0u; s < 6u; s++) {
      let mask = 63u << s;
      if ((drawn & mask) != mask) { continue; }
      let a = countOneBits(own & mask);
      let b = countOneBits(other & mask);
      if (b == 0u) {
        ownBest[axis] = max(ownBest[axis], a);
        ownCover += select(vec4<u32>(0u), vec4<u32>(1u), vec4<u32>(a) >= thresholds);
      }
      if (a == 0u) {
        otherBest[axis] = max(otherBest[axis], b);
        otherCover += select(vec4<u32>(0u), vec4<u32>(1u), vec4<u32>(b) >= thresholds);
      }
    }
  }
  let empty = (code & 3u) == 0u;
  let a = max(ownBest.x, max(ownBest.y, ownBest.z));
  let b = max(otherBest.x, max(otherBest.y, otherBest.z));
  let feature = cell * 24u;
  let mine = vec3<f32>(ownBest) * (1.0 / 6.0);
  let theirs = vec3<f32>(otherBest) * (1.0 / 6.0);
  let mineCounts = vec4<f32>(ownCover) * (1.0 / 18.0);
  let theirCounts = vec4<f32>(otherCover) * (1.0 / 18.0);
  streamZ[feature] = vec4<f32>(f32(code & 1u), f32((code >> 1u) & 1u), f32((code >> 2u) & 1u), 1.0);
  streamZ[feature + 1u] = vec4<f32>(select(0.0, 1.0, remaining == 1u), select(0.0, 1.0, remaining == 2u),
                                          f32((code >> 3u) & 1u), f32((code >> 4u) & 1u));
  streamZ[feature + 2u] = vec4<f32>(mine, theirs.x);
  streamZ[feature + 3u] = vec4<f32>(theirs.yz, select(0.0, 1.0, empty && a >= 4u),
                                            select(0.0, 1.0, empty && b >= 4u));
  streamZ[feature + 4u] = vec4<f32>(select(0.0, 1.0, empty && a >= 5u),
                                            select(0.0, 1.0, empty && b >= 5u), mineCounts.xy);
  streamZ[feature + 5u] = vec4<f32>(mineCounts.zw, theirCounts.xy);
  streamZ[feature + 6u] = vec4<f32>(theirCounts.zw, 0.0, 0.0);
  streamZ[feature + 7u] = vec4<f32>(0.0);
}

fn activate(v: vec4<f32>, c: u32) -> vec4<f32> {
  let i = p.affineBase + c;
  return max(fma(v, weights[i], weights[i + 24u]), vec4<f32>(0.0));
}

// One workgroup computes 32 cells x 32 outputs. Each input and weight
// vector is loaded once per K=32 slab, then shared by eight invocations.
// Pad activation rows by one vector to avoid a 128-byte bank stride.
var<workgroup> tileA: array<vec4<f32>, 288>;
var<workgroup> tileW: array<vec4<f32>, 256>;

fn route(cell: u32, tap: u32) -> u32 {
  if (cell >= geometry.cells) { return 0u; }
  return routes[40u * cell + tap];
}

fn gather4(id: u32, c: u32) -> vec4<f32> {
  if (id == 0u) { return vec4<f32>(0.0); }
  return read4((id - 1u) * 24u + c);
}

fn addFour(total: vec4<f32>, a: vec4<f32>, w0: vec4<f32>, w1: vec4<f32>,
           w2: vec4<f32>, w3: vec4<f32>) -> vec4<f32> {
  let t = fma(w1, vec4<f32>(a.y), fma(w0, vec4<f32>(a.x), total));
  return fma(w3, vec4<f32>(a.w), fma(w2, vec4<f32>(a.z), t));
}

fn finishConv(cell: u32, c: u32, v: vec4<f32>) {
  if (cell >= geometry.cells) { return; }
  let dest = 24u * cell + c;
  if (p.kind == 1u) {
    // The line layer needs signed values and the pool takes relu of them.
    write4(dest, v);
  } else {
    var raw = v;
    if (p.kind == 2u) { raw += residual[dest]; }
    residual[dest] = raw;
    write4(dest, activate(raw, c));
  }
}

@compute @workgroup_size(8, 8)
fn hexConv(@builtin(local_invocation_id) tid: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>) {
  let cell = wg.x * 32u + tid.y;
  let col = wg.y * 8u + tid.x;
  let slabs = select(3u, 1u, p.kind == 0u);
  var acc0 = vec4<f32>(0.0);
  var acc1 = vec4<f32>(0.0);
  var acc2 = vec4<f32>(0.0);
  var acc3 = vec4<f32>(0.0);
  for (var tap = 0u; tap < 7u; tap++) {
    let r0 = route(cell, tap);
    let r1 = route(cell + 8u, tap);
    let r2 = route(cell + 16u, tap);
    let r3 = route(cell + 24u, tap);
    for (var k = 0u; k < slabs; k++) {
      let c = k * 8u + tid.x;
      let ai = tid.y * 9u + tid.x;
      tileA[ai] = gather4(r0, c);
      tileA[ai + 72u] = gather4(r1, c);
      tileA[ai + 144u] = gather4(r2, c);
      tileA[ai + 216u] = gather4(r3, c);
      // Weights are [tap, input, output], coalesced along output.
      let wi = p.matrixBase + ((tap * slabs + k) * 32u + tid.y) * 24u + col;
      let t = tid.y * 8u + tid.x;
      tileW[t] = weights[wi];
      tileW[t + 64u] = weights[wi + 192u];
      tileW[t + 128u] = weights[wi + 384u];
      tileW[t + 192u] = weights[wi + 576u];
      // No lane, including the tail of a partial strip, skips a barrier.
      workgroupBarrier();
      for (var j = 0u; j < 8u; j++) {
        let a = tid.y * 9u + j;
        let b = j * 32u + tid.x;
        let w0 = tileW[b];
        let w1 = tileW[b + 8u];
        let w2 = tileW[b + 16u];
        let w3 = tileW[b + 24u];
        acc0 = addFour(acc0, tileA[a], w0, w1, w2, w3);
        acc1 = addFour(acc1, tileA[a + 72u], w0, w1, w2, w3);
        acc2 = addFour(acc2, tileA[a + 144u], w0, w1, w2, w3);
        acc3 = addFour(acc3, tileA[a + 216u], w0, w1, w2, w3);
      }
      workgroupBarrier();
    }
  }
  finishConv(cell, col, acc0);
  finishConv(cell + 8u, col, acc1);
  finishConv(cell + 16u, col, acc2);
  finishConv(cell + 24u, col, acc3);
}

// One workgroup per board. Eight lanes split each four-channel reduction.
// The [mean, max] vector feeds the linear layers directly in shared memory.
var<workgroup> totals: array<vec4<f32>, 192>;
var<workgroup> peaks: array<vec4<f32>, 192>;

fn poolBoard(board: u32, lane: u32) {
  let first = geometry.data[board * 6u];
  let count = geometry.data[board * 6u + 1u];
  let c = lane % 24u;
  var sum = vec4<f32>(0.0);
  var peak = vec4<f32>(0.0);
  for (var i = lane / 24u; i < count; i += 8u) {
    let v = max(read4((first + i) * 24u + c), vec4<f32>(0.0));
    sum += v;
    peak = max(peak, v);
  }
  totals[lane] = sum;
  peaks[lane] = peak;
  workgroupBarrier();
  for (var span = 96u; span >= 24u; span /= 2u) {
    if (lane < span) {
      totals[lane] += totals[lane + span];
      peaks[lane] = max(peaks[lane], peaks[lane + span]);
    }
    workgroupBarrier();
  }
  if (lane < 24u) { totals[lane] *= 1.0 / f32(max(count, 1u)); }
  workgroupBarrier();
}

// Non-convolution linear layers are row-major [out, in], then biases.
fn pooledLinear(base: u32, rows: u32, row: u32) -> f32 {
  let start = base + row * 48u;
  var v = vec4<f32>(0.0);
  for (var c = 0u; c < 24u; c++) {
    v = fma(totals[c], weights[start + c], v);
    v = fma(peaks[c], weights[start + 24u + c], v);
  }
  return dot(v, vec4<f32>(1.0)) + weights[base + rows * 48u + row / 4u][row % 4u];
}

@compute @workgroup_size(192)
fn boardPool(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) wg: vec3<u32>) {
  poolBoard(wg.x, lane);
  if (lane < 96u) { boardBias[wg.x * 96u + lane] = pooledLinear(p.matrixBase, 96u, lane); }
}

// Each in-board sample gets the same pooled bias *before* line filtering.
// Missing samples are zero even when the bias is nonzero.
@compute @workgroup_size(24, 4)
fn lineAct(@builtin(local_invocation_id) tid: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>) {
  let cell = wg.x * 4u + tid.y;
  if (cell >= geometry.cells) { return; }
  let c = tid.x;
  let dest = cell * 24u + c;
  var bias = vec4<f32>(0.0);
  if (p.kind != 0u) {
    let i = geometry.data[cellInfo(cell)] * 96u + c * 4u;
    bias = vec4<f32>(boardBias[i], boardBias[i + 1u], boardBias[i + 2u], boardBias[i + 3u]);
  }
  var v = read4(dest) + bias;
  for (var t = 0u; t < 33u; t++) {
    let id = routes[cell * 40u + 7u + t];
    if (id != 0u) {
      let y = read4((id - 1u) * 24u + c) + bias;
      v = fma(y, weights[p.matrixBase + 24u * t + c], v);
    }
  }
  write4(dest, activate(v, c));
}

var<workgroup> valueParts: array<f32, 128>;

@compute @workgroup_size(192)
fn headPool(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) wg: vec3<u32>) {
  poolBoard(wg.x, lane);
  if (lane < 128u) {
    let hidden = max(0.0, pooledLinear(p.valueHiddenBase, 128u, lane));
    valueParts[lane] = hidden * weights[p.valueBase + lane / 4u][lane % 4u];
  } else if (lane < 160u) {
    let i = lane - 128u;
    boardBias[wg.x * 96u + i] = pooledLinear(p.contextBase, 32u, i);
  } else if (lane == 160u) {
    logits[2u * wg.x] = pooledLinear(p.farBase, 1u, 0u);
  }
  workgroupBarrier();
  if (lane < 16u) {
    var v = valueParts[lane];
    for (var j = 16u; j < 128u; j += 16u) { v += valueParts[lane + j]; }
    valueParts[lane] = v;
  }
  workgroupBarrier();
  if (lane == 0u) {
    var v = weights[p.valueBase + 32u].x;
    for (var j = 0u; j < 16u; j++) { v += valueParts[j]; }
    logits[2u * wg.x + 1u] = v;
  }
}

var<workgroup> policyParts: array<f32, 128>;

// 32 hidden units per cell. No hidden tensor leaves the workgroup.
@compute @workgroup_size(32, 4)
fn policyHead(@builtin(local_invocation_id) tid: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>) {
  let cell = wg.x * 4u + tid.y;
  let lane = tid.x;
  let part = tid.y * 32u + lane;
  var contribution = 0.0;
  if (cell < geometry.cells) {
    var v = vec4<f32>(0.0);
    for (var c = 0u; c < 24u; c++) {
      v = fma(read4(cell * 24u + c), weights[p.hiddenBase + lane * 24u + c], v);
    }
    let bias = weights[p.hiddenBase + 768u + lane / 4u][lane % 4u];
    let context = boardBias[geometry.data[cellInfo(cell)] * 96u + lane];
    let hidden = max(0.0, dot(v, vec4<f32>(1.0)) + bias + context);
    contribution = hidden * weights[p.policyBase + lane / 4u][lane % 4u];
  }
  policyParts[part] = contribution;
  workgroupBarrier();
  if (lane < 4u) {
    var v = policyParts[part];
    for (var j = 4u; j < 32u; j += 4u) { v += policyParts[part + j]; }
    policyParts[part] = v;
  }
  workgroupBarrier();
  if (lane == 0u && cell < geometry.cells) {
    let v = policyParts[part] + policyParts[part + 1u] + policyParts[part + 2u] + policyParts[part + 3u];
    logits[2u * geometry.boards + cell] = v + weights[p.policyBase + 8u].x;
  }
}
`;
