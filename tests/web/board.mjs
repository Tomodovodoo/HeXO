// Node runner for tests/test_web_engine.py: runs the play page's lattice drawing (web/index.html) on a recording canvas and
// checks that a full redraw paints, bit for bit and in order, what a plain scan over the cells with screen() does.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import * as symmetry from '../../web/engine/symmetry.mjs';

const html = readFileSync(new URL('../../web/index.html', import.meta.url), 'utf8').replaceAll('\r\n', '\n');
const from = html.indexOf('const CORNERS='), to = html.indexOf('/* the cells within 8 of a stone');
const line = start => { const at = html.indexOf('\n' + start) + 1; assert(at, start); return html.slice(at, html.indexOf('\n', at)); };
const block = start => { const at = html.indexOf('\n' + start) + 1; assert(at, start); return html.slice(at, html.indexOf('\n}\n', at) + 2); };
assert(from > 0 && to > from);

/** A 2D context that lists each path it fills or strokes with the style it does so in. */
function recorder() {
  let path = []; const ops = [];
  return {ops, setTransform() {}, clearRect() {}, beginPath() { path = []; }, closePath() { path.push('z'); },
    moveTo(x, y) { path.push(x, y); }, lineTo(x, y) { path.push(x, y); },
    fill() { ops.push(['fill', this.fillStyle, ...path]); }, stroke() { ops.push(['stroke', this.strokeStyle, this.lineWidth, ...path]); }};
}
const page = new Function('symmetry', 'canvas', 'layer', 'lctx', `const ctx=null,SQ3=Math.sqrt(3),key=(q,r)=>q+','+r;
let cam,perspective,drawn,legalCache={id:null,set:null};${html.slice(from, to)}
${['function project(', 'function screen('].map(line).join('\n')}
${['function axial(', 'function legalSet(', 'function emptyCell(', 'function paintLayer('].map(block).join('\n')}
const CELL=()=>cam.size-1;
return{legalSet,screen,redraw(view,...args){({cam,perspective}=view);drawn={sig:null};paintLayer(...args)}}`);

let cells = 0, seed = 7; const random = () => (seed = seed * 48271 % 2147483647) / 2147483647;
for (const [w, h] of [[640, 400], [333, 517]]) for (let perspective = 0; perspective < 12; perspective++) for (const size of [8, 21.7, 64]) for (const count of [0, 1, 40]) {
  const lctx = recorder(), canvas = {clientWidth: w, clientHeight: h, width: w, height: h}, board = page(symmetry, canvas, {width: w, height: h}, lctx);
  const stones = Array.from({length: count}, (_, i) => i ? [Math.floor(random() * 40) - 20, Math.floor(random() * 40) - 20] : [0, 0]);
  const cam = {x: (random() - .5) * w * 1.5, y: (random() - .5) * h * 1.5, size}, occupied = new Map(stones.map(s => [s.join(), 0])), legal = board.legalSet(stones);
  board.redraw({cam, perspective}, w, h, 1, stones, occupied, legal, new Set());
  const expected = [], reach = Math.ceil((Math.hypot(w, h) * 1.5 + 300) / size), corner = [...Array(6).keys()].map(k => (60 * k - 30) * Math.PI / 180);
  for (let q = -reach; q <= reach; q++) for (let r = -reach; r <= reach; r++) {
    const [x, y] = board.screen(q, r), k = q + ',' + r; if (!(x > -size && x < w + size && y > -size && y < h + size) || occupied.has(k)) continue;
    const path = [...corner.flatMap(a => [x + (size - 1) * Math.cos(a), y + (size - 1) * Math.sin(a)]), 'z']; cells++;
    if (legal.has(k)) expected.push(['fill', '#14203a', ...path]);
    expected.push(['stroke', `rgba(148,163,184,${legal.has(k) ? '.13' : '.05'})`, 1, ...path]);
  }
  assert(lctx.ops.length === expected.length, `perspective ${perspective} size ${size} stones ${count}: ${lctx.ops.length} paints, not ${expected.length}`);
  for (let i = 0; i < expected.length; i++) if (lctx.ops[i].join() !== expected[i].join()) assert.deepEqual(lctx.ops[i], expected[i], `perspective ${perspective} size ${size} paint ${i}`);
}
assert(cells > 1e4); process.stdout.write('ok');
