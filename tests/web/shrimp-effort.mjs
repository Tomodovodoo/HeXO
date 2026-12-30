// Node runner for tests/test_web_shrimp_effort.py: writes one JSON answer to stdout. The page's BrowserSession, Shrimp's
// page API and record, and the budget form and strength marker of web/index.html run as they are; the rules (every
// position unfinished) and the answer of Shrimp's worker are stubs.
import {readFileSync} from 'node:fs';
import {runInNewContext} from 'node:vm';
import {BrowserSession} from '../../web/engine/play-session.mjs';
import {PlayStorage} from '../../web/engine/storage.mjs';
import {PRESETS, ShrimpEngine, record, shrimp} from '../../web/engine/shrimp.mjs';

const ID = shrimp.entry.id, answer = {};
const playerAt = ply => ply === 0 ? 0 : ((ply - 1 >> 1) + 1) % 2;
const native = {game: history => ({winner: -1, player: playerAt(history.length), remaining: history.length % 2 ? 2 : 1})};

/** A session on `storage` with Shrimp, and the visits of each turn its worker is asked for. */
async function open(storage = new PlayStorage(null)) {
  const s = new BrowserSession(native), engine = new ShrimpEngine(), sent = [];
  engine.call = async ({history, visits}) => {
    sent.push(visits);
    const stone = (q, r) => ({action: [q, r], value: .2, visits, moves: [{cell: [q, r], visits, q: .2, share: 1}]});
    const stones = history.length ? [stone(0, history.length), stone(1, history.length)] : [stone(0, 0)];
    return {moves: stones.map(x => x.action), stones, ms: 1, batches: 1, network_ms: 1};
  };
  s.storage = storage;
  await s.restore();
  // The adapter of browser-play.mjs mountPlay, without its page and timing.
  const adapter = {turn: async (history, budget, options) => {
    const result = await engine.turn(history, budget, options), preset = options.preset === 'custom' ? 'standard' : options.preset;
    return {...record(result, history, preset, budget), ...result};
  }};
  return {s, sent, storage, register: () => s.registerEngine(shrimp.entry, adapter)};
}

async function post(s, path, body) {
  const [status, data] = await s.request(path, body, 'POST');
  if (status !== 200) throw Error(`${path}: ${data.error}`);
}

async function analyse(s, choice) {
  await post(s, '/analysis', {engine: ID, ...choice});
  await post(s, '/analyse', {ply: 0});
  for (const end = Date.now() + 20000; s.running || s.jobs.some(j => j.status === 'queued');) {
    if (Date.now() > end) throw Error('The analysis did not finish');
    await new Promise(resolve => setTimeout(resolve, 1));
  }
  const failed = s.jobs.find(j => j.status === 'failed');
  if (failed) throw Error(failed.error);
  await s.saving;
}

// A Deep analysis, then a custom one of the same position whose two numbers differ.
for (const [name, custom] of Object.entries({low: {visits: 128, simulations: 4096}, high: {visits: 4096, simulations: 128}})) {
  const {s, sent, storage, register} = await open();
  register();
  await analyse(s, {preset: 'deep'});
  await analyse(s, {preset: 'custom', custom});
  const saved = (await storage.all('evaluations')).map(r => [r.stones[0].visits, r.simulations]);
  answer[name] = {sent, saved, shown: s.lookup([]).stones[0].visits};
}

// Records as the page saved them before the fix, and one without a budget, whose effort nothing else states.
const key = (await open().then(o => { o.register(); return o.s; })).engineKey({engine: ID, checkpoint: null});
const old = (position, budget, simulations) => ({moves: [[0, 0]], value: .6, top: [], line: [], threat: [], proof: null, solved: false,
  id: `${key}|${JSON.stringify(budget)}|${position}`, position, engine: ID, engine_key: key, simulations, solver_nodes: 0,
  ...(budget ? {budget, stones: [{action: [0, 0], value: .2, visits: budget.visits, moves: []}]} : {}), saved_at: '2026-01-01T00:00:00.000Z'});
const mislabelled = old('', {visits: 128, simulations: 4096}, 4096), deep = old('', {visits: 1024, simulations: 1024}, 1024);
{
  const storage = new PlayStorage(null);
  await storage.put('evaluations', mislabelled);
  const {s, sent, register} = await open(storage);
  register();
  await analyse(s, {preset: 'custom', custom: {visits: 128, simulations: 128}});
  answer.tie = {sent, shown: s.lookup([]).budget};
}
{
  const storage = new PlayStorage(null), unknown = old('0,0', undefined, 512);
  for (const r of [mislabelled, deep, unknown]) await storage.put('evaluations', r);
  await storage.put('games', {id: 'old-game', history: [], players: [], evaluations: {0: mislabelled}, records: [mislabelled]});
  const stored = async name => JSON.stringify(await storage.all(name)), before = [await stored('evaluations'), JSON.stringify(await storage.get('games', 'old-game'))];
  const {s, register} = await open(storage);
  register();
  await post(s, '/analysis', {engine: ID, preset: 'deep'});
  answer.legacy = {shown: s.lookup([])?.budget.visits, unknown: s.lookup([[0, 0]])?.simulations};
  await s.saving;
  answer.legacy.evaluations_unchanged = await stored('evaluations') === before[0];
  answer.legacy.game_unchanged = JSON.stringify(await storage.get('games', 'old-game')) === before[1];
}

// A seat and an analysis saved with unequal numbers; a budget no spec() renewed, as a match player's after a reload.
{
  const {s, storage, register} = await open(), budget = {visits: 128, simulations: 4096};
  const choice = () => ({engine: ID, checkpoint: null, preset: 'custom', budget: {...budget}, auto: false});
  s.paused = true; s.seats = [{engine: 'human'}, choice()]; s.analysis = choice();
  register();
  answer.choices = {seat: s.seats[1].budget, analysis: s.analysis.budget};
  await s.record([], choice(), {moves: [[0, 0]], value: .5, top: [], proof: null});
  const [saved] = await storage.all('evaluations');
  answer.kept = [saved.budget.visits, saved.simulations];
  answer.invalid = [];
  for (const visits of [0, 1.5]) answer.invalid.push((await s.request('/analysis', {engine: ID, preset: 'custom', custom: {visits, simulations: 128}}, 'POST'))[0]);
  answer.presets = {};
  for (const name of Object.keys(PRESETS)) {
    const spec = s.spec({engine: ID, preset: name}), text = JSON.stringify(spec.budget);
    const found = await s.record([[0, 0]], spec, {moves: [[0, 1], [0, 2]], value: .5, top: [], proof: null});
    answer.presets[name] = [text, found.id === `${key}|${text}|0,0`, found.simulations];
  }
}

// Other engines: Strix's simulations are its search, and a budget naming neither amount keeps the engine's count.
const strix = {id: 'strix', name: 'Strix', kind: 'strix', presets: {standard: {simulations: 800}}};
{
  const {s} = await open(), turn = async () => ({moves: [[0, 0]], value: .5});
  s.registerEngine(strix, {turn}); s.registerEngine({id: 'timed', name: 'Timed', kind: 'seal', presets: {standard: {ms: 100}}}, {turn});
  const custom = s.spec({engine: 'strix', preset: 'custom', custom: {simulations: 300}}), result = {moves: [[0, 0]], value: .5, top: [], proof: null};
  const saved = [];
  for (const spec of [custom, s.spec({engine: 'strix', preset: 'standard'})]) saved.push((await s.record([], spec, result)).simulations);
  answer.strix = {budget: custom.budget, saved, shown: s.lookup([], custom).simulations};
  answer.reported = (await s.record([], s.spec({engine: 'timed', preset: 'standard'}), {...result, simulations: 77})).simulations;
}

// The page's own budget form and strength marker.
const source = readFileSync(new URL('../../web/index.html', import.meta.url), 'utf8');
const line = start => source.slice(source.indexOf(start)).split(/\r?\n/, 1)[0], between = (a, b) => source.slice(source.indexOf(a), source.indexOf(b));
const el = (tag, attrs, ...children) => ({tag, attrs, children});
const bubble = {id: 'bubble', kind: 'bubble', presets: {standard: {simulations: 256, solver_nodes: 4096}}};
{
  const code = `${line('const FIELDS=')}\n${line('const EXCLUSIVE=')}\n${between('function budgetFields(', 'function seatControls(')}`;
  const form = (entry, seat) => {
    const page = {el, entry, seat, changes: []};
    runInNewContext(`${code}\nfields = budgetFields(entry, seat, change => changes.push(change));`, page);
    return {labels: [...page.fields].map(f => f.children[0].children[0]), inputs: [...page.fields].map(f => f.children[1]), changes: page.changes};
  };
  const shown = form(shrimp.entry, {budget: PRESETS.standard}), {s, register} = await open();
  shown.inputs[0].value = '700'; shown.inputs[0].onchange();
  register();
  await post(s, '/analysis', {engine: ID, preset: 'custom', custom: {...shown.changes[0]}});
  answer.form = {shrimp: shown.labels, edited: s.analysis.budget, strix: form(strix, {budget: strix.presets.standard}).labels,
    bubble: form(bubble, {budget: bubble.presets.standard, custom: {simulations: 256, ms: 1000, active: 'simulations'}}).labels};
}
{
  const code = between('function renderEngineHead(', 'function selectedTurn('), STOPS = Object.keys(PRESETS);
  const marker = (entry, ev) => {
    let landed;
    runInNewContext(`${code}\nrenderEngineHead();`, {el, STOPS, view: 0, COLORS: ['', ''], playerAt, entryOf: () => entry, badge: () => [], shown: () => [],
      pickItems: () => [], setIcon() {}, configButton() {}, sendAnalysis() {}, seatControls: (...args) => { landed = args[4]; return []; },
      $: () => ({replaceChildren() {}, style: {setProperty() {}}}), S: {analysis: {engine: entry.id, preset: 'standard', auto: false}, jobs: [], evaluations: ev ? {0: ev} : {}}});
    return landed;
  };
  answer.marker = {mislabelled: marker(shrimp.entry, mislabelled), deep: marker(shrimp.entry, deep), none: marker(shrimp.entry, null),
    bubble: marker(bubble, {simulations: 256, budget: {simulations: 256, solver_nodes: 4096}}), budgetless: marker(shrimp.entry, {simulations: 512})};
}
process.stdout.write(JSON.stringify(answer));
