/* Searches in a worker await their network through microtasks alone on WebAssembly, which would hold a cancel
 * message back until the turn ends; awaiting nextTask() between batches lets the worker read it. */

const waiting = [];
let channel;

/** Resolves after the tasks already queued (a worker's messages, timers) have run. */
export function nextTask() {
  if (globalThis.setImmediate) return new Promise(resolve => setImmediate(resolve));   // Node, which an open port keeps alive
  if (!channel) {
    channel = new MessageChannel();
    channel.port1.onmessage = () => waiting.shift()();
  }
  return new Promise(resolve => { waiting.push(resolve); channel.port2.postMessage(null); });
}
