import createModule from './gumbel.mjs';
import {Native} from './search.mjs';
import {Kernel} from './simd.mjs';

let kernel;
onmessage = async ({data}) => {
  try {
    if (data.compiled) {
      kernel = new Kernel(await Native.load(createModule, data.compiled), data.bytes);
      postMessage({ready: true});
    } else {
      const result = kernel.output(data, kernel.forward(data)).slice();
      postMessage(result, [result.buffer]);
    }
  } catch (error) { postMessage({error: error.message}); }
};
