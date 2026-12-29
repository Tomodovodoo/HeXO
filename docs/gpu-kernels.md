# GPU kernels

`--net-kernels fused` replaces the parts of HexNet around the hex convolutions with Triton kernels: the fixed line features, masked normalisation with its activation and backward pass, and the line convolution. The hex convolutions stay on cuDNN; they are the largest cost, but the avoidable work was around them (index transfers that synchronised the stream, layout copies, normalisation intermediates and the matrices the inference line convolution built). Actors and the learner run channels-last in this mode, so cuDNN reads every convolution's operands in place instead of converting them to NHWC and back. The training kernels (masked normalisation, the line convolution's backward pass, masked pooling) take channels-last tensors; the line convolution runs the same direct kernel forward as inference and the transposed taps backward, with the tap gradients reduced in fp32. The two three-channel output heads stay NCHW, where cuDNN's weight gradient for them is several times faster. Checkpoints do not record the mode and load either way. `reference` is the default and needs no Triton.

`--cuda-graphs` on the actors additionally captures the champion's forward passes for batches of 8, 16 and 32 rows per crop size and replays them. Historical opponents and uncaptured shapes use eager inference; captures stop at a 384 MiB reservation budget.

Kernel dimensions are runtime arguments, so an actor compiles four kernels once and reuses them from `~/.triton/cache` (or `TRITON_CACHE_DIR`) for every batch and crop size.

## Flat engine

The flat engine evaluates a frozen model's packed search batches on CUDA kernels written for the whole network, without PyTorch in the loop. `--flat-engine` turns it on for the actors and for the evaluator's `loop`, `match` and `calibrate`. The play page uses it by itself where it runs (`hexnet_flat.available`). A batch is one dense run of the crop cells of its positions: crops of any size share it, and no cell is padding. It takes networks of 96 channels with pre-activation blocks and a line convolution in every block (`hexnet_flat.supports`). The model an actor trains must be one; opponents and rated checkpoints that are not run on the network's modules.

- `python/hexnet_flat.cu` holds the kernels and their data layout. Hex convolutions run on tensor cores with binary16 operands and accumulators. Each block loads the stretch of cells its outputs can see into shared memory once and gathers every tap from there. The line convolution, pooling and both heads are plain binary16 and binary32 code.
- `python/hexnet_flat.py` packs the weights into the kernels' layout and compiles the source with the NVRTC library PyTorch ships, once per GPU architecture, into the Triton cache folder.
- `src/hexnet_cuda.cpp` copies a batch into pinned memory, launches it through the CUDA driver on a stream of its own and decodes the results into the search's batch. It holds no Python lock, so the search threads keep working during a pass. A pass takes up to 65,536 cells; larger batches run as several.

A batch with a crop too wide for the kernels' shared memory runs on the modules too. Each loaded model's pass buffers take 43 MB of GPU memory next to its weights.

Over 5,564 recorded self-play roots, its values differ from the single-precision network's by at most 0.032 on the scale from -1 to 1, and the divergence between searched policy and prior by at most 0.043 nats.

## Measured on the RTX 3070 Ti

Paired reference/fused/fused/reference windows on frozen real inputs, with the training run sharing the card.

| Work | Reference | Fused | Gain |
|---|---:|---:|---:|
| Actor placements/s (search, encoding, transfers, 128 games) | 26.3 | 72.5 | 2.76x |
| Actor evaluated positions/s | 473 | 1428 | 3.02x |
| Evaluator placements/s (64 games, 2048-node solver budgets) | 34.8 | 60.3 | 1.73x |
| Learner samples/s (batch 256, full training step) | 442.6 | 652.7 | 1.47x |
| Actor positions/s, fused with CUDA graphs, batch 128 | 671 | 1051 | 1.57x |

Self-play with 256-simulation full searches, 96 games and the 10-block, 96-channel network, before and after `--flat-engine` with the card to itself:

| Work | Fused with CUDA graphs | Flat engine | Gain |
|---|---:|---:|---:|
| Actor placements/s | 28.7 | 129 | 4.5x |
| Actor evaluated positions/s | 4,131 | 18,031 | 4.4x |

The search code changed between these two runs as well (shared moves and evaluations, legal moves from bit rows); the kernels need it to be fed.

Fused outputs match the reference within two bf16 epsilons on every check, including a real 256-row training step's gradients, model and EMA tensors.

## Enable

```sh
python -m pip install triton-windows==3.6.0.post26
python python/bubble.py train --run runs/bubble --net-kernels fused
```

On Linux install `triton` instead. The [Windows wheel](https://github.com/triton-lang/triton-windows) bundles its compiler; no CUDA toolkit or MSVC is needed. Started by hand, the learner, actors and evaluator each take `--net-kernels fused`, the actors `--cuda-graphs`, and the actors and the evaluator `--flat-engine`.

## Reproduce

`tools/profile_hexnet.py`, `tools/profile_actor.py`, `tools/profile_evaluator.py` and `tools/profile_learner.py` prepare frozen inputs from a run and time each mode in child processes that run at BelowNormal priority with a memory fraction of 12%, a 55-second deadline and a 60-second idle gap, so they can run beside a live training run:

```sh
python tools/profile_hexnet.py prepare --run runs/bubble --checkpoint runs/bubble/checkpoints/main/085000/ema.pt
python tools/profile_hexnet.py eval --kernels fused graphs --batch 256 --repeats 2 --profile
python tools/profile_actor.py prepare --run runs/bubble
python tools/profile_actor.py actor --kernels fused --windows 10
python tools/profile_learner.py prepare --run runs/bubble --checkpoint runs/bubble/checkpoints/main/085000 --batches artifacts/learner-profile/batches
python tools/profile_learner.py live --run runs/bubble --checkpoint runs/bubble/checkpoints/main/085000 --batches artifacts/learner-profile/batches --modes fused --memory-mib 3328 --warmup-steps 10
```

Reports, traces and input hashes go under `artifacts/gpu-kernels`.
