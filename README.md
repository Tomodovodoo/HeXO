# Bubble · HeXO

Connect six on an infinite hex board against Bubble, a self-play engine trained on one RTX 3070 Ti.

**[Play live in your browser (WebGPU)](https://tomodovodoo.github.io/HeXO/)** · [Bubble 663000 release](https://github.com/Tomodovodoo/HeXO/releases/tag/bubble-663000)

[![Bubble with its Elo curve, which passes Six 1.3.3 in December 2026, over an analysed HeXO game](web/banner.png)](https://tomodovodoo.github.io/HeXO/)

## Highlights

| Engine | Result |
| --- | --- |
| [Bubble 663000](docs/strip-networks.md#the-last-network) | **+45 Elo** (+23 to +68, 400 opening pairs) over 628000 at equal simulations, which had **+50 Elo** (+17 to +84, 200 pairs) over 600000. 600000 scored **+145 Elo** (264 vs. 64 simulations per stone) and **+69 Elo** (1,220 vs. 256) at equal GPU time against 565000 with its October 2026 search. |
| [Against Six 1.3.3](docs/strip-networks.md#after-a-night-of-self-play) | **33-15** for step 616000 and **23-8** for 600000, with 1,000 ms a turn on the same GPU. |
| [Elo history](docs/elo-history.md) | From **13-77** against Six 1.3.3 at equal time in October 2026 to **56-23** in December. The banner draws 26 networks of the run on that scale. |
| [Flat CUDA engine](docs/gpu-kernels.md#flat-engine) | Packs boards of different sizes into one batch without padding. |
| [C++ threat solver](docs/threat-solver.md#strength) | Proves forced wins during search. **+115 ± 28 Elo** at equal time across 276 opening pairs. At equal simulations, giving the defender all answers at once gained **+41 ± 17 Elo** more, and learning which attack to try next **+33 ± 26**. |
| [Browser GPU](docs/web-engine.md#webgpu-play-on-2026-12-30) | **≈6× faster** in Chrome with our own WebGPU shaders, and four times the simulations in that time (median Standard turn, 3,546 → 623 ms). At Quick this search gains **+219 Elo** (+157 to +298, 60 opening pairs). |
| [Browser CPU](docs/web-engine.md#cpu-play-on-2026-12-29) | **≈10× faster** in Chromium with the new model and WASM SIMD (median Standard turn, 1,295 → 128 ms). |
| [Native engine](docs/native-engine.md) | Drip searches complete two-stone turns in C++ without a neural network. |

## Play locally

Use Python 3.10+, CMake 3.20+ and a C++20 compiler. Run from the repository root. The build uses AVX2 when the processor has it, so build on the machine that will play.

```sh
python -m pip install -e ".[learning]"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --config Release
python python/bubble.py play
```

Open [localhost:8765](http://127.0.0.1:8765) after the weights download. For CPU play, append `--device cpu` to the last command.

[Play guide](docs/play.md) · [Search](docs/neural-search.md) · [Training](docs/dense-training.md) · [Evaluation](docs/dense-evaluation.md) · [Bot API](docs/notation-api.md) · [All docs](docs/) · [MIT](LICENSE)
