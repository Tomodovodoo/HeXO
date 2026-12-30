"""Both ONNX exporters' parity checks reject nonfinite values: Bubble's python/export_web.py and Shrimp's
tools/shrimp_web/export.py. Synthetic arrays stand in for the networks, the encoders and ONNX Runtime."""
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
NAN, INF = float('nan'), float('inf')
# Each batch has two rows of three cells. The last cell is illegal for Bubble and padding for Shrimp: not compared.
COMPARED = ((1, 1, 1), (1, 1, 0))


def load(name, path, **stubs):
    """The exporter at `path` as a private module, importing `stubs` in place of the modules they name."""
    spec = importlib.util.spec_from_file_location(name, ROOT/path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


# hexcrop loads the native library, which these checks do not need.
BUBBLE = load('bubble_parity_export', 'python/export_web.py', hexcrop=ModuleType('hexcrop'), hexnet=ModuleType('hexnet'))
SHRIMP = load('shrimp_parity_export', 'tools/shrimp_web/export.py')


def finite():
    """One batch's outputs: policy [2, 3] and two outputs [2]."""
    return [np.array([[1, -2, .5], [.25, 3, 0]], np.float32), np.array([.5, -.25], np.float32),
            np.array([2, -1.5], np.float32)]


def runtime(batches):
    """An onnxruntime whose session answers `batches` in order."""
    session = Mock()
    session.run.side_effect = batches
    return patch.dict(sys.modules, onnxruntime=SimpleNamespace(InferenceSession=lambda path, providers: session))


def bubble_parity(got, want):
    """Bubble's `parity` of the ONNX batches `got` against the PyTorch batches `want`, one crop shape per batch."""
    shapes, samples, replies = ((1, 3), (3, 1)), [], iter(want)
    for shape in shapes:
        for row in COMPARED:
            planes = np.zeros((8, *shape), np.uint8)
            planes[2] = np.reshape(row, shape)
            samples.append(SimpleNamespace(planes=planes))
    hexcrop = SimpleNamespace(encode=lambda sample, rectangular: sample,
                              group_by_shape=lambda samples: {shapes[0]: [0, 1], shapes[1]: [2, 3]})

    def model(planes, mask, aux):
        return dict(zip(('policy', 'far', 'value_logit'), map(torch.from_numpy, next(replies))))

    with patch.multiple(BUBBLE, hexcrop=hexcrop, inputs=lambda model, planes: planes), runtime(got):
        return BUBBLE.parity(model, 'graph.onnx', samples)


def shrimp_parity(got, want):
    """Shrimp's `parity` of the ONNX batches `got` against the evaluator's batches `want`."""
    rows = [(np.zeros((sum(row), 15), np.float32),) for _ in want for row in COMPARED]
    with patch.multiple(SHRIMP, pack=lambda rows: {}, reference=Mock(side_effect=want)), runtime(got):
        return SHRIMP.parity(None, 'graph.onnx', rows, batch=len(COMPARED))


CHECKS = dict(bubble=(bubble_parity, ('policy', 'far', 'value')),
              shrimp=(shrimp_parity, ('policy', 'value', 'moves_left')))
# label: (ONNX value, PyTorch value, the side the error names); None leaves the finite value.
BAD = {
    'NaN output': (NAN, None, 'ONNX'),
    'NaN reference': (None, NAN, 'PyTorch'),
    'infinite output': (INF, None, 'ONNX'),
    'negative infinite output': (-INF, None, 'ONNX'),
    'infinite reference': (None, INF, 'PyTorch'),
    'both infinite': (INF, INF, 'ONNX'),
}


def bad_cases():
    """(label, check, got, want, side, output name) for each bad value in each output of each batch."""
    for check, (run, names) in CHECKS.items():
        for i, name in enumerate(names):
            for batch in (0, 1):
                for label, (output, reference, side) in BAD.items():
                    got, want = [finite(), finite()], [finite(), finite()]
                    if output is not None:
                        got[batch][i].flat[1] = output
                    if reference is not None:
                        want[batch][i].flat[1] = reference
                    yield f'{check} {name} batch {batch}: {label}', run, got, want, side, name


class NonfiniteParity(unittest.TestCase):
    def test_nonfinite_output_or_reference_is_rejected(self):
        for label, run, got, want, side, name in bad_cases():
            with self.subTest(label), self.assertRaisesRegex(ValueError, f'{side} {name} '):
                run(got, want)

    def test_finite_differences_are_returned_whatever_their_size(self):
        for check, (run, names) in CHECKS.items():
            for i, name in enumerate(names):
                for offset in (0., .5, 1000.):
                    with self.subTest(check=check, name=name, offset=offset):
                        got = [finite(), finite()]
                        got[0][i].flat[1] += offset
                        got[1][i].flat[1] += offset/2
                        worst = run(got, [finite(), finite()])
                        self.assertEqual(worst, {n: offset if n == name else 0. for n in names})

    def test_cells_outside_the_comparison_stay_ignored(self):
        for check, (run, names) in CHECKS.items():
            for sides in ((0,), (1,), (0, 1)):
                with self.subTest(check=check, sides=sides):
                    batches = [finite(), finite()], [finite(), finite()]
                    for side in sides:
                        batches[side][0][0][1, 2] = NAN
                    self.assertEqual(run(*batches), dict.fromkeys(names, 0.))


if __name__ == '__main__':
    unittest.main()
