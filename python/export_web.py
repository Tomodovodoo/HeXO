"""Export a HexNet or HexNet2 checkpoint for the browser engine (web/engine).

The graph input is `features` [B, 20, S, S] (S any hexcrop bucket): the 8 hexcrop planes, HexNet's 10 line
features and 2 zero channels, all multiplied by the crop mask (plane 3); web/engine/encode.mjs builds it in the
browser, `inputs` here. The zero channels keep the stem's input a multiple of four channels, since ONNX Runtime
Web's WebGPU convolution miscomputes others. WebNet then computes HexNet's reference inference path with
exportable operators: LineConv's three line convolutions become one depthwise 11x11 convolution whose kernel
holds the taps on the three axes, and act(y, ceiling) becomes relu(y)*mask. StripWebNet does the same for HexNet2 on
its smaller boards, whose input features it computes itself. Outputs: policy [B, S*S], far [B] and value [B] (the side
to move's win logit), float32. The fp16 graph keeps pooling sums in float32.

`python python/export_web.py CHECKPOINT OUT` writes OUT/bubble-fp32.onnx, OUT/bubble-fp16.onnx and
OUT/manifest.json, which records the source digest and the parity of both graphs against PyTorch.
Compatible networks also get OUT/bubble-simd.bin for CPU inference in gumbel.wasm.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import hexcrop
import hexnet
import hexnet2
import hexstrip
from hexstrip import AXES, TAPS

OPSET = 17
CHANNELS = 20
SIMD_FILE = 'bubble-simd.bin'
EXPORT_VERSION = 3
ROOT = Path(__file__).resolve().parents[1]


def inputs(model, planes):
    """The graph input for float planes [B, 8, S, S], with HexNet's line features."""
    mask = planes[:, 3:4]
    lines = getattr(model, 'lines', None) or hexnet.LineFeatures()
    features = torch.cat((planes, lines(planes[:, :1], planes[:, 1:2], mask)), 1)*mask
    return F.pad(features, (0, 0, 0, 0, 0, CHANNELS-features.shape[1]))


def _line_kernel(weight):
    """[C, 3, L] LineConv taps -> [C, 1, K, K] depthwise kernel with the same cross-correlation, K = 2*(L//2)+1.
    The kernel is HexNet's own response to a centred impulse, flipped, so it follows LineConv's tap layout for
    every length (an even L sets its diagonal taps one cell off the horizontal and vertical ones)."""
    c, _, length = weight.shape
    half = length//2
    line = hexnet.LineConv(c, length)
    impulse = torch.zeros(1, c, 2*half+1, 2*half+1)
    impulse[0, :, half, half] = 1
    with torch.no_grad():
        line.weight.copy_(weight)
        response = line(impulse)[0]
    return response.flip(-2, -1)[:, None].contiguous()


class WebNet(nn.Module):
    """HexNet inference (aux heads off) over `inputs`, in exportable operators; see the module docstring."""

    def __init__(self, model):
        super().__init__()
        model = model.cpu().float().eval()
        tensors = dict(stem=F.pad(model.stem.weight*model.stem.hex, (0, 0, 0, 0, 0, CHANNELS-hexnet.FEATURES)))
        norms = [(f'b{i}_{n}', getattr(block, n)) for i, block in enumerate(model.blocks) for n in ('norm1', 'norm2')]
        for name, norm in norms+[('norm', model.norm)]:
            tensors.update({f'{name}_mean': norm.running_mean, f'{name}_var': norm.running_var,
                            f'{name}_weight': norm.weight, f'{name}_bias': norm.bias})
        self.eps = model.norm.eps
        self.post = model.config.block == 'post'
        self.blocks = []
        for i, block in enumerate(model.blocks):
            tensors.update({f'b{i}_conv1': block.conv1.weight*block.conv1.hex, f'b{i}_conv2': block.conv2.weight*block.conv2.hex})
            if block.line is not None:
                tensors[f'b{i}_line'] = _line_kernel(block.line.weight)
            if block.pool is not None:
                tensors.update({f'b{i}_pool_w': block.pool.weight, f'b{i}_pool_b': block.pool.bias})
            self.blocks.append((i, block.line is not None, block.pool is not None))
        for name in ('policy_hidden', 'policy', 'far', 'value_hidden', 'value'):
            layer = getattr(model, name)
            tensors.update({f'{name}_w': layer.weight, f'{name}_b': layer.bias})
        for name, tensor in tensors.items():
            self.register_buffer(name, tensor.detach().clone())

    def t(self, name):
        return getattr(self, name)

    def norm(self, x, norm):
        t = self.t
        return F.batch_norm(x, t(f'{norm}_mean'), t(f'{norm}_var'), t(f'{norm}_weight'), t(f'{norm}_bias'), False, 0., self.eps)

    def act(self, x, norm, mask):
        """relu(batch norm `norm`(x)) on the crop, 0 on padding."""
        return F.relu(self.norm(x, norm))*mask

    @staticmethod
    def pool(x, scale):
        """[B, 2C] masked mean (scale = 1/crop cells, float32 [B, 1, 1, 1]) and max of non-negative, masked x."""
        return torch.cat(((x.float()*scale).sum((2, 3)).to(x.dtype), x.amax((2, 3))), 1)

    def forward(self, features):
        t, mask = self.t, features[:, 3:4]
        scale = 1/mask.float().sum((2, 3), keepdim=True)
        x = F.conv2d(features, self.stem, padding=1)
        if self.post:  # PostBlock trunk (hexnet): conv-norm-act blocks after a normed stem
            x = self.act(x, 'norm', mask)
            for i, line, pooled in self.blocks:
                y = self.act(F.conv2d(x, t(f'b{i}_conv1'), padding=1), f'b{i}_norm1', mask)
                if pooled:
                    y = F.relu(y+F.linear(self.pool(y, scale), t(f'b{i}_pool_w'), t(f'b{i}_pool_b'))[:, :, None, None])*mask
                if line:
                    kernel = t(f'b{i}_line')
                    y = (y+F.conv2d(y, kernel, padding=kernel.shape[-1]//2, groups=kernel.shape[0]))*mask
                x = F.relu(x+self.norm(F.conv2d(y, t(f'b{i}_conv2'), padding=1), f'b{i}_norm2'))*mask
            return self.heads(x, scale)
        for i, line, pooled in self.blocks:
            x = x+self.block(x, i, pooled, mask, scale, line)
        return self.heads(self.act(x, 'norm', mask), scale)

    def block(self, x, i, pooled, mask, scale, line=True):
        """What a pre-activation block adds to x."""
        t = self.t
        y = F.conv2d(self.act(x, f'b{i}_norm1', mask), t(f'b{i}_conv1'), padding=1)
        if pooled:
            y = y+F.linear(self.pool(F.relu(y)*mask, scale), t(f'b{i}_pool_w'), t(f'b{i}_pool_b'))[:, :, None, None]
        if line:
            y = y*mask
            kernel = t(f'b{i}_line')
            y = y+F.conv2d(y, kernel, padding=kernel.shape[-1]//2, groups=kernel.shape[0])
        return F.conv2d(self.act(y, f'b{i}_norm2', mask), t(f'b{i}_conv2'), padding=1)

    def heads(self, x, scale):
        pooled = self.pool(x, scale)
        hidden = F.relu(F.conv2d(x, self.policy_hidden_w, self.policy_hidden_b))
        value = F.relu(F.linear(pooled, self.value_hidden_w, self.value_hidden_b))
        policy = F.conv2d(hidden, self.policy_w, self.policy_b).flatten(1)
        far = F.linear(pooled, self.far_w, self.far_b)[:, 0]
        value = F.linear(value, self.value_w, self.value_b)[:, 0]
        return policy.float(), far.float(), value.float()


class StripWebNet(WebNet):
    """HexNet2 inference over the same graph input. Its boards are the crops without `inset` cells on every side, or only
    their cells near stones; a legal cell outside them holds its share of the far logit, as in HexNet2.forward."""

    def __init__(self, model):
        nn.Module.__init__(self)
        c, model = model.config, model.cpu().float().eval()
        self.inset, self.eps, self.inputs = hexnet2.HALO-c.margin, 1e-5, 28    # 26 features and two zero channels
        self.near = c.margin if c.near else 0
        hexagon = lambda weight: _hexagon(weight.detach())
        tensors = dict(stem=hexagon(model.stem[..., :self.inputs]), context=model.policy_context.weight,
                       windows=_windows(range(6)).repeat(4, 1, 1, 1), covers=_windows(range(-5, 1)).repeat(12, 1, 1, 1))
        norms = [(f'b{i}_{n}', getattr(block, n)) for i, block in enumerate(model.blocks) for n in ('norm1', 'norm2')]
        for name, norm in norms+[('norm', model.norm)]:    # as batch norms of unit statistics
            weight, bias = norm()
            tensors.update({f'{name}_mean': torch.zeros_like(bias), f'{name}_var': torch.full_like(bias, 1-self.eps),
                            f'{name}_weight': weight, f'{name}_bias': bias})
        if self.near:
            centre = torch.zeros(1, 2*self.near+1, 2*self.near+1)
            centre[0, self.near, self.near] = 1
            tensors['ball'] = hexstrip.near(centre, self.near)[:, None].float()
        self.blocks = []
        for i, block in enumerate(model.blocks):
            tensors.update({f'b{i}_conv1': hexagon(block.conv1), f'b{i}_conv2': hexagon(block.conv2), f'b{i}_line': _line_kernel(block.taps)})
            if block.pool is not None:
                tensors.update({f'b{i}_pool_w': block.pool.weight, f'b{i}_pool_b': block.pool.bias})
            self.blocks.append((i, True, block.pool is not None))
        for name, layer, rows in (('policy_hidden', model.policy_hidden, None), ('policy', model.spatial, 1), ('far', model.far, 1),
                                  ('value_hidden', model.value_hidden, None), ('value', model.value, 1)):
            weight = layer.weight[:rows]
            tensors.update({f'{name}_w': weight[:, :, None, None] if name.startswith('policy') else weight, f'{name}_b': layer.bias[:rows]})
        for name, tensor in tensors.items():
            self.register_buffer(name, tensor.detach().clone())

    def features(self, planes, board):
        """hexstrip.features as [B, 28, H, W] from the eight planes on the boards, by the six-cell windows along each axis: a
        window is open to a side when it lies on the board without a stone of the other side."""
        counts = F.conv2d(torch.cat((planes[:, :2], board, 0*board), 1), self.windows, padding=5, groups=4)
        own, theirs, inside = counts[:, :3], counts[:, 3:6], F.relu(counts[:, 6:9]-5)
        at_least = lambda n, k: (n-k+1).clamp(0, 1)    # of whole numbers
        most = torch.cat((own, theirs), 1)
        most = most*torch.cat((inside*F.relu(1-theirs), inside*F.relu(1-own)), 1)    # stones of the open windows
        # How many open windows with at least k = 1..6 stones cover a cell, by k, side and axis.
        cover = F.conv2d(torch.cat([at_least(most, k) for k in range(1, 7)], 1), self.covers, padding=5, groups=36)
        cover = [cover[:, 6*k:6*k+6] for k in range(6)]
        best = sum(c.clamp(max=1) for c in cover)
        mine, other = best[:, :3].amax(1, keepdim=True), best[:, 3:].amax(1, keepdim=True)
        empty = 1-planes[:, :1]-planes[:, 1:2]
        threats = torch.cat([at_least(n, k)*empty for k in (4, 5) for n in (mine, other)], 1)
        windows = [cover[k][:, side:side+3].sum(1, keepdim=True)/18 for side in (0, 3) for k in range(1, 5)]
        return torch.cat((planes, best/6, threats, *windows, 0*board, 0*board), 1)*board

    def forward(self, features):
        d, t = self.inset, self.t
        crop, legal = features[:, 3:4], features[:, 2:3]
        inner = (lambda x: x[:, :, d:-d, d:-d]) if d else (lambda x: x)
        board = crop[:, :, :-2*d, :-2*d]*crop[:, :, 2*d:, 2*d:] if d else crop
        if self.near:
            stones = inner(features[:, :1]+features[:, 1:2])
            board = board*F.conv2d(stones, t('ball'), padding=self.near).clamp(max=1)
        scale = 1/board.float().sum((2, 3), keepdim=True).clamp(min=1)
        x = F.conv2d(self.features(inner(features[:, :8])*board, board), self.stem, padding=1)
        for i, _, pooled in self.blocks:
            x = x+self.block(x, i, pooled, board, scale)
        x = self.act(x, 'norm', board)
        pooled = self.pool(x, scale)
        hidden = F.relu(F.conv2d(x, t('policy_hidden_w'), t('policy_hidden_b'))+F.linear(pooled, t('context'))[:, :, None, None])
        policy = F.conv2d(hidden, t('policy_w'), t('policy_b')).float()
        value = F.linear(F.relu(F.linear(pooled, t('value_hidden_w'), t('value_hidden_b'))), t('value_w'), t('value_b'))[:, 0]
        far = F.linear(pooled, t('far_w'), t('far_b'))[:, 0].float()
        outside = legal.float().sum((1, 2, 3))-(inner(legal)*board).float().sum((1, 2, 3))
        share, board = (far-outside.clamp(min=1).log())[:, None, None, None], board.float()
        policy = F.pad(policy*board, (d, d, d, d))+(1-F.pad(board, (d, d, d, d)))*share
        return policy.flatten(1), far, value.float()


def _hexagon(weight):
    """A [O, 7, I] weight of hexstrip as the weight [O, I, 3, 3] of a convolution."""
    out = torch.zeros(weight.shape[0], weight.shape[2], 3, 3)
    for t, (dy, dx) in enumerate(TAPS):
        out[:, :, dy+1, dx+1] = weight[:, t]
    return out


def _windows(steps):
    """[3, 1, 11, 11]: ones at these steps from the centre along each axis."""
    out = torch.zeros(len(AXES), 1, 11, 11)
    for a, (dx, dy) in enumerate(AXES):
        for i in steps:
            out[a, 0, 5+i*dy, 5+i*dx] = 1
    return out


def histories(path=ROOT/'tests'/'fixtures'/'actor_selfplay.npz', every=7):
    """Positions from the recorded games of `path` (every `every`th ply) plus a far-mode chain of stones."""
    data = np.load(path)
    found, start = [], 0
    for length in data['lengths']:
        game = data['moves'][start:start+length].tolist()
        start += length
        found += [game[:n] for n in range(1, len(game), every)]
    return found+[[[7*i, 0] for i in range(36)]]


def load(path):
    return hexnet.load_model(path, 'cpu', future_target='legacy').float().eval()


@torch.no_grad()
def export_simd(model, path):
    """Write the browser's packed 96-channel inference weights (src/gumbel_simd.cpp).

    Other widths, post-activation blocks and nonstandard line convolutions keep
    the ONNX path. An ordinary pre-activation HexNet uses exactly the same trunk
    at its original margin of eight.
    """
    c = model.config
    if c.channels != 96 or not 1 <= c.blocks <= 32:
        return False
    if not isinstance(model, hexnet2.HexNet2):
        if c.block != 'pre' or c.line_blocks or c.line_length != 11:
            return False
        model = hexnet2.convert(model)
        c = model.config
    if not (0 < c.policy_hidden <= 256 and 0 < c.value_hidden <= 512) or c.policy_hidden % 4 or c.value_hidden % 4:
        return False
    header = [0x31535848, hexnet2.HALO-c.margin, c.blocks, sum(1 << i for i in c.pooled), c.policy_hidden, c.value_hidden]
    if c.near:    # another format, with one field more
        header = [0x32535848, *header[1:], c.margin]
    parts = [np.asarray(header, dtype='<u4').tobytes()]

    def floats(*tensors):
        for tensor in tensors:
            parts.append(tensor.cpu().numpy().astype('<f4', copy=False).tobytes())

    def conv(weight):
        w = weight.cpu().numpy().astype(np.float64).reshape(96, -1)
        # A filter sees at most 672 inputs in [0,4095]. Reserve half a unit
        # of rounding per coefficient so even the absolute sum fits int32.
        step = np.maximum(np.abs(w).max(1)/32767, np.abs(w).sum(1)/520000).clip(min=1e-20)
        q = np.rint(w/step[:, None]).astype('<i2')
        # Twelve output channels per tile, interleaved pairs for i32x4.dot_i16x8.
        parts.append(q.reshape(8, 12, -1, 2).transpose(0, 2, 1, 3).tobytes())
        parts.append(step.astype('<f4').tobytes())

    conv(model.stem)
    for block in model.blocks:
        floats(*block.norm1())
        conv(block.conv1)
        floats(block.taps.permute(1, 2, 0))
        if block.pool is not None:
            floats(block.pool.weight, block.pool.bias)
        floats(*block.norm2())
        conv(block.conv2)
    floats(*model.norm(), model.policy_context.weight, torch.zeros(c.policy_hidden),
           model.policy_hidden.weight, model.policy_hidden.bias, model.spatial.weight[0], model.spatial.bias[0],
           model.far.weight[0], model.far.bias[0], model.value_hidden.weight, model.value_hidden.bias,
           model.value.weight[0], model.value.bias[0])
    Path(path).write_bytes(b''.join(parts))
    return True


def export_onnx(model, path, half):
    net = (StripWebNet if isinstance(model, hexnet2.HexNet2) else WebNet)(model)
    with torch.inference_mode():
        example = inputs(model, torch.from_numpy(hexcrop.encode([[0, 0], [1, 0], [0, 1]]).planes[None]).float())
    if half:
        net, example = net.half(), example.half()
    torch.onnx.export(net, (example,), str(path), input_names=['features'], output_names=['policy', 'far', 'value'],
                      dynamic_axes=dict(features={0: 'batch', 2: 'height', 3: 'width'}, policy={0: 'batch', 1: 'cells'},
                                        far={0: 'batch'}, value={0: 'batch'}),
                      opset_version=OPSET, dynamo=False, do_constant_folding=True)


def difference(name, got, want):
    """Max abs difference of two arrays. A nonfinite value on either side raises ValueError: its difference can be
    NaN, which `max(worst, nan)` drops."""
    for side, values in (('ONNX', got), ('PyTorch', want)):
        if not np.isfinite(values).all():
            raise ValueError(f'{side} {name} output is not finite')
    return float(np.abs(got-want).max())


def parity(model, path, positions, half=False, rectangular=False):
    """Max abs differences {policy, far, value} of the ONNX graph at `path` under ONNX Runtime's CPU provider
    against PyTorch's reference path over `positions`; policy over in-crop legal cells. A nonfinite compared value
    on either side raises ValueError."""
    import onnxruntime
    session = onnxruntime.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    samples = [hexcrop.encode(h, rectangular=rectangular) for h in positions]
    worst = dict(policy=0., far=0., value=0.)
    for shape, indices in hexcrop.group_by_shape(samples).items():
        with torch.inference_mode():
            planes = torch.from_numpy(np.stack([samples[i].planes for i in indices])).float()
            out = model(planes, planes[:, 3:4], aux=False)
            features = inputs(model, planes).numpy()
        policy, far, value = session.run(None, dict(features=features.astype(np.float16 if half else np.float32)))
        legal = np.stack([samples[i].planes[2].reshape(-1) > 0 for i in indices])
        worst['policy'] = max(worst['policy'], difference('policy', policy[legal], out['policy'].numpy()[legal]))
        worst['far'] = max(worst['far'], difference('far', far, out['far'].numpy()))
        worst['value'] = max(worst['value'], difference('value', value, out['value_logit'].numpy()))
    return worst


def export(checkpoint, out):
    """Write both graphs, compatible SIMD weights and the manifest for `checkpoint` into `out`."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model = load(checkpoint)
    files = {}
    for name, half in (('bubble-fp32.onnx', False), ('bubble-fp16.onnx', True)):
        export_onnx(model, out/name, half)
        files[name] = dict(sha256=hashlib.sha256((out/name).read_bytes()).hexdigest(), bytes=(out/name).stat().st_size)
    if export_simd(model, out/SIMD_FILE):
        files[SIMD_FILE] = dict(sha256=hashlib.sha256((out/SIMD_FILE).read_bytes()).hexdigest(), bytes=(out/SIMD_FILE).stat().st_size)
    positions = histories()
    manifest = dict(schema='bubble-web-v1', export_version=EXPORT_VERSION, source_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
                    model_version=hexnet.model_digest(model), opset=OPSET, channels=CHANNELS, spatial_axes=['height', 'width'], files=files,
                    parity=dict(positions=len(positions), fp32=parity(model, out/'bubble-fp32.onnx', positions),
                                fp16=parity(model, out/'bubble-fp16.onnx', positions, half=True)))
    if isinstance(model, hexnet2.HexNet2) and SIMD_FILE in files:
        c = model.config
        manifest['strip'] = dict(blocks=c.blocks, channels=c.channels, margin=c.margin, near=c.near)
    (out/'manifest.json').write_text(json.dumps(manifest, indent=1)+'\n', encoding='utf-8')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.checkpoint, args.out), indent=1))


if __name__ == '__main__':
    main()
