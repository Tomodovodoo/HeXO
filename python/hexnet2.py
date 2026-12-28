"""Strip policy/value network: hexnet's pre-activation line ResNet without batch norm, on tight boards, with more heads.

What changes against hexnet.HexNet:
  * The board is the box of the stones plus TIGHT = 5 cells instead of the box of all legal cells (8). Every six-cell
    line through a stone fits in it, and it holds about 40% fewer cells. Legal cells outside share one far logit.
  * Batch norms are replaced by Affine, a batch norm frozen to given statistics, so training and inference compute the
    same function and the samples of a batch do not interact.
  * hexstrip runs trunk and gradients as fused bf16 kernels over a strip of boards of any height.
  * Four move distributions (this stone, the partner stone of the same turn, the opponent's reply, a softened copy of
    this stone), four values (the result, then temporal averages of later search values), where stones will stand
    after 6 and 20 placements, and the winning line.

`grow` widens and deepens a HexNet or HexNet2 without changing its outputs: new channels and blocks start with zero
outgoing weights. The module follows HexNet's evaluator interface (forward, set_kernels, config), so
hexnet.DenseEvaluator, ActorGraph and hexnet.load_model accept it.
"""
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

import hexstrip
from hexstrip import INPUTS, REACH, TAPS, Layout, Strip

SCHEMA = 'hexo-strip-policy-value-v1'
POLICIES = ('policy', 'partner', 'reply', 'soft')
VALUES = ('value', 'short', 'middle', 'long')
MAPS = ('own_6', 'opponent_6', 'own_20', 'opponent_20', 'own_line', 'opponent_line')
SPATIAL = POLICIES+MAPS
HALO = 8        # hexcrop's legal radius: planes hold the box of all legal cells
TIGHT = 5


@dataclass(frozen=True)
class Config:
    channels: int = 160
    blocks: int = 16
    pools: str = '2,5,8,11,14'    # blocks whose first convolution gets a bias from the pooled board
    policy_hidden: int = 64
    value_hidden: int = 256

    def __post_init__(self):
        if self.channels % 32 or not self.pooled <= set(range(self.blocks)):
            raise ValueError(f'Channels must be a multiple of 32 and pools must name blocks: {self}')

    @property
    def pooled(self):
        return {int(i) for i in self.pools.split(',') if i}

    @property
    def line_length(self):
        return 2*REACH+1


class Affine(nn.Module):
    """The scale and bias of relu(x*scale + bias) = relu((x-mean)*inverse*gain + shift): a batch norm frozen to its
    statistics `mean` and `inverse` (1/standard deviation), with the affine parameters still trained."""

    def __init__(self, channels):
        super().__init__()
        self.gain, self.shift = nn.Parameter(torch.ones(channels)), nn.Parameter(torch.zeros(channels))
        self.register_buffer('mean', torch.zeros(channels))
        self.register_buffer('inverse', torch.ones(channels))

    def forward(self):
        scale = self.gain*self.inverse
        return scale, self.shift-self.mean*scale


class Block(nn.Module):
    """hexstrip.block and its parameters."""

    def __init__(self, channels, pooled):
        super().__init__()
        c = channels
        self.norm1, self.norm2 = Affine(c), Affine(c)
        self.conv1 = nn.Parameter(torch.randn(c, len(TAPS), c)*math.sqrt(2/(len(TAPS)*c)))
        self.conv2 = nn.Parameter(torch.zeros(c, len(TAPS), c))
        self.taps = nn.Parameter(torch.zeros(c, 3, 2*REACH+1))
        self.pool = nn.Linear(2*c, c) if pooled else None
        if pooled:
            nn.init.zeros_(self.pool.weight), nn.init.zeros_(self.pool.bias)

    def parameters_in_order(self):
        pool = (self.pool.weight, self.pool.bias) if self.pool is not None else (None, None)
        return (*self.norm1(), self.conv1, self.taps, *pool, *self.norm2(), self.conv2)

    def forward(self, strip, x):
        return hexstrip.block(strip, x, *self.parameters_in_order())


class HexNet2(nn.Module):
    """heads(strip) for training, forward(planes) for evaluators."""
    future_target = 'legacy'    # hexnet.model_digest reads it

    def __init__(self, config=None, net_kernels='reference'):
        super().__init__()
        self.config = c = config or Config()
        self.stem = nn.Parameter(torch.randn(c.channels, len(TAPS), INPUTS)*math.sqrt(1/len(TAPS)))
        self.blocks = nn.ModuleList(Block(c.channels, i in c.pooled) for i in range(c.blocks))
        self.norm = Affine(c.channels)
        self.policy_hidden = nn.Linear(c.channels, c.policy_hidden)
        self.policy_context = nn.Linear(2*c.channels, c.policy_hidden, bias=False)
        self.spatial = nn.Linear(c.policy_hidden, len(SPATIAL))
        self.far = nn.Linear(2*c.channels, len(POLICIES))
        self.value_hidden = nn.Linear(2*c.channels, c.value_hidden)
        self.value = nn.Linear(c.value_hidden, len(VALUES))
        for layer in (self.policy_context, self.spatial, self.far, self.value):
            nn.init.zeros_(layer.weight)
        self.set_kernels(net_kernels)
        self._packed = self._layouts = None

    def set_kernels(self, mode):
        """'fused' runs hexstrip's CUDA kernels on CUDA; 'reference' and every other device run the PyTorch reference."""
        if mode not in ('reference', 'fused'):
            raise ValueError(f'Unknown net kernels: {mode!r}')
        self.net_kernels = mode
        return self

    def train(self, mode=True):
        self._packed = None
        return super().train(mode)

    def _apply(self, fn, recurse=True):
        self._packed = self._layouts = None
        return super()._apply(fn, recurse)

    def activation_dtype(self, strip):
        return torch.bfloat16 if self.net_kernels == 'fused' and strip.codes.is_cuda else self.stem.dtype

    def trunk(self, strip):
        """The last block's output [N, C], junk on padding cells."""
        dtype = self.activation_dtype(strip)
        x = hexstrip.features(strip, dtype)
        if dtype == torch.bfloat16 and not torch.is_grad_enabled() and not self.stem.requires_grad:
            packed = self._pack()
            x = hexstrip.conv(strip, x, packed[0], self.config.channels)
            for parameters in packed[1:]:
                x = hexstrip.frozen_block(strip, x, *parameters)
            return x
        x = hexstrip.stem(strip, x, self.stem)
        for block in self.blocks:
            x = block(strip, x)
        return x

    def _pack(self):
        """Kernel-ready weights of a frozen model (requires_grad_(False)); kept until train(), eval() or a move, so call
        eval() again after changing parameters in place."""
        if self._packed is None:
            self._packed = [hexstrip.pack(self.stem)]+[hexstrip.pack_block(*b.parameters_in_order()) for b in self.blocks]
        return self._packed

    def heads(self, strip, policy_only=False):
        """dict of fp32 outputs: spatial [N, SPATIAL] logits (junk on padding), far [samples, POLICIES] logit of all legal
        cells outside the board together, value [samples, VALUES] win logits of the side to move. policy_only computes
        the first column of spatial alone."""
        x = hexstrip.activate(strip, self.trunk(strip), *self.norm())
        pooled = hexstrip.pooled(strip, x)
        hidden = F.linear(x, self.policy_hidden.weight.to(x.dtype), self.policy_hidden.bias.to(x.dtype))
        hidden = F.relu(hidden+self.policy_context(pooled).to(x.dtype)[strip.layout.sample]).to(pooled.dtype)
        columns = slice(0, 1 if policy_only else None)
        return dict(spatial=F.linear(hidden, self.spatial.weight[columns], self.spatial.bias[columns]),
                    far=self.far(pooled), value=self.value(F.relu(self.value_hidden(pooled))))

    def forward(self, planes, mask=None, aux=False):
        """HexNet's evaluator contract for planes [B, 8, H, W] (hexcrop.PLANES): policy [B, H*W] logits, where a legal cell
        outside the tight board holds its share of the far logit, far [B] and value_logit [B]."""
        with torch.autocast(planes.device.type, enabled=False):
            b, _, h, w = planes.shape
            strip, tight, legal = self.strip(planes)
            out = self.heads(strip, policy_only=True)
            far, inner = out['far'][:, 0], (slice(None), *(slice(HALO-TIGHT, n-(HALO-TIGHT)+1) for n in (h, w)))
            outside = legal.sum((1, 2))-(legal[inner] & tight).sum((1, 2))
            policy = (far-outside.clamp_min(1).log())[:, None, None].expand(b, h, w).clone()
            policy[inner] = torch.where(tight, out['spatial'].view(tight.shape), policy[inner])
            return dict(policy=policy.flatten(1), far=far, value_logit=out['value'][:, 0])

    def strip(self, planes):
        """(Strip, tight mask [B, rows, columns], legal [B, H, W]) of evaluator planes. The tight board is the crop shrunk by
        d = HALO-TIGHT cells on every side; the strip keeps one row and column of the canvas after it as padding."""
        b, _, h, w = planes.shape
        d = HALO-TIGHT
        rows, columns = h-2*d+1, w-2*d+1
        planes = planes != 0
        crop = planes[:, 3]
        tight = crop[:, :rows, :columns] & F.pad(crop[:, 2*d:, 2*d:], (0, 1, 0, 1))
        bits = torch.tensor([1, 2, 4, 8, 0, 64, 16, 32], device=planes.device, dtype=torch.uint8)    # PLANES as code bits
        codes = (planes[:, :, d:d+rows, d:d+columns]*bits[:, None, None]).sum(1, dtype=torch.uint8)*tight
        if self._layouts is None:
            self._layouts = {}
        if (b, rows, columns) not in self._layouts:
            with torch.inference_mode(False):
                self._layouts[b, rows, columns] = layout = Layout([rows]*b, columns, planes.device)
                layout.sample    # computed now: a CUDA graph must not own it
        return Strip(self._layouts[b, rows, columns], codes.flatten(), tight.sum((1, 2)).clamp_min(1).float()), tight, planes[:, 2]


@torch.no_grad()
def convert(source):
    """The HexNet2 with the trunk, policy, far and value functions of a pre-activation HexNet. The other heads start from
    its nearest ones."""
    from hexnet import FEATURES
    c, state = source.config, {k: v.detach().cpu().float() for k, v in source.state_dict().items()}
    if c.block != 'pre' or c.line_blocks or c.line_length != 2*REACH+1:
        raise ValueError('Only pre-activation networks with a line convolution of length 11 in every block convert')
    taps = tuple(torch.tensor(TAPS).T+1)
    model = HexNet2(Config(c.channels, c.blocks, ','.join(str(i) for i in range(c.blocks) if (i+1) % c.pool_every == 0),
                           c.head_channels, c.value_hidden))

    def norm(target, prefix):
        inverse = (state[prefix+'running_var']+source.norm.eps).rsqrt()
        for a, b in ((target.gain, state[prefix+'weight']), (target.shift, state[prefix+'bias']),
                     (target.mean, state[prefix+'running_mean']), (target.inverse, inverse)):
            a.copy_(b)
    model.stem.zero_()
    model.stem[..., :FEATURES].copy_(state['stem.weight'][:, :, taps[0], taps[1]].transpose(1, 2))
    for i, block in enumerate(model.blocks):
        p = f'blocks.{i}.'
        norm(block.norm1, p+'norm1.'), norm(block.norm2, p+'norm2.')
        for name in ('conv1', 'conv2'):
            getattr(block, name).copy_(state[p+name+'.weight'][:, :, taps[0], taps[1]].transpose(1, 2))
        block.taps.copy_(state[p+'line.weight'])
        if block.pool is not None:
            block.pool.weight.copy_(state[p+'pool.weight']), block.pool.bias.copy_(state[p+'pool.bias'])
    norm(model.norm, 'norm.')
    for name in ('policy_hidden', 'value_hidden'):
        getattr(model, name).weight.copy_(state[name+'.weight'].flatten(1)), getattr(model, name).bias.copy_(state[name+'.bias'])
    rows = {k: (state[k+'.weight'].flatten(1), state[k+'.bias']) for k in ('policy', 'far', 'value') +
            (('aux_spatial', 'short_value') if c.aux_heads else ()) + (('future_masked',) if source.future_target == 'masked' else ())}

    def head(layer, names, name, key, row=0, minus=None, scale=1., offset=0.):
        if key in rows:
            weight, bias = (v[row]-(0 if minus is None else v[minus]) for v in rows[key])
            layer.weight[names.index(name)] = weight*scale
            layer.bias[names.index(name)] = bias*scale+offset
    model.spatial.bias[len(POLICIES):] = -4.
    for name, scale in (('policy', 1.), ('partner', 1.), ('reply', 1.), ('soft', .25)):
        head(model.spatial, SPATIAL, name, 'policy', scale=scale)
        head(model.far, POLICIES, name, 'far', scale=scale)
    head(model.spatial, SPATIAL, 'reply', 'aux_spatial')
    for side, row in (('own', 1), ('opponent', 2)):    # classes empty, own, opponent after 20 placements
        head(model.spatial, SPATIAL, side+'_20', 'future_masked', row, 0)
        head(model.spatial, SPATIAL, side+'_6', 'future_masked', row, 0, offset=-1.)
    for name in VALUES:
        head(model.value, VALUES, name, 'value')
    head(model.value, VALUES, 'short', 'short_value')
    return model


@torch.no_grad()
def grow(source, strip, channels, blocks, pools=(), policy_hidden=64, value_hidden=256, seed=0):
    """A larger HexNet2 with the outputs of `source`. Its blocks spread evenly among the new ones; `pools` names blocks to
    pool besides source's. New channels and blocks read random features and write nothing yet; their norms take the
    statistics of `strip`, a batch of ordinary positions."""
    old, c0, c = source.config, source.config.channels, channels
    if c < c0 or blocks < old.blocks or policy_hidden < old.policy_hidden or value_hidden < old.value_hidden:
        raise ValueError('A network can only grow')
    at = [round(i*blocks/old.blocks) for i in range(old.blocks)]
    pooled = sorted({at[i] for i in old.pooled} | set(pools))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = HexNet2(Config(c, blocks, ','.join(map(str, pooled)), policy_hidden, value_hidden))
    both = torch.cat((torch.arange(c0), torch.arange(c0)+c))    # source's channels in pooled [mean, max] vectors

    def norm(target, origin):
        for name in ('gain', 'shift', 'mean', 'inverse'):
            getattr(target, name)[:c0] = getattr(origin, name)

    def layer(target, origin, inputs=None):
        """Old outputs read old inputs only; new outputs keep their random weights."""
        n = len(origin.weight)
        target.weight[:n] = 0
        target.weight[:n, slice(origin.weight.shape[1]) if inputs is None else inputs] = origin.weight
        target.bias[:n] = origin.bias
    model.stem[:c0] = source.stem
    for i, origin in enumerate(source.blocks):
        block = model.blocks[at[i]]
        norm(block.norm1, origin.norm1), norm(block.norm2, origin.norm2)
        block.conv1[:c0] = 0
        block.conv1[:c0, :, :c0], block.conv2[:c0, :, :c0], block.taps[:c0] = origin.conv1, origin.conv2, origin.taps
        if origin.pool is not None:
            block.pool.weight[:c0, both], block.pool.bias[:c0] = origin.pool.weight, origin.pool.bias
    norm(model.norm, source.norm)
    layer(model.policy_hidden, source.policy_hidden), layer(model.value_hidden, source.value_hidden, both)
    model.policy_context.weight[:old.policy_hidden, both] = source.policy_context.weight
    model.spatial.weight[:, :old.policy_hidden], model.spatial.bias[:] = source.spatial.weight, source.spatial.bias
    model.far.weight[:, both], model.far.bias[:] = source.far.weight, source.far.bias
    model.value.weight[:, :old.value_hidden], model.value.bias[:] = source.value.weight, source.value.bias
    kept = [c0 if i in at else 0 for i in range(blocks)]
    calibrate(model.to(strip.codes.device), strip, kept, c0)
    return model


@torch.no_grad()
def calibrate(model, strip, kept, final):
    """Normalise the inputs of every activation over the boards of `strip`, except the first kept[i] channels of block i
    and the first `final` of the last one."""
    inside = strip.mask.bool()

    def measure(affine, x, first):
        variance, mean = torch.var_mean(x[inside][:, first:].float(), 0)
        affine.mean[first:], affine.inverse[first:] = mean, (variance+1e-5).rsqrt()
    x = hexstrip.conv_reference(strip, hexstrip.features_reference(strip), model.stem)
    for block, first in zip(model.blocks, kept):
        measure(block.norm1, x, first)
        measure(block.norm2, hexstrip.block_reference(strip, x, *block.parameters_in_order(), middle=True), first)
        x = hexstrip.block_reference(strip, x, *block.parameters_in_order())
    measure(model.norm, x, final)


def checkpoint(model):
    return dict(schema=SCHEMA, config=asdict(model.config), state=model.state_dict())


def save_model(path, model):
    from hexnet import save_file
    save_file(path, checkpoint(model))


def from_checkpoint(data, device='cpu', net_kernels='reference'):
    model = HexNet2(Config(**data['config']), net_kernels)
    model.load_state_dict(data['state'])
    return model.to(device)
