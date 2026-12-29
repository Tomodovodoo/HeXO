"""Strip policy/value network: hexnet's pre-activation line ResNet without batch norm, on tight boards, with more heads.

What changes against hexnet.HexNet:
  * The board is the box of the stones plus `margin` cells. With 5, every six-cell line through a stone fits in it, with 4
    every one through two; they hold 36% and 46% fewer cells than hexnet's box of all legal cells (8), and search policies
    have 0.1% and 0.4% of their mass farther out. Legal cells outside share one far logit.
  * Batch norms are replaced by Affine, a batch norm frozen to given statistics, so training and inference compute the
    same function and the samples of a batch do not interact.
  * hexstrip runs trunk and gradients as fused bf16 kernels over a strip of boards of any height.
  * Five move distributions (this stone, the partner stone of the same turn, the opponent's reply, a softened copy of
    this stone, this stone where the next turns went better than expected), the result, three temporal averages of later
    search values, the squared error to expect of the shortest, where stones will stand after 6 and 20 placements, and
    the winning line.

`convert` turns a HexNet into the HexNet2 with margin 8 that computes the same function, `revert` turns one trained as
`plain` back, `keep` takes blocks away, and `grow` widens and deepens a HexNet2 without changing its outputs: new channels
and blocks start with zero outgoing weights. The module follows HexNet's evaluator interface (forward, set_kernels, config), so hexnet.DenseEvaluator, ActorGraph and hexnet.load_model
accept it.
"""
from dataclasses import asdict, dataclass, replace
import math

import torch
from torch import nn
from torch.nn import functional as F

import hexstrip
from hexstrip import INPUTS, REACH, TAPS, Layout, Strip

SCHEMA = 'hexo-strip-policy-value-v1'
POLICIES = ('policy', 'partner', 'reply', 'soft', 'optimistic')
VALUES = ('value', 'short', 'middle', 'long', 'doubt')    # win logits, but softplus(doubt) is the squared error of `short`
MAPS = ('own_6', 'opponent_6', 'own_20', 'opponent_20', 'own_line', 'opponent_line')
SPATIAL = POLICIES+MAPS
HALO = 8        # hexcrop's legal radius: planes hold the box of all legal cells


@dataclass(frozen=True)
class Config:
    channels: int = 96
    blocks: int = 6
    pools: str = '2,5'            # blocks whose first convolution gets a bias from the pooled board
    attention: str = ''           # blocks followed by a layer in which every cell attends to the stones
    policy_hidden: int = 32
    value_hidden: int = 128
    margin: int = 4               # cells drawn around the stones; hexnet's boards have 8

    def __post_init__(self):
        if self.channels % 32 or not self.pooled | self.attended <= set(range(self.blocks)):
            raise ValueError(f'Channels must be a multiple of 32, pools and attention must name blocks: {self}')
        if not 2 <= self.margin <= HALO:
            raise ValueError(f'The margin must lie between 2 and {HALO}: {self}')

    @property
    def pooled(self):
        return {int(i) for i in self.pools.split(',') if i}

    @property
    def attended(self):
        return {int(i) for i in self.attention.split(',') if i}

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


class Attention(nn.Module):
    """hexstrip.attention and its parameters; the identity until it is trained."""

    def __init__(self, channels):
        super().__init__()
        self.norm = Affine(channels)
        self.query, self.key, self.value = (nn.Parameter(torch.randn(channels, channels)/math.sqrt(channels)) for _ in range(3))
        self.out = nn.Parameter(torch.zeros(channels, channels))

    def parameters_in_order(self):
        return (*self.norm(), self.query, self.key, self.value, self.out)

    def forward(self, strip, x):
        return hexstrip.attention(strip, x, *self.parameters_in_order())


class HexNet2(nn.Module):
    """heads(strip) for training, forward(planes) for evaluators."""
    future_target = 'legacy'    # hexnet.model_digest reads it

    def __init__(self, config=None, net_kernels='reference'):
        super().__init__()
        self.config = c = config or Config()
        self.stem = nn.Parameter(torch.randn(c.channels, len(TAPS), INPUTS)*math.sqrt(1/len(TAPS)))
        self.blocks = nn.ModuleList(Block(c.channels, i in c.pooled) for i in range(c.blocks))
        self.attention = nn.ModuleDict({str(i): Attention(c.channels) for i in sorted(c.attended)})
        self.norm = Affine(c.channels)
        self.policy_hidden = nn.Linear(c.channels, c.policy_hidden)
        self.policy_context = nn.Linear(2*c.channels, c.policy_hidden, bias=False)
        self.spatial = nn.Linear(c.policy_hidden, len(SPATIAL))
        self.far = nn.Linear(2*c.channels, len(POLICIES))
        self.value_hidden = nn.Linear(2*c.channels, c.value_hidden)
        self.value = nn.Linear(c.value_hidden, len(VALUES))
        for layer in (self.policy_context, self.spatial, self.far, self.value):
            nn.init.zeros_(layer.weight)
        self.register_buffer('bits', torch.tensor([1, 2, 4, 8, 0, 64, 16, 32], dtype=torch.uint8), persistent=False)    # of a code, by plane
        self._forget()
        self.set_kernels(net_kernels)

    def set_kernels(self, mode):
        """'fused' runs hexstrip's CUDA kernels on CUDA; 'reference' and every other device run the PyTorch reference."""
        if mode not in ('reference', 'fused'):
            raise ValueError(f'Unknown net kernels: {mode!r}')
        self.net_kernels, self._engine = mode, None
        return self

    def _forget(self):
        """Drop everything derived from the parameters or tied to their device."""
        self._packed, self._engine, self._layouts, self._captured = None, None, {}, set()

    def train(self, mode=True):
        self._packed = self._engine = None
        return super().train(mode)

    def _apply(self, fn, recurse=True):
        self._forget()
        return super()._apply(fn, recurse)

    @property
    def engine(self):
        """The strip_engine.StripEngine of a frozen model. As with _pack, call eval() after changing parameters in place."""
        if self._engine is None:
            from strip_engine import StripEngine
            self._engine = StripEngine(self)
        return self._engine

    def launch(self, rows, staging):
        return self.engine.launch(self, rows, staging)

    def trunk(self, strip):
        """The last block's output [N, C], junk on padding cells: fp16 from the kernels of a frozen model, bf16 from those of
        a trained one."""
        kernels = self.net_kernels == 'fused' and strip.codes.is_cuda and strip.layout.band > 0
        frozen = kernels and not torch.is_grad_enabled() and not self.stem.requires_grad
        x = hexstrip.features(strip, torch.float16 if frozen else torch.bfloat16 if kernels else self.stem.dtype)
        if frozen:
            packed = self._pack()
            x = hexstrip.conv(strip, x, packed[0], self.config.channels)
            for i, parameters in enumerate(packed[1:]):
                x = hexstrip.frozen_block(strip, x, *parameters)
                if str(i) in self.attention:
                    x = hexstrip.frozen_attention(strip, x, *self.attention[str(i)].parameters_in_order())
            return x
        x = hexstrip.stem(strip, x, self.stem)
        for i, block in enumerate(self.blocks):
            x = block(strip, x)
            if str(i) in self.attention:
                x = self.attention[str(i)](strip, x)
        return x

    def _pack(self):
        """Kernel-ready weights of a frozen model (requires_grad_(False)); kept until train(), eval() or a move, so call
        eval() again after changing parameters in place."""
        if self._packed is None:
            self._packed = [hexstrip.pack(self.stem)]+[hexstrip.pack_block(*b.parameters_in_order()) for b in self.blocks]
        return self._packed

    def heads(self, strip, policy_only=False):
        """dict of fp32 outputs: spatial [N, SPATIAL] logits (junk on padding), far [samples, POLICIES] logit of all legal
        cells outside the board together, value [samples, VALUES] of the side to move. policy_only computes the first
        column of spatial alone."""
        x = hexstrip.activate(strip, self.trunk(strip), *self.norm())
        pooled = hexstrip.pooled(strip, x)
        hidden = F.linear(x, self.policy_hidden.weight.to(x.dtype), self.policy_hidden.bias.to(x.dtype))
        hidden = F.relu(hidden+hexstrip.spread(strip, self.policy_context(pooled), x)).to(pooled.dtype)
        columns = slice(0, 1 if policy_only else None)
        return dict(spatial=F.linear(hidden, self.spatial.weight[columns], self.spatial.bias[columns]),
                    far=self.far(pooled), value=self.value(F.relu(self.value_hidden(pooled))))

    def forward(self, planes, mask=None, aux=False):
        """HexNet's evaluator contract for planes [B, 8, H, W] (hexcrop.PLANES): policy [B, H*W] logits, where a legal cell
        outside the margin holds its share of the far logit, far [B] and value_logit [B]."""
        with torch.autocast(planes.device.type, enabled=False):
            b, _, h, w = planes.shape
            strip, board, legal = self.strip(planes)
            out = self.heads(strip, policy_only=True)
            d, far = HALO-self.config.margin, out['far'][:, 0]
            board, spatial = board[:, :-1, :-1], out['spatial'].view(board.shape)[:, :-1, :-1]    # without the padding
            inner = slice(None), slice(d, h-d), slice(d, w-d)
            outside = legal.sum((1, 2))-(legal[inner] & board).sum((1, 2))
            policy = (far-outside.clamp_min(1).log())[:, None, None].expand(b, h, w).clone()
            policy[inner] = torch.where(board, spatial, policy[inner])
            return dict(policy=policy.flatten(1), far=far, value_logit=out['value'][:, 0])

    def strip(self, planes):
        """(Strip, its board mask [B, rows, columns], legal [B, H, W]) of evaluator planes. The board is the crop shrunk by
        d = HALO-margin cells on every side, with one row and column after it as padding."""
        b, _, h, w = planes.shape
        d = HALO-self.config.margin
        rows, columns = h-2*d+1, w-2*d+1
        legal = planes[:, 2] != 0
        planes = F.pad(planes != 0, (0, 1, 0, 1))
        crop = planes[:, 3]
        board = crop[:, :rows, :columns] & F.pad(crop[:, 2*d:h, 2*d:w], (0, 1, 0, 1))
        codes = (planes[:, :, d:d+rows, d:d+columns]*self.bits[:, None, None]).sum(1, dtype=torch.uint8)*board
        layout = self._layout(b, rows, columns, planes.device)
        return Strip(layout, codes.flatten(), board.sum((1, 2)).clamp_min(1).float()), board, legal

    def _layout(self, *shape):
        """The Layout of b boards of rows x columns, cached: the last 64, and for good those a CUDA graph recorded, which
        reads them at their addresses. The caller runs a shape once before it captures it, so that nothing is made then."""
        b, rows, columns, device = shape
        layout = self._layouts.pop(shape, None)
        if layout is None:
            with torch.inference_mode(False):
                layout = Layout([rows]*b, columns, device)
                layout.sample, layout.squares    # cached properties
        self._layouts[shape] = layout
        if device.type == 'cuda' and torch.cuda.is_current_stream_capturing():
            self._captured.add(shape)
        spare = [k for k in self._layouts if k not in self._captured]
        if len(spare) > 64:
            del self._layouts[spare[0]]
        return layout


def convertible(model):
    """Whether `convert` takes a model: a pre-activation HexNet with a line convolution of length 11 in every block."""
    c = model.config
    return not isinstance(model, HexNet2) and c.block == 'pre' and not c.line_blocks and c.line_length == 2*REACH+1


@torch.no_grad()
def convert(source):
    """The HexNet2 with margin 8 that computes the policy, far and value logits of a HexNet. The other heads start from its
    nearest ones."""
    from hexnet import FEATURES
    if not convertible(source):
        raise ValueError(f'No conversion for {source.config}')
    c, state = source.config, {k: v.detach().cpu().float() for k, v in source.state_dict().items()}
    taps = tuple(torch.tensor(TAPS).T+1)
    model = HexNet2(Config(c.channels, c.blocks, ','.join(str(i) for i in range(c.blocks) if (i+1) % c.pool_every == 0),
                           policy_hidden=c.head_channels, value_hidden=c.value_hidden, margin=HALO))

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
    for name, scale in (('policy', 1.), ('partner', 1.), ('reply', 1.), ('soft', .25), ('optimistic', 1.)):
        head(model.spatial, SPATIAL, name, 'policy', scale=scale)
        head(model.far, POLICIES, name, 'far', scale=scale)
    head(model.spatial, SPATIAL, 'reply', 'aux_spatial')
    for side, row in (('own', 1), ('opponent', 2)):    # classes empty, own, opponent after 20 placements
        head(model.spatial, SPATIAL, side+'_20', 'future_masked', row, 0)
        head(model.spatial, SPATIAL, side+'_6', 'future_masked', row, 0, offset=-1.)
    for name in VALUES[:4]:
        head(model.value, VALUES, name, 'value')
    head(model.value, VALUES, 'short', 'short_value')
    model.value.bias[VALUES.index('doubt')] = -4.
    return model


def plain(model):
    """Train only what a HexNet has, so that `revert` keeps working: no policy context and no inputs besides its own."""
    from hexnet import FEATURES
    model.policy_context.weight.requires_grad_(False)
    own = torch.arange(INPUTS, device=model.stem.device) < FEATURES
    model.stem.register_hook(lambda grad: grad*own)
    return model


@torch.no_grad()
def revert(model):
    """The other way of `convert`: the HexNet that computes the policy, far and value logits of a HexNet2 with margin 8, for
    evaluators that know no other network. Its training heads take the nearest ones of `model`."""
    from hexnet import FEATURES, HexNet, HexNetConfig
    c = model.config
    every = min(c.pooled, default=c.blocks)+1
    if (c.margin != HALO or c.attended or c.pooled != {i for i in range(c.blocks) if (i+1) % every == 0}
            or model.stem[..., FEATURES:].any() or model.policy_context.weight.any()):
        raise ValueError(f'No HexNet computes this network: {c}')
    net = HexNet(HexNetConfig(c.blocks, c.channels, every, 2*REACH+1, c.value_hidden, c.policy_hidden), 'masked')
    taps = tuple(torch.tensor(TAPS).T+1)

    def norm(target, source):
        target.weight.copy_(source.gain), target.bias.copy_(source.shift), target.running_mean.copy_(source.mean)
        target.running_var.copy_(source.inverse**-2-target.eps)

    def conv(target, weight):
        target.weight.zero_()
        target.weight[:, :, taps[0], taps[1]] = weight.transpose(1, 2).to(target.weight)
    conv(net.stem, model.stem[..., :FEATURES])
    for target, source in zip(net.blocks, model.blocks):
        norm(target.norm1, source.norm1), norm(target.norm2, source.norm2)
        conv(target.conv1, source.conv1), conv(target.conv2, source.conv2)
        target.line.weight.copy_(source.taps)
        if source.pool is not None:
            target.pool.weight.copy_(source.pool.weight), target.pool.bias.copy_(source.pool.bias)
    norm(net.norm, model.norm)
    for target, source in ((net.policy_hidden, model.policy_hidden), (net.value_hidden, model.value_hidden)):
        target.weight.copy_(source.weight.view_as(target.weight)), target.bias.copy_(source.bias)

    def head(target, source, rows, first=0):
        for i, row in enumerate(rows, first):
            target.weight[i], target.bias[i] = source.weight[row].view_as(target.weight[i]), source.bias[row]
    head(net.policy, model.spatial, [0]), head(net.far, model.far, [0]), head(net.value, model.value, [0])
    head(net.aux_spatial, model.spatial, [SPATIAL.index(k) for k in ('reply', 'own_6', 'own_20')])
    head(net.short_value, model.value, [VALUES.index('short')])
    net.future_masked.weight.zero_(), net.future_masked.bias.zero_()
    head(net.future_masked, model.spatial, [SPATIAL.index(k) for k in ('own_20', 'opponent_20')], 1)
    return net


@torch.no_grad()
def keep(source, blocks, margin):
    """`source` with only these of its blocks, on boards with `margin` cells around the stones. Training has to repair what is
    lost; of a network of ten blocks the last four did little."""
    c, blocks, old = source.config, list(blocks), source.state_dict()
    if c.attended:
        raise ValueError('Cannot take blocks from a network with attention')
    model = HexNet2(replace(c, blocks=len(blocks), pools=','.join(str(i) for i, b in enumerate(blocks) if b in c.pooled), margin=margin))

    def origin(name):
        first, *rest = name.split('.')
        return '.'.join((first, str(blocks[int(rest[0])]), *rest[1:])) if first == 'blocks' else name
    model.load_state_dict({name: old[origin(name)] for name in model.state_dict()})
    return model


@torch.no_grad()
def grow(source, strip, channels, blocks, pools=(), attention=(), policy_hidden=64, value_hidden=256, margin=5, seed=0):
    """A larger HexNet2 with the outputs of `source` on the same boards; evaluators and learners will draw `margin` cells
    around the stones. Its blocks spread evenly among the new ones; `pools` and `attention`
    name blocks to pool and to follow with attention besides source's. New channels, blocks and layers read random features
    and write nothing yet; their norms take the statistics of `strip`, a batch of ordinary positions."""
    old, c0, c = source.config, source.config.channels, channels
    if c < c0 or blocks < old.blocks or policy_hidden < old.policy_hidden or value_hidden < old.value_hidden:
        raise ValueError('A network can only grow')
    at = [round(i*blocks/old.blocks) for i in range(old.blocks)]
    pooled, attended = ({at[i] for i in kept} | set(new) for kept, new in ((old.pooled, pools), (old.attended, attention)))
    names = [','.join(map(str, sorted(v))) for v in (pooled, attended)]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = HexNet2(Config(c, blocks, *names, policy_hidden, value_hidden, margin))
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
    for i, origin in source.attention.items():
        target = model.attention[str(at[int(i)])]
        norm(target.norm, origin.norm)
        for name in ('query', 'key', 'value', 'out'):
            getattr(target, name)[:c0] = 0
            getattr(target, name)[:c0, :c0] = getattr(origin, name)
    norm(model.norm, source.norm)
    layer(model.policy_hidden, source.policy_hidden), layer(model.value_hidden, source.value_hidden, both)
    model.policy_context.weight[:old.policy_hidden, both] = source.policy_context.weight
    model.spatial.weight[:, :old.policy_hidden], model.spatial.bias[:] = source.spatial.weight, source.spatial.bias
    model.far.weight[:, both], model.far.bias[:] = source.far.weight, source.far.bias
    model.value.weight[:, :old.value_hidden], model.value.bias[:] = source.value.weight, source.value.bias
    old_attention = {at[int(i)] for i in source.attention}
    calibrate(model.to(strip.codes.device), strip, [c0 if i in at else 0 for i in range(blocks)],
              {i: c0 if i in old_attention else 0 for i in attended}, c0)
    return model


@torch.no_grad()
def calibrate(model, strip, kept, attended, final):
    """Normalise the inputs of every activation over the boards of `strip`, except the first kept[i] channels of block i,
    attended[i] of the attention after it and `final` of the last norm."""
    inside = strip.mask.bool()

    def measure(affine, x, first):
        variance, mean = torch.var_mean(x[inside][:, first:].float(), 0)
        affine.mean[first:], affine.inverse[first:] = mean, (variance+1e-5).rsqrt()
    x = hexstrip.conv_reference(strip, hexstrip.features_reference(strip), model.stem)
    for i, (block, first) in enumerate(zip(model.blocks, kept)):
        measure(block.norm1, x, first)
        measure(block.norm2, hexstrip.block_reference(strip, x, *block.parameters_in_order(), middle=True), first)
        x = hexstrip.block_reference(strip, x, *block.parameters_in_order())
        if i in attended:
            layer = model.attention[str(i)]
            measure(layer.norm, x, attended[i])
            x = hexstrip.attention_reference(strip, x, *layer.parameters_in_order())
    measure(model.norm, x, final)


@torch.no_grad()
def hopeful(model, share):
    """`model` with `share` of the optimistic policy's logits in its first, the one that searches use; in place."""
    i = POLICIES.index('optimistic')
    for layer in (model.spatial, model.far):
        for p in (layer.weight, layer.bias):
            p[0] += share*(p[i]-p[0])
    return model.eval()


def checkpoint(model):
    return dict(schema=SCHEMA, config=asdict(model.config), state=model.state_dict())


def save_model(path, model):
    from hexnet import save_file
    save_file(path, checkpoint(model))


def from_checkpoint(data, device='cpu', net_kernels='reference'):
    model = HexNet2(Config(**data['config']), net_kernels)
    model.load_state_dict(data['state'])
    return model.to(device)
