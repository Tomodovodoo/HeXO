"""The learner of a training run whose network is a strip network (hexnet2), in phases.

    python strip_live.py --run RUN --source CHECKPOINT --phases 0    once
    python strip_live.py --run RUN                                   from then on, as bubble.py train does

It packs the actors' new shards into a store. Once the positions they searched since the last phase pay for the steps of
another, each used the run's `samples_per_row` times, strip_learn trains on until its next check, `check` steps on. The
actors go on meanwhile and share the GPU. The averaged weights become checkpoints/<variant>/<step>, which the evaluator
rates like any other. The learning rate follows a cosine over a cycle of `steps`, which is many phases long.

RUN/strip is a run of strip_learn: the settings (config.json, read again for every phase), the training state and the
store. live.json counts the searched positions that earlier phases used. The first call makes it from a strip network that
strip_learn trained, exports that network as the first of a new variant and has every service of the run follow the variant
(live-variant.json). Games the run has by then stay out, but a store packed there before it (replay.py) is kept.
"""
import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import time

import torch

from bubble import strip_run
import branches
import dense_config
from dense_data import shard_dirs
from dense_learn import PhaseHeartbeat, STATUS_SECONDS, checkpoints, status_path
import hexnet
import hexnet2
from legacy.train import write_json
import replay
import strip_learn

POLL_SECONDS = 15.
WINDOW = 10000000    # positions stored last that a phase draws from; with 700,000 a run stopped getting stronger

PARTS = strip_learn.Part('*', .65, newest=WINDOW), strip_learn.Part(branches.FOLDER, .35, None, newest=WINDOW)    # of a batch


def folder(run):
    return Path(run)/'strip'


def pack(run, skip=False):
    """Append the run's new shards and the positions beside their games to its store, or have it `skip` them for good; returns
    how many positions with a search policy it holds."""
    writer = replay.Writer(folder(run)/'store')
    try:
        if skip:
            writer.shards['games'] = [path.name for path in shard_dirs(run)]
        replay.import_run(writer, 'games', run)
    finally:
        writer.close()
    return writer.log['policies']+branches.gather(replay.Store(folder(run)/'store'), run, skip)


def begin(run, variant, source):
    """Make RUN/strip from a HexNet2 checkpoint, whose steps go on from the number in its name (14500.pt, 600000/ema.pt)."""
    if checkpoints(run, variant):
        raise ValueError(f'{run} has checkpoints of {variant} already: name another --variant')
    model = hexnet.load_model(source)
    if not isinstance(model, hexnet2.HexNet2):
        raise ValueError(f'{source} is no strip network; strip_learn.py makes one from it')
    used = pack(run, skip=True)
    settings = strip_learn.Settings(str((folder(run)/'store').resolve()), [asdict(p) for p in PARTS], check=1000)
    strip_learn.create(folder(run), model, settings, next((int(n) for n in (source.stem, source.parent.name) if n.isdigit()), 0))
    write_json(run/dense_config.LIVE_VARIANT, dict(variant=variant))
    write_json(folder(run)/'live.json', dict(used=used))


def export(run, variant, rows):
    """Publish the averaged weights of the training state as checkpoints/<variant>/<step>, unless that exists."""
    state = torch.load(folder(run)/'state.pt', map_location='cpu', weights_only=True)
    step, final = state['step'], Path(run)/'checkpoints'/variant/f'{state["step"]:06d}'
    if final.exists():
        return
    model, log, measured = hexnet2.from_checkpoint(state['average']), folder(run)/'log.jsonl', None
    settings = json.loads((folder(run)/'config.json').read_text(encoding='utf-8'))
    del settings['store']    # a path on this machine; a manifest may become part of a release
    lines = [json.loads(line) for line in log.read_text(encoding='utf-8').splitlines()] if log.exists() else []
    for line in lines:
        if 'validation' in line and line['step'] == step:
            first = next(iter(line['validation'].values()))
            measured = dict(policy_ce=first['policy'], policy_target_entropy=first['target_entropy'],
                            policy_kl=first['policy']-first['target_entropy'], policy_top1=first['best_move'], value_bce=first['value'])
    stage = final.with_name(f'.pending-{final.name}')
    stage.mkdir(parents=True, exist_ok=True)
    hexnet2.save_model(stage/'ema.pt', model)
    write_json(stage/'manifest.json', dict(
        variant=variant, step=step, created_at=time.time(), rows=rows, model=asdict(model.config), ema_sha256=hexnet.model_digest(model),
        learner=settings, metrics=dict(validation=measured, validation_sources=None)))
    stage.rename(final)
    if measured:
        dense_config.append_metrics(run, f'learner-{variant}', step=step, validation=True, **measured)
    dense_config.log_event(run, 'learner', 'export', f'{variant} exported step {step}', variant=variant, step=step,
                           checkpoint=f'{variant}/{final.name}', metrics=dict(validation=measured))


class Learner(strip_learn.Learner):
    """strip_learn's, whose log the dashboard draws too. The checkpoints of the run are its exports."""

    def __init__(self, run, variant, device):
        self.live, self.variant, self.rate = run, variant, 0.
        super().__init__(folder(run), device)

    def log(self, **values):
        super().log(**values)
        if 'policy' in values:
            self.rate = values['rate']
            dense_config.append_metrics(self.live, f'learner-{self.variant}', step=self.at, lr=values['lr'],
                                        policy_ce=values['policy'], value_bce=values['value'], grad_norm=values['norm'],
                                        samples_per_second=values['rate'])

    def export(self, folder, store, lessons=None):
        self.log(validation=self.validate(store, lessons))


def main():
    p = argparse.ArgumentParser(description='Train the strip network of a run in phases, on what its actors play.')
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--source', type=Path, help='the strip network that a run without RUN/strip starts from')
    p.add_argument('--variant', default='strip', help='the name that its checkpoints then get')
    p.add_argument('--phases', type=int, default=math.inf, help='leave after so many (default: never)')
    args = p.parse_args()
    run = args.run
    if not strip_run(run):
        if args.source is None:
            p.error(f'{run} has no strip network yet: name one with --source')
        begin(run, args.variant, args.source)
    config = dense_config.load(run)
    variant, per_row = config.learner.variant, config.learner.samples_per_row
    state = torch.load(folder(run)/'state.pt', map_location='cpu', weights_only=True)
    step, first = state['step'], state['begin']    # of the training so far and of the current cycle
    used, rows, exported, need, request, told = json.loads((folder(run)/'live.json').read_text())['used'], 0, None, 1, None, 0.
    status = PhaseHeartbeat(status_path(run, variant))

    def say(stage, share=0., **fields):
        """Publish the state; `share` of the current phase is done."""
        nonlocal told
        told = time.monotonic()
        defaults = dict(samples_per_second=0., phase_waiting=[], error=None)
        status.write(**dict(defaults, stage=stage, variant=variant, step=step, last_export_step=exported, rows_available=rows,
                            backlog_rows=rows-used, phase_rows=need, phase_request=request, phase_actors=0,
                            samples_per_row=per_row*(used+share*need)/max(rows, 1), samples_per_row_target=per_row,
                            vram=hexnet.vram(), **fields))
    dense_config.log_event(run, 'learner', 'info', f'{variant} strip learner started at step {step}', variant=variant, step=step)
    try:
        while True:
            rows = pack(run)
            settings = json.loads((folder(run)/'config.json').read_text(encoding='utf-8'))
            cut = (step-first) % settings['check']    # steps done of a phase that was cut short
            if not cut and exported != step:
                export(run, variant, rows)
                exported = step
            if args.phases <= 0:
                break
            left = max(1, min(settings['check']-cut, first+settings['steps']-step))
            need = math.ceil((cut+left)*settings['batch']/per_row)
            if rows-used < need and not cut:
                say('phase-idle')
                time.sleep(POLL_SECONDS)
                continue
            request = f'{os.getpid()}:{time.time_ns()}'    # keeps the heartbeat going through the phase
            say('training')
            learner, end = Learner(run, variant, config.device), step+left

            def beat():
                nonlocal step
                if time.monotonic()-told > STATUS_SECONDS:
                    step = learner.at
                    say('training', 1-(end-step)/(cut+left), samples_per_second=learner.rate)
                return False
            learner.train(left, stop=beat)
            step, first, used = learner.at, learner.begin, used+need
            write_json(folder(run)/'live.json', dict(used=used))
            say('exporting')
            export(run, variant, rows)
            exported, request = step, None
            args.phases -= 1
            del learner, beat
            if torch.cuda.is_available():
                torch.cuda.empty_cache()    # the actors need the memory
        say('idle')
    except BaseException as error:
        request, stopped = None, isinstance(error, KeyboardInterrupt)
        if not stopped:
            dense_config.log_event(run, 'learner', 'error', f'{variant} strip learner failed: {error!r}', variant=variant, step=step)
        say('idle' if stopped else 'failed', error=None if stopped else repr(error))
        raise
    finally:
        status.close()


if __name__ == '__main__':
    main()
