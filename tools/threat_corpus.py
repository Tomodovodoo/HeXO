"""Writes the positions tools/threat_bench.cpp reads, all from this repository's fixtures.

python tools/threat_corpus.py build/threats

games.txt       every position of the games in tests/fixtures/tactical_positions.json from the fifth stone on
leaves.txt      half of those with one to four plausible stones added, the way a search leaves the game; the solver's
                starting numbers were fitted on these
validation.txt  the same from the other half
puzzles.txt     the Strix puzzles and this repository's forced wins and lost defences
"""
import argparse
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'python'))
from hexo import Game
from notation import loads

FIXTURES = ROOT/'tests/fixtures'
PUZZLES = ROOT/'tools/tactical/vendor/hexo-strix/scripts/fixtures/forcing_puzzles'
AXES = (1, 0), (0, 1), (1, -1)


def row(name, stones, mover, remaining):
    return ' '.join(map(str, (name, mover, remaining, len(stones), *(v for stone in stones for v in stone))))


def played(name, history):
    """The row of a game record, whose stones and mover follow from the turn order."""
    owner = lambda stone: (stone+1)//2 % 2
    return row(name, [(q, r, owner(k)) for k, (q, r) in enumerate(history)], owner(len(history)), 2 if len(history) % 2 else 1)


def leaf(history, rng):
    """`history` with one to four more stones near the latest ones, or None when they end the game."""
    history = list(history)
    for _ in range(rng.randint(1, 4)):
        near = {}
        for q, r in history[-24:]:
            for a, b in AXES:
                for k in range(-4, 5):
                    cell = q+k*a, r+k*b
                    near[cell] = near.get(cell, 0)+5-abs(k)
        cells = [c for c in near if c not in history]
        history.append(rng.choices(cells, [near[c]**2 for c in cells])[0])
        if Game(history).winner >= 0:
            return None
    return history


def puzzles():
    for path in sorted(PUZZLES.glob('*.json')):
        puzzle, side = json.loads(path.read_text(encoding='utf-8')), dict(P1=0, P2=1)
        if 'stones' in puzzle and 'attacker' in puzzle:
            yield row(path.stem, [(q, r, side[p]) for q, r, p in puzzle['stones']], side[puzzle['attacker']],
                      puzzle['placements_remaining'])
    for name in ('forced-wins', 'lost-quiet-defence'):
        text = (FIXTURES/f'{name}.htttx').read_text(encoding='utf-8')
        for k, record in enumerate(re.split(r'(?=version\[1\];)', text)[1:]):
            yield played(f'{name}-{k}', loads(record).history)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out', type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    games = json.loads((FIXTURES/'tactical_positions.json').read_text(encoding='utf-8'))['positions']
    prefixes = [(f'{name}/{n}', [tuple(c) for c in moves[:n]]) for name, moves in games.items() for n in range(5, len(moves)+1)]

    def write(name, rows):
        rows = list(rows)
        (out/name).write_text('\n'.join(rows)+'\n', encoding='utf-8', newline='\n')
        print(f'{len(rows):5} {name}')

    write('games.txt', (played(*p) for p in prefixes))
    for file, seed, half in (('leaves.txt', 7, 0), ('validation.txt', 8, 1)):
        rng = random.Random(seed)
        leaves = ((name, leaf(history, rng)) for name, history in prefixes[half::2])
        write(file, (played(name, history) for name, history in leaves if history))
    write('puzzles.txt', puzzles())


if __name__ == '__main__':
    main()
