"""How strong Bubble was over its training: fit what was measured, then draw it.

docs/elo-history.json holds the measurements. `networks` is a tournament between checkpoints of the whole run. All of
them use one search with equal simulations, and every opening is played twice with the colours swapped, so a row counts
the pairs in which the first network made 0, 1/2, 1, 3/2 and 2 points. `six` holds the games against Six 1.3.3 at equal
time a turn. One Bradley-Terry fit gives every network and every search a strength on the scale where Six is 0.

python tools/elo_history.py [--add GAMES.jsonl] [--png]

prints the strengths and redraws web/elo.svg, the curve in web/banner.svg and the table in docs/elo-history.md. --add
first counts the games of a tournament, one JSON object a line with a, b, pair, a_color and winner. --png also renders
web/banner.png, with Playwright's Chromium.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA, PAGE = ROOT/'docs'/'elo-history.json', ROOT/'docs'/'elo-history.md'
CHART, BANNER = ROOT/'web'/'elo.svg', ROOT/'web'/'banner.svg'
LOGIT = math.log(10)/400
WALK, YOUNG = 60, 4    # Elo between networks 10,000 steps apart, and how many times that at the start of the training


def add(data, games):
    """Count a tournament's games in data['networks']; a capped game is half a point for both."""
    pairs = defaultdict(dict)
    for game in games:
        points = .5 if game['winner'] not in (0, 1) else float(game['winner'] == game['a_color'])
        pairs[game['a'], game['b'], game['pair']][game['a_color']] = points
    counts = defaultdict(lambda: [0]*5, {(a, b): row for a, b, row in data['networks']})
    for (a, b, _), points in pairs.items():
        if len(points) == 2:
            counts[a, b][round(2*sum(points.values()))] += 1
    data['networks'] = [[a, b, row] for (a, b), row in sorted(counts.items())]


def fit(data):
    """The strengths of the networks with the searches they had, as rows of step, search, Elo and standard deviation."""
    steps = sorted({step for a, b, _ in data['networks'] for step in (a, b)})
    searches = list(data['searches'])
    n, size = len(steps), len(steps)+len(searches)

    def network(step):
        """The row of the unknowns for a step; one between two networks of the tournament lies on the line between."""
        row = np.zeros(size)
        for i, value in enumerate(steps):
            row[i] = np.interp(step, steps, np.eye(n)[i])
        return row

    def played(step, search):
        row = network(step)
        row[n+searches.index(search)] = 1
        return row

    rows, points, trials = [], [], []
    for a, b, counts in data['networks']:
        rows.append(network(a)-network(b))
        points.append(sum(k*c for k, c in enumerate(counts))/2)
        trials.append(2*sum(counts))
    for match in data['six']:
        rows.append(np.mean([played(step, match['search']) for step in match['steps']], axis=0))
        points.append(match['won'])
        trials.append(match['won']+match['lost'])
    rows, points, trials = np.array(rows), np.array(points), np.array(trials)
    prior, pull = np.zeros((size, size)), np.zeros(size)
    for i in range(n-1):    # a random walk over the training, so that luck between neighbours counts for little
        middle = (steps[i]+steps[i+1])/2
        deviation = WALK*(1+(YOUNG-1)*math.exp(-middle/40000))*math.sqrt((steps[i+1]-steps[i])/10000)
        between = network(steps[i+1])-network(steps[i])
        prior += np.outer(between, between)/deviation**2
    prior[0, 0] += 1e-12
    for name, search in data['searches'].items():    # a search measured against another one in matches of its own
        if 'over' in search:
            row = np.zeros(size)
            row[n+searches.index(name)], row[n+searches.index(search['over'])] = 1, -1
            prior += np.outer(row, row)/search['deviation']**2
            pull += row*search['gain']/search['deviation']**2
    prior[n:, n:] += np.eye(len(searches))*1e-9
    unknown = np.zeros(size)
    for _ in range(100):
        chance = 1/(1+np.exp(-LOGIT*(rows@unknown)))
        slope = LOGIT*(rows.T@(points-trials*chance))+pull-prior@unknown
        curve = (rows.T*(LOGIT**2*trials*chance*(1-chance)))@rows+prior
        step = np.linalg.solve(curve, slope)
        unknown += np.clip(step, -200, 200)
        if abs(step).max() < 1e-6:
            break
    spread = np.linalg.inv(curve)
    era = sorted((search['from'], name) for name, search in data['searches'].items())
    result = []
    for step in steps:
        search = [name for start, name in era if start <= step][-1]
        row = played(step, search)
        alone = network(step)-network(data['compare'])
        result.append(dict(step=step, search=search, elo=float(row@unknown), deviation=math.sqrt(row@spread@row),
                           network=float(alone@unknown), alone=math.sqrt(max(alone@spread@alone, 0))))
    return result


def interval(won, lost):
    """Elo and Wilson's 95% interval of a score."""
    n, p, z = won+lost, won/(won+lost), 1.96
    middle, half = (p+z*z/2/n)/(1+z*z/n), z*math.sqrt(p*(1-p)/n+z*z/4/n/n)/(1+z*z/n)
    return [math.log(x/(1-x))/LOGIT for x in (p, middle-half, middle+half)]


def smooth(points):
    """Bezier controls of a curve through the points that never leaves the range between two neighbours."""
    x, y = np.array(points, float).T
    slope = np.diff(y)/np.diff(x)
    at = np.r_[slope[0], np.where(slope[1:]*slope[:-1] > 0, 2*slope[1:]*slope[:-1]/(slope[1:]+slope[:-1]+1e-12), 0), slope[-1]]
    third = np.diff(x)/3
    return [((x[i]+third[i], y[i]+at[i]*third[i]), (x[i+1]-third[i], y[i+1]-at[i+1]*third[i]), (x[i+1], y[i+1]))
            for i in range(len(x)-1)]


def number(value):
    return f'{value:.1f}'.rstrip('0').rstrip('.')


def path(points):
    return f'M{number(points[0][0])} {number(points[0][1])}'+''.join(
        'C'+' '.join(f'{number(x)} {number(y)}' for x, y in part) for part in smooth(points))


def heights(points, grid=24):
    """The curve as many points, to look up its height."""
    t, start, out = np.linspace(0, 1, grid)[:, None], np.array(points[0], float), []
    for a, b, c in smooth(points):
        out.append((1-t)**3*start+3*(1-t)**2*t*np.array(a)+3*(1-t)*t*t*np.array(b)+t**3*np.array(c))
        start = np.array(c)
    return np.concatenate(out).T


def banner(text, rows):
    """The banner with its curve, and the board lit under it, drawn from the rows."""
    left, right, high, low = 442.7, 1550, 58, 296
    top, bottom = rows[-1]['elo'], min(row['elo'] for row in rows)
    points = [(left+(right-left)*row['step']/rows[-1]['step'], high+(low-high)*(top-row['elo'])/(top-bottom)) for row in rows]
    line, (xs, ys) = path(points), heights(points)
    groups = defaultdict(list)
    for j in range(15):    # the board's cells, brighter close under the curve
        for i in range(45):
            x, y = 21*math.sqrt(3)*(i+(0 if j % 2 else .5)), 31.5*j
            near = (xs >= x-18.2) & (xs <= x+18.2)
            if left-7 < x < right+15 and near.any() and y+20 >= ys[near].min():
                light = .04+.22*math.exp(-max(0, y-np.interp(x, xs, ys))/70)
                corners = ((0, -20), (17.3, -10), (17.3, 10), (0, 20), (-17.3, 10), (-17.3, -10))
                cell = 'M'+'L'.join(f'{number(x+a)} {number(y+b)}' for a, b in corners)+'Z'
                groups['base'].append(cell)
                groups[min(.25, round(light/.025)*.025)].append(cell)
    cells = [f'<path d="{"".join(groups.pop("base"))}" fill="#14203a" stroke="#94a3b8" stroke-opacity="0.13"/>']
    cells += [f'<path d="{"".join(groups[light])}" fill="#38bdf8" fill-opacity="{light:.3f}"/>' for light in sorted(groups)]
    six = number(high+(low-high)*top/(top-bottom))
    dots = ''.join(f'<circle cx="{number(x)}" cy="{number(y)}" r="2.4"/>' for x, y in points[:-1])
    parts = {
        'under': f'<clipPath id="under"><path d="{line}L{right} 444L{left} 444Z"/></clipPath>',
        'cells': '<g id="cells" mask="url(#undermask)">\n'+'\n'.join(cells)+'\n</g>',
        'six': f'<g id="six"><path d="M{left+150} {six}H{right}" stroke="#94a3b8" stroke-opacity="0.7" stroke-width="1.5" '
               f'stroke-dasharray="6 5"/><text x="{left+150}" y="{float(six)-8:.1f}" font-family="ui-monospace, Consolas, '
               'monospace" font-size="14" font-weight="700" fill="#a9bad3">Six 1.3.3</text></g>',
        'curve': f'<path id="curve" d="{line}" fill="none" stroke="#38bdf8" stroke-width="3.2" stroke-linecap="round" '
                 'stroke-linejoin="round" filter="url(#lineglow)"/>',
        'dots': f'<g id="dots" fill="#c4ecff">{dots}</g>',
        'now': f'<g id="now" filter="url(#glowGold)" transform="translate({number(points[-1][0]-1454.1)} '
               f'{number(points[-1][1]-69.4)})">'}
    for name, part in parts.items():
        tag = {'under': 'clipPath', 'curve': 'path'}.get(name, 'g')
        end = {'curve': '/>', 'now': '>'}.get(name, f'</{tag}>')
        text, found = re.subn(rf'<{tag} id="{name}".*?{end}', lambda _: part, text, count=1, flags=re.S)
        if not found:
            raise ValueError(f'web/banner.svg has no element {name}')
    return text


def chart(data, rows):
    """web/elo.svg: the strength over the training, the games against Six and what the run's own ladder claimed."""
    left, right, high, low = 96, 1120, 132, 548
    at = {row['step']: row['elo'] for row in rows}
    claims = [(step, elo+at[data['compare']]-dict(data['ladder'])[data['compare']]) for step, elo in data['ladder']]
    top = 250*math.ceil((max(elo for _, elo in claims)+60)/250)
    bottom = 250*math.floor(min([elo for _, elo in claims]+[row['elo']-1.96*row['deviation'] for row in rows])/250)

    def x(step):
        return left+(right-left)*step/rows[-1]['step']

    def y(elo):
        return low-(low-high)*(elo-bottom)/(top-bottom)

    def text(px, py, words, size=14, fill='#a9bad3', anchor='start', weight=400):
        return (f'<text x="{number(px)}" y="{number(py)}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
                f'font-weight="{weight}">{words}</text>')

    def line(d, colour, width=2, more=''):
        return f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="{width}" stroke-linecap="round" {more}/>'

    def dot(px, py, radius, colour):
        return f'<circle cx="{number(px)}" cy="{number(py)}" r="{radius}" fill="{colour}" stroke="#0d1a34" stroke-width="2"/>'

    blue, gold, quiet, bright = '#1fa3e0', '#d08c08', '#7487a5', '#eef6ff'
    title = 'Bubble against Six 1.3.3 over its training'
    scores = '; '.join(f'{match["won"]}-{match["lost"]} at step {" and ".join(f"{s:,}" for s in match["steps"])}'
                       for match in data['six'])
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="628" viewBox="0 0 1200 628" role="img" '
           'aria-labelledby="t d" font-family="system-ui, -apple-system, \'Segoe UI\', Roboto, sans-serif">',
           f'<title id="t">{title}</title>',
           f'<desc id="d">Elo from {rows[0]["elo"]:.0f} at step {rows[0]["step"]:,} to {rows[-1]["elo"]:+.0f} at step '
           f'{rows[-1]["step"]:,}. Games won and lost against Six: {scores}.</desc>',
           '<rect x="0.5" y="0.5" width="1199" height="627" rx="18" fill="#0d1a34" stroke="#2a4677"/>',
           text(40, 46, title, 24, bright, weight=650),
           text(40, 72, 'Elo with about one second a turn on the same GPU. Six is 0 and the shade is the 95% interval.', 15)]
    for elo in range(500*math.ceil(bottom/500), top+1, 500):
        out.append(line(f'M{left} {number(y(elo))}H{right}', '#22365c', 1) if elo else
                   line(f'M{left} {number(y(0))}H{right}', '#a9bad3', 1.5, 'stroke-dasharray="6 4"'))
        out.append(text(left-12, y(elo)+5, f'{elo:+,}'.replace('-', '\u2212') if elo else '0', anchor='end'))
    for step in range(0, rows[-1]['step']+1, 100000):
        out.append(text(x(step), low+26, f'{step:,}', anchor='middle'))
    out += [text((left+right)/2, low+54, 'Training step', anchor='middle'), text(left+8, y(0)-8, 'Six 1.3.3', fill=bright)]
    out.append(line(path([(x(step), y(elo)) for step, elo in claims]), quiet, more='stroke-dasharray="1 6"'))
    points = [(x(row['step']), y(row['elo'])) for row in rows]
    edges = [heights([(px, y(row['elo']+side*1.96*row['deviation'])) for (px, _), row in zip(points, rows)]) for side in (1, -1)]
    outline = np.concatenate([edges[0].T, edges[1].T[::-1]])
    out.append(f'<path d="M{"L".join(f"{number(px)} {number(py)}" for px, py in outline)}Z" fill="{blue}" fill-opacity="0.14"/>')
    out.append(line(path(points), blue, more='stroke-linejoin="round"'))
    out += [dot(px, py, 4, blue) for px, py in points]
    for match in data['six']:
        elo, least, most = interval(match['won'], match['lost'])
        px = x(sum(match['steps'])/len(match['steps']))
        out += [line(f'M{number(px)} {number(y(least))}V{number(y(most))}', gold), dot(px, y(elo), 6, gold)]
        place = match.get('label', 'below')
        px, py, anchor = {'left': (px-12, y(elo)+5, 'end'), 'right': (px+12, y(elo)+5, 'start'),
                          'below': (px, y(least)+19, 'middle')}[place]
        out.append(text(px, py, f'{match["won"]}-{match["lost"]}', 15, bright, anchor, 650))
    for note in data['notes']:
        px, py = x(note['at'][0]), y(note['at'][1])
        tx, ty = x(note['text'][0]), y(note['text'][1])
        out.append(line(f'M{number(tx+6)} {number(ty-5)}L{number(px)} {number(py)}', quiet, 1))
        out += [text(tx, ty+18*i, words, anchor='end') for i, words in enumerate(note['words'])]
    key = 40
    for marks, words, wide in ((line('M{0} 98H{1}', blue)+dot(1e6, 98, 4, blue).replace('1000000', '{2}'),
                                "Bubble, with October's or December's search", 350),
                               (line('M{2} 90V106', gold)+dot(1e6, 98, 6, gold).replace('1000000', '{2}'),
                                'Games against Six, won-lost', 250),
                               (line('M{0} 98H{1}', quiet, more='stroke-dasharray="1 6"'), "What the run's own ladder claimed", 0)):
        out += [marks.format(key, key+28, key+14), text(key+38, 103, words)]
        key += wide
    return '\n'.join(out)+'\n</svg>\n'


def table(rows, compare):
    lines = [f'| Step | Search | Network alone, over step {compare:,} | Bubble against Six 1.3.3 |', '| ---: | --- | ---: | ---: |']
    for row in rows:
        alone = '0' if row['step'] == compare else f"{row['network']:+.0f} ± {1.96*row['alone']:.0f}"
        lines.append(f"| {row['step']:,} | {row['search']} | {alone} | {row['elo']:+.0f} ± {1.96*row['deviation']:.0f} |")
    return '\n'.join(lines)


def drawn(data=None, banner_text=None, page=None):
    """The files that follow from the data, {path: text}."""
    data = data or json.loads(DATA.read_text(encoding='utf-8'))
    rows = fit(data)
    page = re.sub(r'(<!-- strengths -->\n).*?(\n<!-- /strengths -->)', lambda m: m[1]+table(rows, data['compare'])+m[2],
                  page or PAGE.read_text(encoding='utf-8'), flags=re.S)
    return {CHART: chart(data, rows), BANNER: banner(banner_text or BANNER.read_text(encoding='utf-8'), rows), PAGE: page}


def render(svg, png, width, height):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as play:
        browser = play.chromium.launch()
        page = browser.new_page(viewport=dict(width=width, height=height))
        page.set_content(f'<body style="margin:0">{svg.read_text(encoding="utf-8")}</body>')
        page.screenshot(path=str(png), omit_background=True)
        browser.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--add', type=Path)
    parser.add_argument('--png', action='store_true')
    options = parser.parse_args()
    data = json.loads(DATA.read_text(encoding='utf-8'))
    if options.add:
        add(data, map(json.loads, options.add.read_text(encoding='utf-8').splitlines()))
        DATA.write_text(json.dumps(data, indent=1)+'\n', encoding='utf-8', newline='\n')
    for file, text in drawn(data).items():
        file.write_text(text, encoding='utf-8', newline='\n')
    print(table(fit(data), data['compare']))
    if options.png:
        render(BANNER, BANNER.with_suffix('.png'), 1600, 440)


if __name__ == '__main__':
    main()
