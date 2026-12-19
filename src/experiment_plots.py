"""本実験の実測履歴から、6条件を同じ配置で比較できるSVGを作る。"""

from html import escape
from math import dist
from statistics import median

from .experiment import BUDGETS, SEEDS
from .hp_ga import Mode
from .main import SEQUENCES
from .pilot_summary import TARGETS


STYLES = {
    Mode.DARWIN: ("ダーウィン", "#1365ac", ""),
    Mode.BALDWIN: ("ボールドウィン", "#b54808", "9 4"),
    Mode.LAMARCK: ("ラマルク", "#00826a", "3 4"),
}


def make_plot(curves, *, timed, percent=None, budgets=BUDGETS):
    axis = "seconds" if timed else "generation"
    unit = "秒" if timed else "世代"
    metric = "最良接触数の中央値" if percent is None else f"文献値の{percent}%への累積到達率"
    title = f"{metric}  ／  {'経過時間' if timed else '世代数'}"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="724" viewBox="0 0 1160 724">',
        f'<title>{title}</title><rect width="1160" height="724" fill="white"/>',
        '<g font-family="Yu Gothic, sans-serif" font-size="15" fill="#20334b">',
        f'<text x="30" y="39" font-size="21" font-weight="bold">{title}</text>',
    ]

    def line(points, color, dash="", width=2.5):
        attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="{width}"'
                     f'{attr} points="{points}"/>')

    for i, (name, color, dash) in enumerate(STYLES.values()):
        x = 600 + 187*i
        line(f"{x},33 {x+36},33", color, dash)
        parts.append(f'<text x="{x+45}" y="39">{escape(name)}</text>')

    for i, ((dim, length), seconds) in enumerate(budgets.items()):
        x, y = 56 + (i % 3)*382, 315 + (i // 3)*324
        w, h = 306, 208
        target = TARGETS[dim, length]
        end = seconds if timed else 200
        top = target if percent is None else 100
        parts.append(f'<text x="{x}" y="{y-h-17}" font-size="17" font-weight="bold">'
                     f'{dim}次元 ・ {length}残基</text>')
        for tick in (0, top//2, top):
            ty = y - h*tick/top
            line(f"{x},{ty} {x+w},{ty}", "#dae2e9", width=1)
            label = f"{tick}%" if percent else str(tick)
            parts.append(f'<text x="{x-8}" y="{ty+5}" text-anchor="end">{label}</text>')
        for tick in (0, end/2, end):
            parts.append(f'<text x="{x+w*tick/end}" y="{y+24}" text-anchor="middle">'
                         f'{tick:g}{unit}</text>')
        for mode, (_, color, dash) in STYLES.items():
            events = sorted((u[axis], seed, u["contacts"]) for seed in SEEDS
                            for u in curves[dim, length, seed, mode] if u[axis] <= end)
            scores = {}
            steps = []
            for t, seed, c in events:
                scores[seed] = c
                if percent is None:
                    if len(scores) < len(SEEDS):
                        continue  # 全試行で最初の有効な構造を評価してから描く。
                    v = median(scores.values())
                else:
                    v = 100 * sum(100*s >= percent*target for s in scores.values()) / len(SEEDS)
                if steps and steps[-1][0] == t:
                    steps[-1] = (t, v)
                elif not steps or steps[-1][1] != v:
                    steps.append((t, v))
            coords = []
            previous = None
            for t, v in steps:
                tx, ty = x+w*t/end, y-h*v/top
                if previous is not None:
                    coords.append(f"{tx:.2f},{previous:.2f}")
                coords.append(f"{tx:.2f},{ty:.2f}")
                previous = ty
            coords.append(f"{x+w},{previous:.2f}")
            line(" ".join(coords), color, dash)
    parts.append('</g></svg>')
    return "\n".join(parts)


def write_plots(folder, curves, budgets=BUDGETS):
    for timed, axis in [(True, "time"), (False, "generation")]:
        for percent, metric in [(None, "contacts"), (80, "hits80"), (100, "hits100")]:
            path = folder / f"experiment_{metric}_{axis}.svg"
            path.write_text(make_plot(curves, timed=timed, percent=percent, budgets=budgets),
                            encoding="utf-8")
    (folder / "experiment_folds.svg").write_text(fold_examples(curves, budgets), encoding="utf-8")


def fold_examples(curves, budgets=BUDGETS):
    """各格子の48残基で制限時間内に最高値を得た例を描く。"""
    hp = SEQUENCES[48]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="600" viewBox="0 0 1160 600">',
        '<title>長さ48の折り畳み構造</title><rect width="1160" height="600" fill="white"/>',
        '<g font-family="Yu Gothic, sans-serif" fill="#20334b" text-anchor="middle">',
    ]
    for dim, cx in [(2, 290), (3, 870)]:
        seed, mode, u = max(((s, m, update) for s in SEEDS for m in Mode
                             for update in curves[dim, 48, s, m]
                             if update["seconds"] <= budgets[dim, 48]),
                            key=lambda item: item[2]["contacts"])
        points = u["points"]
        xy = points if dim == 2 else [(x+0.31*y, z+0.24*y) for x, y, z in points]
        xs, ys = zip(*xy)
        scale = 422 / max(max(xs)-min(xs), max(ys)-min(ys))
        screen = [(cx + scale*(x-(max(xs)+min(xs))/2),
                   300 - scale*(y-(max(ys)+min(ys))/2)) for x, y in xy]
        parts.append(f'<text x="{cx}" y="35" font-size="21" font-weight="bold">'
                     f'{dim}次元・{u["contacts"]}接触</text>')
        parts.append(f'<text x="{cx}" y="60" font-size="16">'
                     f'{STYLES[mode][0]}　シード{seed}　第{u["generation"]}世代</text>')
        for i, (x, y) in enumerate(screen):
            for j in range(i+1, len(hp)):
                if j == i+1:
                    style = 'stroke="#34495e" stroke-width="4"'
                elif hp[i] == hp[j] == "H" and dist(points[i], points[j]) == 1:
                    style = 'stroke="#cb4831" stroke-width="2.5" stroke-dasharray="5 3"'
                else:
                    continue
                xx, yy = screen[j]
                parts.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{xx:.2f}" y2="{yy:.2f}" {style}/>')
        for i, (x, y) in enumerate(screen):
            color = "#ffbd5b" if hp[i] == "H" else "#d7eff9"
            parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="11" fill="{color}" '
                         f'stroke="#20334b" stroke-width="1.2"/>')
            parts.append(f'<text x="{x:.2f}" y="{y+4:.2f}" font-size="12">{i+1}</text>')
    parts.append('<text x="580" y="571" font-size="17">'
                 '橙色＝H　 水色＝P　 実線＝主鎖　 赤い破線＝H同士の接触　 数字＝配列中の位置</text>')
    parts.append('</g></svg>')
    return "\n".join(parts)
