"""高速化後の新旧2方式を検証して集計する。差は最初改善法から10回探索を引く。"""

import argparse
import csv
from collections import defaultdict
from math import ceil
from pathlib import Path
from statistics import mean, median, quantiles

from .experiment import NUMBA_BUDGETS
from .experiment_summary import summarize
from .hp_ga import Backend, LocalSearch, Mode


def pilot_budgets(rows):
    """同じ問題を解いた5手法の200世代所要時間の中央値の最大を切り上げる。"""
    samples = defaultdict(dict)
    for r in rows:
        key = int(r["dimension"]), int(r["length"]), r["search"], r["mode"]
        seed = int(r["seed"])
        if r["backend"] != Backend.NUMBA or seed in samples[key]:
            raise ValueError(f"Invalid pilot record: {key}, {seed}")
        samples[key][seed] = float(r["new_s"])
    expected = {(d, n, search, mode) for d, n in NUMBA_BUDGETS
                for search in LocalSearch for mode in Mode
                if mode != Mode.DARWIN or search == LocalSearch.FIXED}
    if samples.keys() != expected or any(set(s) != {0, 1, 2} for s in samples.values()):
        raise ValueError("Expected 90 pilot runs")
    return {key: ceil(max(median(v.values()) for k, v in samples.items() if k[:2] == key))
            for key in NUMBA_BUDGETS}


def pairs(fixed, first):
    def key(r):
        return r["dimension"], r["length"], r["seed"], r["mode"]

    newer = {key(r): r for r in first}
    if len(newer) != len(first) or len({key(r) for r in fixed}) != len(fixed):
        raise ValueError("Duplicate trial")
    for a in fixed:
        b = newer.pop(key(a))
        if any(a[k] != b[k] for k in ("initial_sha256", "T", "target", "position", "backend")):
            raise ValueError(f"Incompatible trials: {key(a)}")
        if a["mode"] == Mode.DARWIN and any(
                a[k] != b[k] for k in ("contacts_200", "best_200", "first80_200", "first100_200",
                                       "evaluations_200", "mean_before_200")):
            raise ValueError(f"Darwin control differs: {key(a)}")
        yield a, b
    if newer:
        raise ValueError("Unpaired trials")


def comparisons(paired):
    for (d, n), t in NUMBA_BUDGETS.items():
        for mode in Mode:
            group = [(a, b) for a, b in paired if (a["dimension"], a["length"], a["mode"]) == (d, n, mode)]
            if len(group) != 30:
                raise ValueError(f"Incomplete group: {d}, {n}, {mode}")
            for suffix in ("T", "200"):
                field = "contacts_" + suffix
                diff = [b[field] - a[field] for a, b in group]
                row = dict(dimension=d, length=n, mode=mode, cutoff=suffix, T=t,
                           target=group[0][0]["target"], wins=sum(x > 0 for x in diff),
                           ties=diff.count(0), losses=sum(x < 0 for x in diff), mean_delta=mean(diff))
                for label, runs in zip(("fixed", "first"), zip(*group)):
                    scores = [r[field] for r in runs]
                    q1, q2, q3 = quantiles(scores, n=4, method="inclusive")
                    row.update({label + "_" + k: v for k, v in dict(
                        median=q2, q1=q1, q3=q3, best=max(scores), mean=mean(scores),
                        hit80=sum(r[field] >= r["target80"] for r in runs),
                        hit100=sum(r[field] >= r["target"] for r in runs),
                        seconds_200=median(r["seconds_200"] for r in runs),
                        generations_T=median(r["generations_T"] for r in runs),
                    ).items()})
                yield row


def plot_wins(rows):
    """同じ初期集団での差の符号を、比較時点ごとに並べる。"""
    colors = ("#00786f", "#dde3e9", "#ba4b21")
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="700" viewBox="0 0 1100 700">',
        '<rect width="1100" height="700" fill="white"/>',
        '<g font-family="Yu Gothic, sans-serif" fill="#172d45" font-size="16">',
        '<text x="32" y="45" font-size="25" font-weight="bold">最初改善法と10回探索の勝敗</text>',
        '<text x="32" y="77">同一シードでの最良接触数を比較。各行30組。</text>',
    ]
    for i, title in enumerate(("最初改善法が上", "同点", "10回探索が上")):
        x = 550 + 176*i
        parts.append(f'<rect x="{x}" y="39" width="16" height="16" fill="{colors[i]}"/>')
        parts.append(f'<text x="{x+23}" y="53">{title}</text>')
    for j, (cutoff, title) in enumerate((("T", "同じ制限時間"), ("200", "200世代"))):
        x0 = 285 + 406*j
        parts.append(f'<text x="{x0}" y="118" font-size="18" font-weight="bold">{title}</text>')
        for i, r in enumerate(r for r in rows if r["mode"] != Mode.DARWIN and r["cutoff"] == cutoff):
            y = 140 + 42*i + 6*(i//2)
            if j == 0:
                mode = "ボールドウィン" if r["mode"] == Mode.BALDWIN else "ラマルク"
                parts.append(f'<text x="32" y="{y+19}">{r["dimension"]}D・{r["length"]}残基</text>')
                parts.append(f'<text x="144" y="{y+19}">{mode}</text>')
            x = x0
            for color, field in zip(colors, ("wins", "ties", "losses")):
                width = r[field]*9
                parts.append(f'<rect x="{x}" y="{y}" width="{width}" height="26" fill="{color}"/>')
                x += width
            label = f'{r["wins"]} / {r["ties"]} / {r["losses"]}'
            parts.append(f'<text x="{x+10}" y="{y+19}">{label}</text>')
    parts.append('</g></svg>')
    return "\n".join(parts)


def main(root, pilot):
    if pilot:
        with pilot.open(encoding="utf-8") as stream:
            if pilot_budgets(csv.DictReader(stream)) != NUMBA_BUDGETS:
                raise ValueError("Pilot-derived limits differ from experiment settings")
    results = []
    for method in LocalSearch:
        folder = root / method
        results.append(summarize(folder / "experiment", folder, method, Backend.NUMBA))
    paired = list(pairs(*results))
    rows = list(comparisons(paired))
    with (root / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (root / "wins.svg").write_text(plot_wins(rows), encoding="utf-8")
    print(f"{len(paired)} matched pairs, {len(rows)} comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("output/numba"))
    parser.add_argument("--pilot", type=Path, help="高速化した予備実験のCSVから時間設定を再検査する")
    args = parser.parse_args()
    main(args.root, args.pilot)
