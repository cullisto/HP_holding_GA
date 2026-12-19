"""25残基の保存済み900試行から、配列別の最良解と厳密解との比較図を作る。"""

import argparse
import json
import subprocess
from pathlib import Path

from scripts.diversity_pilot import CASES_25, MAIN_SEEDS, METHODS, ROOT
from scripts.summarize_diversity import read_trials
from src.fold_plot import HEIGHT, W, fold_svg, trial_svg
from src.hp_scoring import reference_contacts

import numpy as np


def sheet(panels):
    """各パネルのサイズを保ち、2列に並べる。"""
    gap = 12
    width = 2*W + gap
    height = ((len(panels)+1)//2)*(HEIGHT+gap) - gap
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             f'viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="#e8eff1"/>']
    for i, svg in enumerate(panels):
        x, y = (i%2)*(W+gap), (i//2)*(HEIGHT+gap)
        parts.append(f'<g transform="translate({x},{y})">{svg}</g>')
    return "\n".join(parts + ["</svg>"])


def plot_main25(folder, png=False):
    groups = read_trials(["main25.csv"], CASES_25, MAIN_SEEDS)
    exact = json.loads((ROOT / "optima25.json").read_text(encoding="utf-8"))
    folder.mkdir(exist_ok=True, parents=True)

    def save(name, svg):
        path = folder / f"{name}.svg"
        path.write_text(svg, encoding="utf-8")
        if png:
            subprocess.run(["rsvg-convert", "-z", "3", "-o", str(path.with_suffix(".png")),
                            str(path)], check=True)

    best, comparison = [], []
    for name, _, hp, target in CASES_25:
        rows = [r for method in METHODS for r in groups[name, method]]
        r = min(rows, key=lambda row: (int(row["gap"]), int(row["generation"]), int(row["seed"])))
        path = ROOT / f'{name}_{r["seed"]}_{r["mode"]}_{r["local_search"]}.json'
        data = json.loads(path.read_text(encoding="utf-8"))
        event = data["improvements"][-1]
        if (any(str(v if v is not None else "") != r[k] for k, v in data["meta"].items())
                or event["contacts"] != int(r["contacts"]) or event["generation"] != int(r["generation"])):
            raise ValueError(path)
        svg = trial_svg(path, title=f"{name} · GA best")
        save(name, svg)
        best.append(svg)
        print(name, path.name, event["contacts"], "/", target, "generation", event["generation"])
        if event["contacts"] < target:
            points = exact[name]["examples"][0]
            if exact[name]["sequence"] != hp or reference_contacts(np.array(points), hp, 2) != target:
                raise ValueError(name)
            optimum = fold_svg(hp, points, target=target, title=f"{name} · Exact",
                               subtitle="Branch and bound  ·  Optimal conformation")
            save(f"{name}_exact", optimum)
            comparison.extend([svg, optimum])
    save("main25", sheet(best))
    if comparison:
        save("main25_comparison", sheet(comparison))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=Path("output/folds"), type=Path)
    parser.add_argument("--png", action="store_true", help="rsvg-convert で3倍のPNGも書き出す")
    args = parser.parse_args()
    plot_main25(args.output, args.png)
