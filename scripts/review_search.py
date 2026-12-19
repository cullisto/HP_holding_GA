"""PR #2 の保存結果を再採点し、同じ採点回数と近傍の違いを調べる。"""

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.audit_hp_neighborhood import can_improve, short_segments
from src.experiment import cases, default_output
from src.hp_ga import HP2D, HP3D, GeneticAlgorithm, LocalSearch, initial_population, pivot_neighbors
from src.main import SEQUENCES
from src.hp_numba import Workspace
from src.hp_scoring import reference_contacts


def audit():
    cache = {}
    initial = {}
    for search in LocalSearch:
        for name, meta, _ in cases(search):
            path = default_output(search) / f"{name}.json.gz"
            with gzip.open(path, "rt", encoding="utf-8") as f:
                rec = json.load(f)
            hp, dim = meta["sequence"], meta["dimension"]
            key = (dim, hp, meta["seed"])
            hist, events = rec["history"], rec["improvements"]
            initial_state = rec["initial_sha256"], hist[0]["before"]
            if (rec["conditions"] != meta or initial.setdefault(key, initial_state) != initial_state
                    or len(hist) < 201 or hist[-1]["seconds"] < meta["comparison_seconds"]):
                raise ValueError(path)
            for event in events:
                value = reference_contacts(np.array(event["points"]), hp, dim)
                if value != event["contacts"]:
                    raise ValueError(path)
            gen = max((x for x in events if x["generation"] <= 200), key=lambda x: x["contacts"])
            timed = max((x for x in events if x["seconds"] <= meta["comparison_seconds"]),
                        key=lambda x: x["contacts"])
            if rec["comparison"] != dict(by_time=timed, by_generation=gen):
                raise ValueError(path)
            row = dict(name=name, search=search, mode=meta["mode"], target=meta["target"],
                       dimension=dim, length=len(hp), updates=len(events), seed=meta["seed"],
                       C_T=timed["contacts"], C_200=gen["contacts"], C_equal=None,
                       direct=None, one=None, two=None, tie=None)
            if meta["mode"] != "darwin":
                if hist[-1]["evaluations"] < 218900:
                    raise ValueError("Insufficient evaluation history")
                row["C_equal"] = max(e["contacts"] for e in events if e["evaluations"] <= 218900)
            if search == "first-improvement" and meta["mode"] != "darwin":
                model = HP2D if dim == 2 else HP3D
                fold = model(gen["points"], None, hp)
                # Python版で改めて全指定を検査。保存された最初の最高点の構造を対象にする。
                row["direct"] = can_improve(fold)
                if gen["contacts"] < meta["target"]:
                    row["one"] = can_improve(fold, short_segments, 1)
                    row["two"] = can_improve(fold, short_segments, 2)
                    if (dim, hp) not in cache:
                        cache[dim, hp] = Workspace(hp, dim, True)
                    work = cache[dim, hp]
                    c = gen["contacts"]
                    row["tie"] = any(not np.array_equal(mid.array, fold.array)
                                     and work.contacts(mid.array) == c
                                     and work.improve(mid.array, c)[1] > c
                                     for mid in pivot_neighbors(fold))
            yield row


def report(rows):
    print(len(rows), "runs", sum(x["updates"] for x in rows), "rescored updates")
    for mode in ("baldwin", "lamarck"):
        a, b = [{r["name"]: r for r in rows if r["search"] == method and r["mode"] == mode}
                for method in LocalSearch]
        if set(a) != set(b):
            raise ValueError("Unpaired trials")
        for field in ("C_T", "C_200", "C_equal"):
            delta = [b[k][field] - a[k][field] for k in a]
            print(mode, field, sum(x > 0 for x in delta), delta.count(0), sum(x < 0 for x in delta))
        if any(r["direct"] for r in b.values()):
            raise ValueError("Improvement found by single pivot")
        misses = defaultdict(list)
        for row in b.values():
            if row["C_200"] < row["target"]:
                misses[row["dimension"], row["length"]].append(row)
        for group, items in misses.items():
            print(mode, group, len(items), *(sum(x[f] for x in items) for f in ("one", "two", "tie")))


def reflection_test():
    """入力のx座標だけを反転し、固定順の最初改善法による到達値の差を数える。"""
    for dim in (2, 3):
        for n in (20, 36, 48):
            differences = []
            for seed in range(3):
                originals = initial_population(SEQUENCES[n], dim, 100, seed)
                mirrors = [p.copy() for p in originals]
                for fold in mirrors:
                    fold.array[:, 0] *= -1
                rows = []
                for pop in (originals, mirrors):
                    ga = GeneticAlgorithm(pop, seed=seed, mode="lamarck", max_generations=0,
                                          local_search="first-improvement")
                    ga.run_algorithm()
                    rows.append(ga.history[0])
                if rows[0]["before"] != rows[1]["before"]:
                    raise ValueError("Reflection changed initial scores")
                differences.extend(y-x for x, y in zip(rows[0]["after"], rows[1]["after"]))
            print("mirror", dim, n, sum(x > 0 for x in differences),
                  differences.count(0), sum(x < 0 for x in differences))


if __name__ == "__main__":
    results = list(audit())
    report(results)
    with Path("output/pr2_review.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    reflection_test()
