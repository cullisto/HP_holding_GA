"""25残基6配列の到達率、最適構造数、目標との差を集計する。"""

import json
import statistics as st
from collections import Counter
from itertools import permutations

import numpy as np

from scripts.diversity_pilot import CASES_25, MAIN_SEEDS, METHODS, ROOT
from scripts.enumerate_short_hp import normalized
from scripts.summarize_diversity import read_trials
from src.hp_ga import HP2D, pivot_neighbors


def ranks(values):
    """同順位には平均順位を割り当てる。"""
    ordered = sorted(values)
    return [ordered.index(x) + (ordered.count(x) + 1) / 2 for x in values]


def spearman(x, y):
    if len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return st.correlation(ranks(x), ranks(y))


def sensitivity(x, y):
    rho = spearman(x, y)
    if rho is None:
        return dict(rho=None)
    drop = [spearman(x[:i] + x[i+1:], y[:i] + y[i+1:]) for i in range(len(y))]
    null = [spearman(x, list(order)) for order in permutations(y)]
    tail = sum(abs(r) >= abs(rho) - 1e-12 for r in null)
    return dict(rho=rho, drop=drop, tail=tail, permutations=len(null))


def check_record(row, optima):
    """世代末の記録と最良値更新を突き合わせ、到達時の構造を厳密解と照合する。"""
    name, seed = row["name"], row["seed"]
    path = ROOT / f"{name}_{seed}_{row['mode']}_{row['local_search']}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    h, events, meta = data["history"], data["improvements"], data["meta"]
    if len(h) != 201 or any(str(v if v is not None else "") != row[k] for k, v in meta.items()):
        raise ValueError(path)
    target = int(row["target"])
    score, j, evaluations = -1, 0, 0
    for i, item in enumerate(h):
        while j < len(events) and events[j]["generation"] == i:
            event = events[j]
            if not (score < event["contacts"] <= target
                    and evaluations < event["evaluations"] <= item["evaluations"]):
                raise ValueError(path)
            score, evaluations = event["contacts"], event["evaluations"]
            j += 1
        if (item["generation"] != i or item["best_contacts"] != score or
                max(item["after"]) != score or len(item["after"]) != 100):
            raise ValueError(path)
        evaluations = item["evaluations"]
    if (j != len(events) or score != int(row["contacts"]) or
            evaluations != int(row["evaluations"]) or
            str(events[-1]["generation"] if score == target else "") != row["first_target"]):
        raise ValueError(path)
    found = None
    if score == target:
        found = normalized(events[-1]["points"])
        if found not in optima:
            raise ValueError(path)
    reachable = False
    if score == target - 1:
        fold = HP2D(events[-1]["points"], None, row["sequence"])
        reachable = any(p.get_contacts() == target for p in pivot_neighbors(fold))
        if reachable and row["local_search"] == "first-improvement":
            raise ValueError(f"Local improvement still possible: {path}")
    return found, j, reachable


def analyze():
    groups = read_trials(["main25.csv"], CASES_25, MAIN_SEEDS)
    exact = json.loads((ROOT / "optima25.json").read_text(encoding="utf-8"))
    results = {}
    if (len(CASES_25), len(METHODS), len(MAIN_SEEDS)) != (6, 5, 30):
        raise ValueError("Expected six sequences, five methods and thirty seeds")
    hits = np.zeros((6, 5, 30), dtype=int)
    updates = 0
    for i, (name, _, hp, target) in enumerate(CASES_25):
        ex = exact[name]
        optima = {normalized(p) for p in ex["examples"]}
        if (ex["sequence"], ex["best"], ex["optimal"]) != (hp, target, len(optima)):
            raise ValueError(name)
        found = Counter()
        methods = []
        for j, method in enumerate(METHODS):
            rows = sorted(groups[name, method], key=lambda r: int(r["seed"]))
            gaps = [int(r["gap"]) for r in rows]
            times = [int(r["first_target"]) for r in rows if r["first_target"]]
            direct = 0
            for k, r in enumerate(rows):
                fold, count, reachable = check_record(r, optima)
                updates += count
                direct += int(reachable)
                if fold is not None:
                    hits[i, j, k] = 1
                    found[fold] += 1
            methods.append(dict(hits=len(times), gap=st.median(gaps), gap1=gaps.count(1), direct=direct,
                                mean_gap=st.mean(gaps), evaluations=st.median(
                                    int(r["evaluations"]) for r in rows),
                                cumulative=[sum(t <= g for t in times) for g in (0, 50, 100, 200)]))
        results[name] = dict(optimal=len(optima), target=target, near=ex["near"],
                             direct=ex["predecessors"][target-1], coverage=len(found),
                             frequencies=sorted(found.values(), reverse=True),
                             hits=sum(found.values()), methods=methods)
        print(name, results[name]["hits"], [m["hits"] for m in methods], flush=True)
    counts = [v["optimal"] for v in results.values()]
    low = np.array(counts) == 2
    if low.sum() != 3 or min(np.array(counts)[~low]) != 20:
        raise ValueError("Unexpected split of observed optimal counts")
    # 1シード分の全配列・手法をまとめて再標本化。配列を固定した反復の不確かさを測る。
    draws = np.random.default_rng(25).integers(0, len(MAIN_SEEDS), size=(10000, len(MAIN_SEEDS)))
    comparisons = []
    for j in range(len(METHODS) + 1):
        s = hits[:, j, :] if j < len(METHODS) else hits.sum(axis=1)
        scale = 1 if j < len(METHODS) else len(METHODS)
        delta = (s[~low].mean(axis=0) - s[low].mean(axis=0)) / scale
        ci = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
        comparisons.append(dict(small=int(s[low].sum()), large=int(s[~low].sum()),
                                delta=float(delta.mean()), interval=ci.tolist(),
                                **sensitivity(counts, s.sum(axis=1).tolist())))
    print("comparisons", comparisons, flush=True)
    return dict(results=results, comparisons=comparisons, updates=updates, methods=METHODS)


if __name__ == "__main__":
    summary = analyze()
    (ROOT / "summary25.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
