"""多配列の試行結果の整合性と、最適構造まであと一手の保存解を調べる。"""

import csv
import json
from collections import defaultdict

from scripts.diversity_pilot import CASES, EXTRA_25, METHODS, ROOT, SEEDS, validate_cases
from scripts.enumerate_short_hp import normalized, segment_predecessors


def read_trials(paths, cases, seeds):
    expected = {(name, seed, *method): (dim, hp, target)
                for name, dim, hp, target in cases for seed in seeds for method in METHODS}
    starts = {}
    groups = defaultdict(list)
    for filename in paths:
        with (ROOT / filename).open(encoding="utf-8", newline="") as file:
            for r in csv.DictReader(file):
                name, seed = r["name"], int(r["seed"])
                method = (r["mode"], r["local_search"])
                key = name, seed, *method
                dim, hp, target = expected.pop(key)  # 未定義・重複ならエラー
                if (dim, hp, target) != (int(r["dimension"]), r["sequence"], int(r["target"])):
                    raise ValueError(key)
                digest_key = dim, len(hp), seed
                if starts.setdefault(digest_key, r["initial_sha256"]) != r["initial_sha256"]:
                    raise ValueError(key)
                score = int(r["contacts"])
                if target - score != int(r["gap"]) or (score >= target) != bool(r["first_target"]):
                    raise ValueError(key)
                groups[name, method].append(r)
    if expected:
        raise ValueError(f"Missing trials: {len(expected)}")
    return groups


def summarize(groups, cases):
    print("Order", METHODS)
    for name, _, _, target in cases:
        scores = [[int(r["contacts"]) for r in groups[name, m]] for m in METHODS]
        best = list(map(max, scores))
        print(name, "target", target, "best", best, "gap", target - max(best),
              "hits", [s.count(target) for s in scores])


def saved_neighbors(groups):
    exact = json.loads((ROOT / "exact.json").read_text(encoding="utf-8"))
    for name, result in exact.items():
        states = list(segment_predecessors(result))
        if [len(s) for s in states] != result["segment_counts"]:
            raise ValueError(name)
        for method in METHODS:
            if method[1] != "first-improvement":
                continue
            near = []
            for r in groups[name, method]:
                if int(r["gap"]) != 1:
                    continue
                path = ROOT / f"{name}_{r['seed']}_{method[0]}_{method[1]}.json"
                data = json.loads(path.read_text(encoding="utf-8"))
                event = data["improvements"][-1]
                if data["meta"]["sequence"] != result["sequence"] or event["contacts"] != result["best"] - 1:
                    raise ValueError(path)
                near.append(normalized(event["points"]))
            print(name, method[0], "gap=1", len(near), "distinct", len(set(near)),
                  "movable k=1..4", [sum(p in s for p in near) for s in states],
                  "union", sum(any(p in s for s in states) for p in near))


if __name__ == "__main__":
    validate_cases()
    catalog = CASES + EXTRA_25
    short = [c for c in catalog if c[1] == 2 and len(c[2]) <= 20]
    summarize(read_trials(["runs.csv", "extra25.csv"], catalog, SEEDS), catalog)
    trials = read_trials(["short.csv"], short, range(100, 130))
    summarize(trials, short)
    saved_neighbors(trials)
