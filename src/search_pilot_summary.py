"""最初改善法と従来法の予備実験を、同じ世代・時間・採点回数で比較する。"""

import argparse
import csv
import json
from math import ceil, dist, floor
from pathlib import Path
from statistics import median

from scripts.audit_hp_neighborhood import can_improve
from .experiment import BUDGETS
from .hp_ga import HP2D, HP3D, LocalSearch, Mode
from .pilot_summary import TARGETS
from .search_pilot import OUTPUT, cases


def validate(record, dim, hp, settings):
    history, updates = record["history"], record["improvements"]
    assert record["settings"] == settings
    assert (record["dimension"], record["sequence"], record["size"]) == (dim, hp, 100)
    assert len(history) == 201 and updates
    fixed = settings["local_search"] == LocalSearch.FIXED
    # 最初改善法は、各個体について最後に全指定を一巡する。
    sweep = (len(hp) - 2) * (3 if dim == 2 else 9)
    prev_s = prev_e = 0
    for g, row in enumerate(history):
        assert row["generation"] == g and row["seconds"] >= prev_s
        assert len(row["before"]) == len(row["after"]) == 100
        assert all(a <= b for a, b in zip(row["before"], row["after"]))
        assert row["best_contacts"] == max(row["after"])
        if g:
            assert row["after"][0] == history[g-1]["best_contacts"]
        n = 99 if g else 100
        delta = row["evaluations"] - prev_e
        if fixed:
            assert delta == n * (1 + settings["local_steps"])
        else:
            assert delta >= n * (1 + sweep)
        prev_s, prev_e = row["seconds"], row["evaluations"]
    last = -1
    for u in updates:
        points, g = u["points"], u["generation"]
        assert len(points) == len(hp) == len(set(map(tuple, points)))
        assert all(len(p) == dim and all(type(x) is int for x in p) for p in points)
        assert all(dist(a, b) == 1 for a, b in zip(points, points[1:]))
        contacts = sum(hp[i] == hp[j] == "H" and dist(points[i], points[j]) == 1
                       for i in range(len(hp)) for j in range(i+2, len(hp)))
        assert last < contacts == u["contacts"]
        assert (history[g-1]["seconds"] if g else 0) <= u["seconds"] <= history[g]["seconds"]
        assert (history[g-1]["evaluations"] if g else 0) < u["evaluations"] <= history[g]["evaluations"]
        last = contacts
    assert last == history[-1]["best_contacts"]
    if not fixed:
        model = HP2D if dim == 2 else HP3D
        assert not can_improve(model(updates[-1]["points"], None, hp))


def summarize(folder, baseline=None):
    groups, initial, learned = {}, {}, {}
    for name, dim, hp, settings in cases():
        record = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
        validate(record, dim, hp, settings)
        seed, mode = settings["seed"], settings["mode"]
        group = dim, len(hp)
        pair = (*group, seed)
        first = record["history"][0]
        fingerprint = record["initial_sha256"], first["before"]
        assert initial.setdefault(pair, fingerprint) == fingerprint
        if mode != Mode.DARWIN:
            key = (*pair, settings["local_search"])
            assert learned.setdefault(key, first["after"]) == first["after"]
        if baseline and settings["local_search"] == LocalSearch.FIXED:
            path = baseline / f"{dim}d_{len(hp)}_{seed}_{mode}_{settings['local_steps']}.json"
            old = json.loads(path.read_text(encoding="utf-8"))
            for a, b in zip(record["history"], old["history"], strict=True):
                assert all(a[k] == b[k] for k in ("before", "after", "evaluations"))
        groups.setdefault(group, []).append(record)
    for key, group in groups.items():
        assert len(group) == 15
        # 従来法と最初改善法の全12試行が実測できた時間にそろえる。
        times = [r["history"][-1]["seconds"] for r in group if r["settings"]["mode"] != Mode.DARWIN]
        common = floor(min(times) * 100) / 100
        new = [r for r in group if r["settings"]["mode"] == Mode.DARWIN or
               r["settings"]["local_search"] == LocalSearch.FIRST_IMPROVEMENT]
        budget = ceil(max(median(r["history"][-1]["seconds"] for r in new
                                 if r["settings"]["mode"] == mode) for mode in Mode))
        for r in group:
            p, h, u = r["settings"], r["history"], r["improvements"]
            control = p["mode"] == Mode.DARWIN
            target = TARGETS[key]
            yield dict(
                dimension=key[0], length=key[1], mode=p["mode"], seed=p["seed"],
                search="none" if control else p["local_search"], target=target,
                contacts_0=h[0]["best_contacts"], contacts_200=h[-1]["best_contacts"],
                seconds_50=h[50]["seconds"], seconds_100=h[100]["seconds"],
                seconds_200=h[-1]["seconds"], cpu_s=r["cpu_s"], evaluations=h[-1]["evaluations"],
                common_s=None if control else common,
                contacts_common=None if control else max(x["contacts"] for x in u if x["seconds"] <= common),
                contacts_218900=None if control else max(x["contacts"] for x in u if x["evaluations"] <= 218900),
                best_generation=u[-1]["generation"], best_s=u[-1]["seconds"],
                first80_s=next((x["seconds"] for x in u if x["contacts"] >= ceil(0.8*target)), None),
                first100_s=next((x["seconds"] for x in u if x["contacts"] >= target), None),
                old_T=BUDGETS[key], new_T=budget, updates=len(u),
            )


def estimate_hours(rows, seconds_key="seconds_200", budget="old_T"):
    """3シードの実測値を30シードに外挿し、各試行で世代数と時間の両方を満たす。"""
    return sum(max(r[seconds_key], r[budget] if budget else 0) for r in rows) * 10 / 3600


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OUTPUT)
    parser.add_argument("--baseline", type=Path, help="以前の予備実験のJSONを照合する場合に指定")
    parser.add_argument("--csv", type=Path, default=Path("output/search_pilot_runs.csv"))
    args = parser.parse_args()
    rows = list(summarize(args.input, args.baseline))
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} runs, {sum(r['updates'] for r in rows)} improvements verified")
    new = [r for r in rows if r["search"] != LocalSearch.FIXED]
    for key in (*TARGETS, None):
        selected = [r for r in new if key is None or (r["dimension"], r["length"]) == key]
        print(key or "All", "hours (200 generations / old T / new T):",
              *(f"{estimate_hours(selected, budget=b):.2f}" for b in (None, "old_T", "new_T")))
    for g in (50, 100):
        print(f"{g} generations and old T: {estimate_hours(new, f'seconds_{g}'):.2f} h")
