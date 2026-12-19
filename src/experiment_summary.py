"""手順4。全試行の整合性を確認し、比較点ごとの指標を集計する。"""

import argparse
import csv
from math import ceil, dist
from pathlib import Path

from .experiment import cases, default_output, read_record
from .experiment_plots import write_plots
from .hp_ga import Backend, LocalSearch, Mode


def check(record):
    """独立に再採点し、世代と時間のカットオフを別々に検査する。"""
    params = record["conditions"]
    hp = params["sequence"]
    limit = params["comparison_seconds"]
    gmax = params["max_generations"]
    history = record["history"]
    updates = record["improvements"]
    if len(history) > gmax + 1 and history[-2]["seconds"] >= limit:
        raise ValueError("Run continued after both cutoffs")

    last_time, last_score, last_eval = -1, -1, 0
    for u in updates:
        points = u["points"]
        if not (len(points) == len(hp) == len(set(map(tuple, points)))
                and all(len(p) == params["dimension"] and all(type(x) is int for x in p)
                        for p in points)
                and all(dist(p, q) == 1 for p, q in zip(points, points[1:]))):
            raise ValueError("Invalid structure")
        score = sum(hp[i] == hp[j] == "H" and dist(points[i], points[j]) == 1
                    for i in range(len(hp)) for j in range(i+2, len(hp)))
        if not last_score < score == u["contacts"]:
            raise ValueError("Incorrect H-H contact count or update order")
        g = u["generation"]
        if not (0 <= g < len(history) and last_time <= u["seconds"]
                and last_eval < u["evaluations"]
                and (history[g-1]["seconds"] if g else 0) <= u["seconds"] <= history[g]["seconds"]
                and (history[g-1]["evaluations"] if g else 0) < u["evaluations"] <= history[g]["evaluations"]):
            raise ValueError("Inconsistent improvement record")
        last_time, last_score, last_eval = u["seconds"], score, u["evaluations"]

    size = params["size"]
    index = 0
    for g, row in enumerate(history):
        while index + 1 < len(updates) and updates[index + 1]["generation"] <= g:
            index += 1
        count = size - int(g > 0)
        delta = row["evaluations"] - (history[g-1]["evaluations"] if g else 0)
        if params["mode"] == Mode.DARWIN:
            valid_count = delta == count
        elif params.get("local_search") == LocalSearch.FIRST_IMPROVEMENT:
            # すべての個体で、改善なしの最後の一巡を必ず行う。
            sweep = (len(hp) - 2) * (3 if params["dimension"] == 2 else 9)
            valid_count = delta >= count * (1 + sweep)
        else:
            valid_count = delta == count * (1 + params["local_steps"])
        if not (row["generation"] == g and valid_count
                and len(row["before"]) == len(row["after"]) == size
                and max(row["after"]) == row["best_contacts"] == updates[index]["contacts"]
                and (not g or (row["seconds"] >= history[g-1]["seconds"]
                               and row["after"][0] == history[g-1]["best_contacts"]))):
            raise ValueError(f"Invalid generation history at {g}")
    for key, field, cutoff in [("by_time", "seconds", limit), ("by_generation", "generation", gmax)]:
        best = max((u for u in updates if u[field] <= cutoff), key=lambda x: x["contacts"])
        if best != record["comparison"][key]:
            raise ValueError(f"Inconsistent result at {field} cutoff")


def metrics(record):
    p = record["conditions"]
    h = record["history"]
    target = p["target"]
    t, g = p["comparison_seconds"], p["max_generations"]
    result = dict(dimension=p["dimension"], length=len(p["sequence"]), seed=p["seed"],
                  mode=p["mode"], position=p["position"], target=target, target80=ceil(0.8*target),
                  T=t, seconds_200=h[g]["seconds"], final_generation=h[-1]["generation"],
                  total_s=h[-1]["seconds"], evaluations=h[-1]["evaluations"],
                  updates=len(record["improvements"]))
    result["max_generation_s"] = max(h[0]["seconds"], max(
        b["seconds"] - a["seconds"] for a, b in zip(h, h[1:])))
    # 「発見した構造」と「遺伝する構造」を区別する。
    # 第1世代以降の先頭は再評価されないエリートなので改善数には含めない。
    gains = []
    total_before = 0
    for row in h[:g+1]:
        start = 1 if row["generation"] else 0
        total_before += sum(row["before"][start:])
        gains.extend(a-b for b, a in zip(row["before"][start:], row["after"][start:]))
    if len(gains) != 19900 or min(gains) < 0:
        raise ValueError("Incorrect number or sign of individual gains")
    result["improved_individuals_200"] = sum(gain > 0 for gain in gains)
    result["total_gain_200"] = sum(gains)
    result["mean_before_200"] = total_before / len(gains)
    result["mean_after_200"] = (total_before + sum(gains)) / len(gains)
    result["best_before_200"] = max(max(row["before"]) for row in h[:g+1])
    result["elite_before_200"] = h[g]["before"][0]
    result["elite_after_200"] = h[g]["after"][0]
    for suffix, field, cutoff, key in [("T", "seconds", t, "by_time"),
                                        ("200", "generation", g, "by_generation")]:
        best = record["comparison"][key]
        result[f"contacts_{suffix}"] = best["contacts"]
        result[f"gap_{suffix}"] = target - best["contacts"]
        result[f"best_{suffix}"] = best[field]
        for pct, goal in [(80, result["target80"]), (100, target)]:
            result[f"first{pct}_{suffix}"] = next(
                (u[field] for u in record["improvements"]
                 if u[field] <= cutoff and u["contacts"] >= goal), None)
    return result


def collect(folder, search=LocalSearch.FIXED, backend=Backend.NUMBA):
    rows, curves, fingerprints = [], {}, {}
    learned_scores = {}
    for name, conditions, _ in cases(search, backend):
        record = read_record(folder / f"{name}.json.gz", conditions)
        try:
            check(record)
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
        row = metrics(record)
        if backend != Backend.REFERENCE or search == LocalSearch.FIRST_IMPROVEMENT:
            sessions = record.get("sessions", [dict(environment=record["environment"])])
            row.update(backend=backend, local_search="none" if row["mode"] == Mode.DARWIN else search,
                       initial_sha256=record["initial_sha256"], start=record["start"],
                       generations_T=sum(h["seconds"] <= conditions["comparison_seconds"]
                                         for h in record["history"])-1,
                       evaluations_200=record["history"][conditions["max_generations"]]["evaluations"],
                       resumes=len(sessions)-1,
                       cpu=record["environment"]["processor"],
                       environment_changed=any(s["environment"] != record["environment"] for s in sessions))
        group = row["dimension"], row["length"], row["seed"]
        fingerprint = record["initial_sha256"], record["history"][0]["before"]
        if fingerprints.setdefault(group, fingerprint) != fingerprint:
            raise ValueError(f"Different initial populations in {group}")
        if conditions["mode"] != Mode.DARWIN:
            after = record["history"][0]["after"]
            if learned_scores.setdefault(group, after) != after:
                raise ValueError(f"Different generation-zero learning in {group}")
        rows.append(row)
        curves[(*group, row["mode"])] = record["improvements"]
    if len(rows) != 540 or len(curves) != 540 or len(fingerprints) != 180:
        raise ValueError("Incomplete or duplicated runs")
    return rows, curves


def summarize(folder, output, search, backend):
    results, improvements = collect(folder, search, backend)
    output.mkdir(exist_ok=True, parents=True)
    with (output / "experiment_runs.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    budgets = {(r["dimension"], r["length"]): r["T"] for r in results}
    write_plots(output, improvements, budgets)
    print(f"{len(results)} runs, {sum(r['updates'] for r in results)} updates verified", flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-search", choices=list(LocalSearch), default=LocalSearch.FIXED)
    parser.add_argument("--backend", choices=list(Backend), default=Backend.NUMBA)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    default = default_output(args.local_search, args.backend)
    args.output = args.output or default.parent
    summarize(args.input or default, args.output, args.local_search, args.backend)
