"""予備実験の記録と構造を検査し、試行別の指標を CSV に出力する。"""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

from .hp_ga import Mode
from .main import SEQUENCES


TARGETS = {(2, 20): 9, (2, 36): 14, (2, 48): 23,
           (3, 20): 11, (3, 36): 18, (3, 48): 31}


def validate(record, dimension, length, seed, mode, steps):
    hp = SEQUENCES[length]
    history = record["history"]
    updates = record["improvements"]
    assert (record["sequence"], record["dimension"], record["seed"]) == (hp, dimension, seed)
    assert (record["mode"], record["local_steps"]) == (mode, steps)
    assert (record["size"], record["max_generations"], len(history)) == (100, 200, 201)
    assert (record["crossover_probability"], record["mutation_probability"]) == (0.8, 0.2)
    for g, row in enumerate(history):
        assert row["generation"] == g and row["evaluations"] == (100 + 99*g) * (1 + steps)
        assert len(row["before"]) == len(row["after"]) == 100
        assert all(a <= b for a, b in zip(row["before"], row["after"]))
        assert max(row["after"]) == row["best_contacts"]
        if g:
            assert row["seconds"] >= history[g-1]["seconds"]
            assert row["after"][0] == history[g-1]["best_contacts"]

    # 格子の整数座標では、ユークリッド距離が1の対もマンハッタン距離が1になる。
    previous = -1
    for update in updates:
        points = update["points"]
        assert len(points) == len(set(map(tuple, points))) == length
        assert all(len(p) == dimension and all(isinstance(x, int) for x in p) for p in points)
        assert all(math.dist(a, b) == 1 for a, b in zip(points, points[1:]))
        score = sum(hp[i] == hp[j] == "H" and math.dist(points[i], points[j]) == 1
                    for i in range(length) for j in range(i + 2, length))
        assert previous < score == update["contacts"]
        previous = score
        g = update["generation"]
        assert (history[g-1]["seconds"] if g else 0) <= update["seconds"] <= history[g]["seconds"]
    assert previous == history[-1]["best_contacts"]


def summarize(folder, local_steps):
    for (dimension, length), target in TARGETS.items():
        records = []
        for mode in Mode:
            steps = 0 if mode == Mode.DARWIN else local_steps
            for seed in range(3):
                path = folder / f"{dimension}d_{length}_{seed}_{mode}_{steps}.json"
                record = json.loads(path.read_text(encoding="utf-8"))
                validate(record, dimension, length, seed, mode, steps)
                records.append(record)
        for seed in range(3):
            assert len({tuple(r["history"][0]["before"]) for r in records if r["seed"] == seed}) == 1
        # 同時間比較を全試行の実測範囲内に収める。時間切れ後の改善を含めない。
        common = math.floor(min(r["history"][-1]["seconds"] for r in records) * 100) / 100
        budget = math.ceil(max(median(r["history"][-1]["seconds"] for r in records
                                      if r["mode"] == mode) for mode in Mode))
        for r in records:
            h, u = r["history"], r["improvements"]
            partial = math.ceil(0.8 * target)
            first = next((x for x in u if x["contacts"] >= partial), {})
            full = next((x for x in u if x["contacts"] >= target), {})
            yield dict(
                dimension=dimension, length=length, mode=r["mode"], seed=r["seed"],
                local_steps=r["local_steps"], target=target, target80=partial,
                common_s=common, contacts_at_common=max(x["contacts"] for x in u if x["seconds"] <= common),
                contacts_0=h[0]["best_contacts"], contacts_50=h[50]["best_contacts"],
                contacts_100=h[100]["best_contacts"], contacts_200=h[-1]["best_contacts"],
                best_generation=u[-1]["generation"], best_s=u[-1]["seconds"],
                first80_generation=first.get("generation"), first80_s=first.get("seconds"),
                first100_generation=full.get("generation"), first100_s=full.get("seconds"),
                seconds_200=h[-1]["seconds"], evaluations=h[-1]["evaluations"],
                updates=len(u), proposed_s=budget,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("output/pilot"))
    parser.add_argument("--local-steps", type=int, default=10)
    parser.add_argument("--csv", type=Path, default=Path("output/pilot_runs.csv"))
    args = parser.parse_args()
    rows = list(summarize(args.input, args.local_steps))
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} runs, {sum(r['updates'] for r in rows)} improvements verified.")
