"""高速化前の予備実験と、同じ初期集団で200世代分の探索履歴を照合する。"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .hp_ga import Backend, GeneticAlgorithm, initial_population
from .search_pilot import OUTPUT, cases


def without_times(rows):
    return [{k: v for k, v in row.items() if k != "seconds"} for row in rows]


def verify(baseline, backend):
    for index, (name, dim, hp, settings) in enumerate(cases(), 1):
        old = json.loads((baseline / f"{name}.json").read_text(encoding="utf-8"))
        pop = initial_population(hp, dim, 100, settings["seed"])
        digest = hashlib.sha256(np.stack([p.array for p in pop]).tobytes()).hexdigest()
        if (old["settings"] != settings or old["sequence"] != hp or old["dimension"] != dim
                or old["size"] != len(pop) or old["initial_sha256"] != digest):
            raise ValueError(f"{name}: initial conditions differ")
        ga = GeneticAlgorithm(pop, backend=backend, **settings)
        if backend == Backend.NUMBA and ga.workspace is None:
            raise ValueError(f"{name}: JIT unavailable")
        ga.run_algorithm()
        for field, actual in [("history", ga.history), ("improvements", ga.improvements)]:
            if without_times(old[field]) != without_times(actual):
                raise ValueError(f"{name}: {field} differs")
        elapsed = ga.history[-1]["seconds"]
        print(f"{index}/90 {name} OK {elapsed:.3f}s", flush=True)
        yield dict(name=name, dimension=dim, length=len(hp), seed=settings["seed"],
                   mode=settings["mode"], search=settings["local_search"], backend=backend,
                   contacts=ga.best_contacts, evaluations=ga.evaluations,
                   updates=len(ga.improvements), old_s=old["history"][-1]["seconds"],
                   new_s=elapsed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=OUTPUT)
    parser.add_argument("--backend", choices=list(Backend), default=Backend.NUMBA)
    args = parser.parse_args()
    rows = list(verify(args.baseline, args.backend))
    path = Path("output/speed_check") / f"verified_{args.backend}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} runs, {sum(r['updates'] for r in rows)} updates verified. {path}")
