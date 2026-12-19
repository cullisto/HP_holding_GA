"""PR #2 のGAを変更せずに多配列で比較する。固定世代のみを対象とする。"""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from src.hp_ga import GeneticAlgorithm, initial_population
from src.hp_scoring import reference_contacts


# ID, 次元, HP配列, 目標接触数。原典と入力訂正は docs/hp_diversity.md 参照。
CASES = [
    ("sq18A", 2, "PHPPHPHHHPHHPHHHHH", 9),
    ("sq18B", 2, "HPHPHHHPPPHHHHPPHH", 8),
    ("sq20A", 2, "HPHPPHHPHPPHPHHPPHPH", 9),
    ("sq20B", 2, "HHHPPHPHPHPPHPHPHPPH", 10),
    ("sq24", 2, "HHPPHPPHPPHPPHPPHPPHPPHH", 9),
    ("sq25", 2, "PPHPPHHPPPPHHPPPPHHPPPPHH", 8),
    ("sq36", 2, "PPPHHPPHHPPPPPHHHHHHHPPHHPPPPHHPPHPP", 14),
    ("sq48", 2, "PPHPPHHPPHHPPPPPHHHHHHHHHHPPPPPPHHPPHHPPHPPHHHHH", 23),
    ("sq50", 2, "HHPHPHPHPHHHHPHPPPHPPPHPPPPHPPPHPPPHPHHHHPHPHPHPHH", 21),
    ("sq60", 2, "PPHHHPHHHHHHHHPPPHHHHHHHHHHPHPPPHHHHHHHHHHHHPPPPHHHHHHPHHPHP", 36),
    ("yue01", 3, "HPHHPPHHHHPHHHPPHHPPHPHHHPHPHHPPHHPPPHPPPPPPPPHH", 32),
    ("yue02", 3, "HHHHPHHPHHHHHPPHPPHHPPHPPPPPPHPPHPPPHPPHHPPHHHPH", 34),
    ("yue03", 3, "PHPHHPHHHHHHPPHPHPPHPHHPHPHPPPHPPHHPPHHPPHPHPPHP", 34),
    ("yue04", 3, "PHPHHPPHPHHHPPHHPHHPPPHHHHHPPHPHHPHPHPPPPHPPHPHP", 33),
    ("yue05", 3, "PPHPPPHPHHHHPPHHHHPHHPHHHPPHPHPHPPHPPPPPPHHPHHPH", 32),
    ("yue06", 3, "HHHPPPHHPHPHHPHHPHHPHPPPPPPPHPHPPHPPPHPPHHHHHHPH", 32),
    ("yue07", 3, "PHPPPPHPHHHPHPHHHHPHHPHHPPPHPHPPPHHHPPHHPPHHPPPH", 32),
    ("yue08", 3, "PHHPHHHPHHHHPPHHHPPPPPPHPHHPPHHPHPPPHHPHPHPHHPPP", 31),
    ("yue09", 3, "PHPHPPPPHPHPHPPHPHHHHHHPPHHHPHPPHPHHPPHPHHHPPPPH", 34),
    ("yue10", 3, "PHHPPPPPPHHPPPHHHPHPPHPHHPPHPPHPPHHPPHHHHHHHPPHH", 33),
]
EXTRA_25 = [
    ("sq25B", 2, "HHPHHPHPPHHPHPPHPPPHHPHPH", 10),
    ("sq25C", 2, "PHHHHPHHHPPPPPHHHPHHHPHHH", 11),
    ("sq25D", 2, "PHHHPPPHPPHHPHHPPPPPHPPHH", 9),
    ("sq25E", 2, "HPPHPHPHHHPPPPPHPHPHPHHPH", 10),
    ("sq25F", 2, "HPPPHPHPHPPHPPPHHHPPPHHPP", 7),
]
METHODS = [("darwin", "fixed"), ("baldwin", "fixed"), ("lamarck", "fixed"),
           ("baldwin", "first-improvement"), ("lamarck", "first-improvement")]
ROOT = Path("output/diversity")
SEEDS = (0, 1, 2)
CASES_25 = [c for c in CASES + EXTRA_25 if c[1] == 2 and len(c[2]) == 25]
MAIN_SEEDS = range(100, 130)


def validate_cases():
    catalog = CASES + EXTRA_25
    if len({c[0] for c in catalog}) != len(catalog):
        raise ValueError("Duplicate ID")
    seen = set()
    for name, dim, hp, target in catalog:
        n = 48 if dim == 3 else int(name[2:4])
        if len(hp) != n or set(hp) != {"H", "P"} or target <= 0:
            raise ValueError(name)
        if dim == 3 and hp.count("H") != 24:
            raise ValueError(name)
        key = dim, min(hp, hp[::-1])
        if key in seen:
            raise ValueError("Duplicate or reversed sequence")
        seen.add(key)


def run(job):
    (name, dim, hp, target), seed, (mode, search) = job
    path = ROOT / f"{name}_{seed}_{mode}_{search}.json"
    pop = initial_population(hp, dim, 100, seed)
    digest = hashlib.sha256(np.stack([x.array for x in pop]).tobytes()).hexdigest()
    meta = dict(name=name, dimension=dim, sequence=hp, target=target, seed=seed,
                mode=mode, local_search=search, size=100, backend="numba",
                max_generations=200, crossover_probability=0.8, mutation_probability=0.2,
                local_steps=10 if search == "fixed" and mode != "darwin" else
                (0 if mode == "darwin" else None), initial_sha256=digest)
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["meta"] != meta:
            raise ValueError(path)
    else:
        ga = GeneticAlgorithm(pop, seed=seed, mode=mode, local_search=search,
                              local_steps=meta["local_steps"], max_generations=200, backend="numba")
        if ga.workspace is None:
            raise ValueError("Numba unavailable")
        ga.run_algorithm()
        data = dict(meta=meta, improvements=ga.improvements, history=ga.history)
        temp = path.with_suffix(".partial")
        temp.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        temp.replace(path)
    h, events = data["history"], data["improvements"]
    if len(h) != 201 or h[-1]["best_contacts"] != events[-1]["contacts"]:
        raise ValueError(path)
    for event in events:
        if reference_contacts(np.array(event["points"]), hp, dim) != event["contacts"]:
            raise ValueError(path)
    best = events[-1]["contacts"]
    return dict(**meta, length=len(hp), h_count=hp.count("H"), hh=sum(
                a == b == "H" for a, b in zip(hp, hp[1:])),
                contacts=best, gap=target-best, generation=events[-1]["generation"],
                evaluations=h[-1]["evaluations"], initial=h[0]["best_contacts"],
                first_target=next((v["generation"] for v in events if v["contacts"]>=target), None))


def main(workers, short=False, extra25=False, main25=False):
    validate_cases()
    ROOT.mkdir(parents=True, exist_ok=True)
    cases, filename = CASES, "runs.csv"
    if short:
        cases, filename = [c for c in CASES if len(c[2]) <= 20], "short.csv"
    elif extra25:
        cases, filename = EXTRA_25, "extra25.csv"
    elif main25:
        cases, filename = CASES_25, "main25.csv"
    seeds = MAIN_SEEDS if short or main25 else SEEDS
    jobs = [(case, seed, method) for case in cases for seed in seeds for method in METHODS]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        rows = []
        for i, row in enumerate(executor.map(run, jobs), 1):
            rows.append(row)
            if i % 5 == 0:
                print(f"{i}/{len(jobs)} {row['name']} seed={row['seed']} verified", flush=True)
    starts = {}
    for r in rows:
        # 座標は配列の長さ・次元・シードで一致するが、配列自体の識別には使えない。
        key = r["dimension"], r["length"], r["seed"]
        if starts.setdefault(key, r["initial_sha256"]) != r["initial_sha256"]:
            raise ValueError(key)
    with (ROOT / filename).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--short", action="store_true", help="全列挙可能な4配列をシード100〜129で比較")
    group.add_argument("--extra25", action="store_true", help="長さ25の追加5配列を比較")
    group.add_argument("--main25", action="store_true", help="25残基6配列の本実験、シード100〜129")
    args = parser.parse_args()
    main(args.workers, args.short, args.extra25, args.main25)
