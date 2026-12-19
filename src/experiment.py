"""手順4。540試行を直列実行する。シード範囲の指定と世代末からの再開に対応。"""

import argparse
import gzip
import hashlib
import json
import platform
from datetime import datetime
from pathlib import Path

import numpy as np

from .hp_ga import Backend, GeneticAlgorithm, LocalSearch, Mode, initial_population
from .main import SEQUENCES
from .pilot_summary import TARGETS


BUDGETS = {(2, 20): 16, (2, 36): 22, (2, 48): 33,
           (3, 20): 21, (3, 36): 33, (3, 48): 48}
# 高速化後の予備90試行で、新旧5手法の200世代の中央値の最大を切り上げた。
NUMBA_BUDGETS = {(2, 20): 2, (2, 36): 2, (2, 48): 4,
                 (3, 20): 3, (3, 36): 8, (3, 48): 18}
SEEDS = range(100, 130)
OUTPUT = Path("output/experiment")


def default_output(search, backend=Backend.NUMBA):
    if backend != Backend.REFERENCE:
        return Path("output") / backend / search / "experiment"
    return OUTPUT if search == LocalSearch.FIXED else Path("output/first-improvement/experiment")


def cases(search=LocalSearch.FIXED, backend=Backend.NUMBA):
    search = LocalSearch(search)
    budgets = NUMBA_BUDGETS if backend == Backend.NUMBA else BUDGETS
    modes = list(Mode)
    for seed in SEEDS:
        offset = (seed - SEEDS.start) % len(modes)
        for (dim, length), seconds in budgets.items():
            for position, mode in enumerate(modes[offset:] + modes[:offset], 1):
                settings = dict(mode=mode, seed=seed, comparison_seconds=seconds,
                                max_generations=200, mutation_probability=0.2,
                                crossover_probability=0.8,
                                local_steps=0 if mode == Mode.DARWIN else 10)
                # 旧方式の保存済み540試行と条件の表現をそろえる。
                if search == LocalSearch.FIRST_IMPROVEMENT:
                    settings.update(local_search=search, local_steps=None)
                if backend != Backend.REFERENCE:
                    settings["backend"] = Backend(backend)
                metadata = dict(dimension=dim, sequence=SEQUENCES[length], size=100,
                                position=position, target=TARGETS[dim, length], **settings)
                settings["backend"] = Backend(backend)
                yield f"{dim}d_{length}_{seed}_{mode}", metadata, settings


def read_record(path, expected):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        record = json.load(file)
    if record["conditions"] != expected:
        raise ValueError(f"Settings mismatch: {path}")
    history = record["history"]
    if len(history) <= expected["max_generations"] or history[-1]["seconds"] < expected["comparison_seconds"]:
        raise ValueError(f"Incomplete run: {path}")
    return record


def save_record(path, record):
    temp = path.with_suffix(".partial")
    with gzip.open(temp, "wt", encoding="utf-8", compresslevel=1) as file:
        json.dump(record, file, separators=(",", ":"))
    temp.replace(path)


def run(folder=None, *, search=LocalSearch.FIXED, backend=Backend.NUMBA, first_seed=100, last_seed=129,
        checkpoint_seconds=0):
    if first_seed not in SEEDS or last_seed not in SEEDS or first_seed > last_seed:
        raise ValueError("Use 100 <= first_seed <= last_seed <= 129")
    if checkpoint_seconds < 0:
        raise ValueError("Checkpoint interval must be nonnegative")
    if search == "both":
        # 同じシードの2方式を続けて実行し、先に実行する方式を交互に変える。
        for seed in range(first_seed, last_seed+1):
            order = list(LocalSearch)
            if (seed-SEEDS.start) % 2:
                order.reverse()
            for method in order:
                print(f"seed={seed} search={method}", flush=True)
                dest = Path(folder) / method / "experiment" if folder is not None else None
                run(dest, search=method, backend=backend, first_seed=seed, last_seed=seed,
                    checkpoint_seconds=checkpoint_seconds)
        return
    folder = default_output(search, backend) if folder is None else Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    environment = dict(python=platform.python_version(), numpy=np.__version__,
                       os=platform.platform(), processor=platform.processor())
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        environment["processor"] = next(
            (line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines()
             if line.startswith("model name")), environment["processor"])
    if backend == Backend.NUMBA:
        import numba
        environment["numba"] = numba.__version__
    selected = [case for case in cases(search, backend) if first_seed <= case[1]["seed"] <= last_seed]
    skipped = 0
    for index, (name, meta, settings) in enumerate(selected, 1):
        path = folder / f"{name}.json.gz"
        if path.exists():
            read_record(path, meta)
            skipped += 1
            continue
        population = initial_population(meta["sequence"], meta["dimension"], meta["size"], meta["seed"])
        digest = hashlib.sha256(np.stack([p.array for p in population]).tobytes()).hexdigest()
        ga = GeneticAlgorithm(population, **settings)
        checkpoint = folder / f"{name}.checkpoint.gz"
        resume, sessions = None, []
        if checkpoint.exists():
            with gzip.open(checkpoint, "rt", encoding="utf-8") as file:
                saved = json.load(file)
            if saved["conditions"] != meta or saved["initial_sha256"] != digest:
                raise ValueError(f"Checkpoint mismatch: {checkpoint}")
            resume, sessions = saved["state"], saved["sessions"]
        generation = len(resume["history"]) if resume else 0
        sessions.append(dict(start=datetime.now().astimezone().isoformat(),
                             generation=generation, environment=environment))
        print(f"{index}/{len(selected)} {name} start g={generation}", flush=True)

        def save(state):
            save_record(checkpoint, dict(conditions=meta, initial_sha256=digest,
                                         sessions=sessions, state=state))
            print(f"  saved g={ga.generation} C={ga.best_contacts} "
                  f"{ga.history[-1]['seconds']:.1f}s", flush=True)

        ga.run_algorithm(resume=resume, save_checkpoint=save if checkpoint_seconds else None,
                         checkpoint_seconds=checkpoint_seconds)
        comparison = ga.comparison()
        record = dict(conditions=meta, environment=sessions[0]["environment"],
                      start=sessions[0]["start"], sessions=sessions,
                      initial_sha256=digest, comparison=comparison,
                      history=ga.history, improvements=ga.improvements)
        save_record(path, record)
        if checkpoint.exists():
            checkpoint.unlink()
        print(index, name, comparison["by_time"]["contacts"],
              comparison["by_generation"]["contacts"], ga.generation,
              f"{ga.history[-1]['seconds']:.2f}s", flush=True)
    print(f"Completed {len(selected)} runs ({skipped} already saved).", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--backend", choices=list(Backend), default=Backend.NUMBA)
    parser.add_argument("--local-search", dest="search", choices=[*LocalSearch, "both"], default=LocalSearch.FIXED)
    parser.add_argument("--first-seed", type=int, default=SEEDS.start)
    parser.add_argument("--last-seed", type=int, default=SEEDS.stop-1)
    parser.add_argument("--checkpoint-seconds", type=int, default=0, help="世代末の保存間隔。0で無効")
    args = parser.parse_args()
    run(args.output, search=args.search, backend=args.backend, first_seed=args.first_seed, last_seed=args.last_seed,
        checkpoint_seconds=args.checkpoint_seconds)
