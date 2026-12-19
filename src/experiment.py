"""手順4。固定した条件で540試行を直列実行し、試行単位で再開する。"""

import argparse
import gzip
import hashlib
import json
import platform
from datetime import datetime
from pathlib import Path

import numpy as np

from .hp_ga import GeneticAlgorithm, Mode, initial_population
from .main import SEQUENCES
from .pilot_summary import TARGETS


BUDGETS = {(2, 20): 16, (2, 36): 22, (2, 48): 33,
           (3, 20): 21, (3, 36): 33, (3, 48): 48}
SEEDS = range(100, 130)
OUTPUT = Path("output/experiment")


def cases():
    modes = list(Mode)
    for seed in SEEDS:
        offset = (seed - SEEDS.start) % len(modes)
        for (dim, length), seconds in BUDGETS.items():
            for position, mode in enumerate(modes[offset:] + modes[:offset], 1):
                settings = dict(mode=mode, seed=seed, comparison_seconds=seconds,
                                max_generations=200, mutation_probability=0.2,
                                crossover_probability=0.8,
                                local_steps=0 if mode == Mode.DARWIN else 10)
                metadata = dict(dimension=dim, sequence=SEQUENCES[length], size=100,
                                position=position, target=TARGETS[dim, length], **settings)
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


def run(folder=OUTPUT):
    folder.mkdir(exist_ok=True, parents=True)
    environment = dict(python=platform.python_version(), numpy=np.__version__,
                       os=platform.platform(), processor=platform.processor())
    for index, (name, meta, settings) in enumerate(cases(), 1):
        path = folder / f"{name}.json.gz"
        if path.exists():
            read_record(path, meta)
            continue
        population = initial_population(meta["sequence"], meta["dimension"], meta["size"], meta["seed"])
        digest = hashlib.sha256(np.stack([p.array for p in population]).tobytes()).hexdigest()
        ga = GeneticAlgorithm(population, **settings)
        start = datetime.now().astimezone().isoformat()
        ga.run_algorithm()
        comparison = ga.comparison()
        record = dict(conditions=meta, environment=environment, start=start,
                      initial_sha256=digest, comparison=comparison,
                      history=ga.history, improvements=ga.improvements)
        temp = path.with_suffix(".partial")
        with gzip.open(temp, "wt", encoding="utf-8", compresslevel=1) as file:
            json.dump(record, file, separators=(",", ":"))
        temp.replace(path)
        print(index, name, comparison["by_time"]["contacts"],
              comparison["by_generation"]["contacts"], ga.generation,
              f"{ga.history[-1]['seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
