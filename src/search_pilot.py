"""局所探索だけを変えた対応付き予備実験。1試行ずつ保存し再開できる。"""

import argparse
import hashlib
import json
import platform
from datetime import datetime
from pathlib import Path
from time import process_time

import numpy as np

from .hp_ga import GeneticAlgorithm, LocalSearch, Mode, initial_population
from .main import SEQUENCES


OUTPUT = Path("output/search_pilot")


def cases():
    modes = list(Mode)
    for length in (20, 36, 48):
        for dimension in (2, 3):
            for seed in range(3):
                for mode in modes[seed:] + modes[:seed]:
                    searches = list(LocalSearch)
                    if mode == Mode.DARWIN:
                        searches = [LocalSearch.FIXED]
                    elif (seed + dimension + (mode == Mode.LAMARCK)) % 2:
                        searches.reverse()
                    for search in searches:
                        settings = dict(
                            mode=mode, seed=seed, local_search=search,
                            local_steps=(0 if mode == Mode.DARWIN else 10)
                            if search == LocalSearch.FIXED else None,
                            max_generations=200, crossover_probability=0.8,
                            mutation_probability=0.2,
                        )
                        name = f"{dimension}d_{length}_{seed}_{mode}_{search}"
                        yield name, dimension, SEQUENCES[length], settings


def run(folder):
    folder.mkdir(parents=True, exist_ok=True)
    env = dict(python=platform.python_version(), os=platform.platform(),
               processor=platform.processor(), numpy=np.__version__)
    for i, (name, dim, hp, settings) in enumerate(cases(), 1):
        path = folder / f"{name}.json"
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if (saved["settings"] != settings or saved["sequence"] != hp
                    or saved["dimension"] != dim or saved["size"] != 100
                    or len(saved["history"]) != 201):
                raise ValueError(f"Check saved conditions: {path}")
            continue
        pop = initial_population(hp, dim, 100, settings["seed"])
        digest = hashlib.sha256(np.stack([x.array for x in pop]).tobytes()).hexdigest()
        # このスクリプトは高速化前の保存済み計測と同じ実装を再現する。
        ga = GeneticAlgorithm(pop, backend="reference", **settings)
        start = datetime.now().astimezone().isoformat()
        print(f"{i}/90 {name} {start}", flush=True)
        cpu = process_time()
        ga.run_algorithm()
        cpu = process_time() - cpu
        record = dict(sequence=hp, dimension=dim, size=len(pop), settings=settings,
                      initial_sha256=digest, start=start, environment=env, cpu_s=cpu,
                      history=ga.history, improvements=ga.improvements)
        temp = path.with_suffix(".partial")
        temp.write_text(json.dumps(record, separators=(",", ":")), encoding="utf-8")
        temp.replace(path)
        print(f"  C={ga.best_contacts}  evaluations={ga.evaluations}  "
              f"elapsed={ga.history[-1]['seconds']:.2f}s  CPU={cpu:.2f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.output)
