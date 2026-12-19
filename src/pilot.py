"""手順3の予備実験を1試行ずつ実行する。"""

import argparse
import json
from pathlib import Path

from .hp_ga import GeneticAlgorithm, Mode, initial_population
from .main import SEQUENCES


def run(output: Path, local_steps: int = 10):
    output.mkdir(exist_ok=True, parents=True)
    modes = list(Mode)
    for length in (20, 36, 48):
        sequence = SEQUENCES[length]
        for dimension in (2, 3):
            for seed in range(3):
                population = initial_population(sequence, dimension, 100, seed)
                # 各手法が先頭、中央、最後に1回ずつ来るようにする。
                for mode in modes[seed:] + modes[:seed]:
                    steps = 0 if mode == Mode.DARWIN else local_steps
                    path = output / f"{dimension}d_{length}_{seed}_{mode}_{steps}.json"
                    if path.exists():
                        continue
                    settings = dict(mode=mode, seed=seed, local_steps=steps,
                                    max_generations=200, crossover_probability=0.8,
                                    mutation_probability=0.2)
                    ga = GeneticAlgorithm(population, backend="reference", **settings)
                    ga.run_algorithm()
                    record = dict(dimension=dimension, sequence=sequence, size=len(population),
                                  **settings, history=ga.history, improvements=ga.improvements)
                    with path.open("x", encoding="utf-8") as file:
                        json.dump(record, file, separators=(",", ":"))
                    print(path.stem, ga.best_contacts, f"{ga.history[-1]['seconds']:.3f}s",
                          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/pilot"))
    parser.add_argument("--local-steps", type=int, default=10)
    args = parser.parse_args()
    run(args.output, args.local_steps)
