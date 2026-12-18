"""HP 配列に対する進化手法の比較用コマンド。"""

import argparse
import json
from pathlib import Path

if __package__:
    from .hp_ga import GeneticAlgorithm, Mode, initial_population
else:
    from hp_ga import GeneticAlgorithm, Mode, initial_population


SEQUENCES = {
    8: "HPHPHPPH",
    20: "HPHPPHHPHPPHPHHPPHPH",
    36: "PPPHHPPHHPPPPPHHHHHHHPPHHPPPPHHPPHPP",
    48: "PPHPPHHPPHHPPPPPHHHHHHHHHHPPPPPPHHPPHHPPHPPHHHHH",
}


def main(dimension=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if dimension is None:
        parser.add_argument("--dimension", type=int, choices=(2, 3), default=2)
    parser.add_argument("--mode", choices=[*Mode, "all"], default="all")
    sequence = parser.add_mutually_exclusive_group()
    sequence.add_argument("--length", type=int, choices=SEQUENCES, default=8)
    sequence.add_argument("--sequence", type=str.upper, help="任意の HP 配列")
    parser.add_argument("--population", type=int, default=100)
    parser.add_argument("--generations", type=int, default=200)
    parser.add_argument("--seconds", type=float, help="指定秒数と指定世代の両方に達するまで実行")
    parser.add_argument("--local-steps", type=int, default=10)
    parser.add_argument("--mutation", type=float, default=0.2)
    parser.add_argument("--crossover", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, help="世代別の記録と最良構造を保存する JSON ファイル")
    args = parser.parse_args()
    if dimension is None:
        dimension = args.dimension
    hp = SEQUENCES[args.length] if args.sequence is None else args.sequence
    modes = list(Mode) if args.mode == "all" else [Mode(args.mode)]
    settings = dict(
        seed=args.seed, max_generations=args.generations, local_steps=args.local_steps,
        comparison_seconds=args.seconds,
        mutation_probability=args.mutation, crossover_probability=args.crossover,
    )
    try:
        population = initial_population(hp, dimension, args.population, args.seed)
        runs = [GeneticAlgorithm(population, mode=mode, **settings) for mode in modes]
    except ValueError as exc:
        parser.error(str(exc))

    results = {}
    print(f"{dimension}D  HP={hp}  population={args.population}  seed={args.seed}")
    for ga in runs:
        best = ga.run_algorithm()
        found = ga.improvements[-1]
        print(f"{ga.mode:8}  contacts={ga.best_contacts}  "
              f"first_best_generation={found['generation']}  "
              f"first_best_seconds={found['seconds']:.6f}  "
              f"total_seconds={ga.history[-1]['seconds']:.6f}")
        results[ga.mode.value] = dict(
            best_contacts=ga.best_contacts, best_points=best.array.tolist(),
            improvements=ga.improvements, history=ga.history,
        )
        if args.seconds is not None:
            comparison = ga.comparison()
            results[ga.mode.value]["comparison"] = comparison
            timed = comparison["by_time"]
            print(f"  contacts_at_{args.seconds}s={timed['contacts'] if timed else None}"
                  f"  contacts_at_generation_{args.generations}={comparison['by_generation']['contacts']}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        report = dict(dimension=dimension, sequence=hp, population=args.population,
                      **settings, results=results)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
