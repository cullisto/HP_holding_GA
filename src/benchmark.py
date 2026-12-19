"""3次元48残基を10世代実行して、予備実験の履歴と結果を照合する。"""

import argparse
import platform
from statistics import median
from time import perf_counter

import numpy as np

from .hp_ga import Backend, GeneticAlgorithm, LocalSearch, Mode, initial_population
from .main import SEQUENCES


# docs/search_pilot_results.md 第5節。接触数、累積採点回数、ローカルの秒数。
REFERENCE = {
    (LocalSearch.FIXED, Mode.DARWIN): (15, 1090, 0.10924),
    (LocalSearch.FIXED, Mode.BALDWIN): (15, 11990, 1.49330),
    (LocalSearch.FIXED, Mode.LAMARCK): (23, 11990, 1.32064),
    (LocalSearch.FIRST_IMPROVEMENT, Mode.BALDWIN): (29, 2879834, 148.47),
    (LocalSearch.FIRST_IMPROVEMENT, Mode.LAMARCK): (26, 768802, 65.86),
}


def benchmark(repeats=1, backend=Backend.NUMBA):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    print(f"Python {platform.python_version()} / NumPy {np.__version__} / {platform.platform()}")
    population = initial_population(SEQUENCES[48], 3, 100, 0)
    if backend == Backend.NUMBA:
        import numba
        print(f"Numba {numba.__version__}")
    for (search, mode), (contacts, evaluations, seconds) in REFERENCE.items():
        label = f"{backend} {search} {mode}"
        times = []
        for i in range(repeats):
            start = perf_counter()
            ga = GeneticAlgorithm(population, seed=0, mode=mode, max_generations=10,
                                  local_search=search, backend=backend)
            print(f"{label} {i+1}/{repeats} 準備 {perf_counter()-start:.3f}秒", flush=True)
            ga.run_algorithm()
            times.append(ga.history[-1]["seconds"])
            print(f"接触数 {ga.best_contacts}  採点 {ga.evaluations:,}回  {times[-1]:.4f}秒", flush=True)
            if (ga.best_contacts, ga.evaluations) != (contacts, evaluations):
                raise ValueError(f"{mode}: 予備実験と不一致（期待値 {contacts}, {evaluations}）")
        print(f"{label} 照合OK  中央値 {median(times):.4f}秒  高速化前の予備実験 {seconds}秒  "
              f"予備実験との速度比 {seconds / median(times):.2f}倍", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--backend", choices=list(Backend), default=Backend.NUMBA)
    args = parser.parse_args()
    benchmark(args.repeats, args.backend)
