import unittest
from random import Random

import numpy as np

from src.experiment import cases, default_output
from src.hp_ga import Backend, GeneticAlgorithm, LocalSearch, Mode, initial_population, rotate_tail
from src.hp_numba import Workspace
from src.hp_scoring import count_contacts, reference_contacts
from src.main import SEQUENCES


class AccelerationTests(unittest.TestCase):
    def test_scoring_and_grid_reuse(self):
        for dim in (2, 3):
            for hp in SEQUENCES.values():
                grid = Workspace(hp, dim, True)
                rng = Random(42)
                for fold in initial_population(hp, dim, 6, 1):
                    for _ in range(8):
                        candidate = rotate_tail(fold, rng)
                        points = candidate.array + 12345
                        expected = reference_contacts(points, hp, dim)
                        self.assertEqual(count_contacts(points, hp, dim), expected)
                        self.assertEqual(grid.contacts(points), expected)
                    broken = fold.array.copy()
                    broken[-1] += 1000000
                    self.assertIsNone(grid.contacts(broken))
                    broken[-1] = broken[0]
                    self.assertIsNone(grid.contacts(broken))
                    self.assertFalse(grid.grid.any())

    def test_python_integer_extremes_and_fallback(self):
        for dtype in (np.int64, np.uint64):
            limits = np.iinfo(dtype)
            points = np.array([(limits.min, 0), (limits.max, 0)], dtype=dtype)
            self.assertIsNone(count_contacts(points, "HH", 2))
        for length in (65, 100):
            ga = GeneticAlgorithm(initial_population("H"*length, 3, 1, 4), max_generations=0)
            self.assertIsNone(ga.workspace)
            self.assertEqual(ga.run_algorithm().get_contacts(), ga.best_contacts)

    def test_all_backends_follow_same_trajectory(self):
        def result(backend):
            ga = GeneticAlgorithm(population, mode=mode, seed=15, max_generations=4,
                                  local_search=search, backend=backend)
            if backend == Backend.NUMBA:
                self.assertIsNotNone(ga.workspace)
            ga.run_algorithm()
            state = ga.checkpoint()
            for row in state["history"] + state["improvements"]:
                del row["seconds"]
            # 最終集団の全継承座標と、交叉・学習の両乱数列の状態も比較する。
            return state

        for dim in (2, 3):
            population = initial_population(SEQUENCES[8], dim, 7, 15)
            for search in LocalSearch:
                for mode in Mode:
                    with self.subTest(dim=dim, mode=mode, search=search):
                        expected = result(Backend.REFERENCE)
                        for backend in (Backend.PYTHON, Backend.NUMBA):
                            self.assertEqual(expected, result(backend))

    def test_original_records_are_isolated(self):
        for search in LocalSearch:
            paths = {default_output(search, b) for b in Backend}
            self.assertEqual(len(paths), 3)
            for backend in Backend:
                _, meta, settings = next(cases(search, backend))
                self.assertEqual(meta.get("backend", "reference"), backend)
                self.assertEqual(settings.get("backend", "reference"), backend)
