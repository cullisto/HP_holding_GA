import unittest
from unittest.mock import patch

from src.compare_search import pairs, pilot_budgets
from src.experiment import BUDGETS, NUMBA_BUDGETS, cases
from src.hp_ga import GeneticAlgorithm, initial_population


class TimedComparisonTest(unittest.TestCase):
    def test_common_budget_uses_the_slowest_median(self):
        rows = []
        for d, n in NUMBA_BUDGETS:
            for search, mode in [("fixed", "darwin"), ("fixed", "baldwin"),
                                 ("fixed", "lamarck"), ("first-improvement", "baldwin"),
                                 ("first-improvement", "lamarck")]:
                for seed, seconds in enumerate((0.1, 1.0, 99.0)):
                    shift = 1.1 if (search, mode) == ("first-improvement", "lamarck") else 0
                    rows.append(dict(dimension=d, length=n, search=search, mode=mode,
                                     seed=seed, backend="numba", new_s=seconds+shift))
        self.assertEqual(pilot_budgets(rows), dict.fromkeys(NUMBA_BUDGETS, 3))
        with self.assertRaises(ValueError):
            pilot_budgets(rows[:-1])

    def test_pair_alignment(self):
        a = dict(dimension=3, length=48, seed=100, mode="baldwin", initial_sha256="a",
                 T=18, target=31, position=1, backend="numba")
        b = dict(a, seed=101)
        self.assertEqual(list(pairs([a, b], [b, a])), [(a, a), (b, b)])
        for changed in (dict(a, T=48), dict(a, initial_sha256="b")):
            with self.assertRaises(ValueError):
                list(pairs([a], [changed]))

    def test_run_to_later_boundary(self):
        population = initial_population("HPPH", 2, 1, 42)
        for generation, seconds, expected in [(2, 1, 2), (1, 3, 3), (2, 2, 2)]:
            with self.subTest(generation=generation, seconds=seconds):
                ga = GeneticAlgorithm(population, max_generations=generation,
                                      comparison_seconds=seconds)
                # 開始、最初の評価、各世代の終了時刻
                with patch("src.hp_ga.perf_counter", side_effect=[0, 0.1, 0.2, 1, 2, 3]):
                    ga.run_algorithm()
                self.assertEqual(ga.generation, expected)
                self.assertEqual(ga.comparison()["by_time"]["generation"], 0)

    def test_within_generation_boundary(self):
        population = initial_population("HPPH", 2, 3, 42)
        ga = GeneticAlgorithm(population, max_generations=0, comparison_seconds=1)
        ga.improvements = [
            dict(generation=0, seconds=0.1, contacts=1),
            dict(generation=1, seconds=1.0, contacts=2),
            dict(generation=1, seconds=1.1, contacts=3),
        ]
        self.assertEqual(ga.comparison()["by_time"]["contacts"], 2)
        self.assertEqual(ga.comparison()["by_generation"]["contacts"], 1)
        ga.comparison_seconds = 0.01
        self.assertIsNone(ga.comparison()["by_time"])

    def test_experiment_design(self):
        conditions = list(cases())
        self.assertEqual(len(conditions), 540)
        self.assertEqual(len(set(name for name, _, _ in conditions)), 540)
        self.assertEqual(sum(s["comparison_seconds"] for _, _, s in conditions), 3330)
        for _, meta, settings in conditions:
            self.assertEqual(settings["comparison_seconds"],
                             NUMBA_BUDGETS[meta["dimension"], len(meta["sequence"])])
        self.assertEqual([(n, s["comparison_seconds"]) for n, _, s in conditions],
                         [(n, s["comparison_seconds"]) for n, _, s in cases("first-improvement")])
        original = list(cases(backend="reference"))
        self.assertEqual(sum(s["comparison_seconds"] for _, _, s in original), 15570)
        for _, meta, settings in original:
            self.assertEqual(settings["comparison_seconds"],
                             BUDGETS[meta["dimension"], len(meta["sequence"])])
