import unittest
from random import Random
from unittest.mock import Mock, patch

import numpy as np

from src import hp_ga
from src.hp_ga import GeneticAlgorithm, HP2D, HP3D, Mode, initial_population
from src.main import SEQUENCES


class TestEvolution(unittest.TestCase):
    def test_first_improvement_restarts_and_preserves_inheritance(self):
        # どちらも2回目の改善は1回目より前の支点を調べ直したときに起きる。
        examples = [
            (HP2D, [[0, 0], [0, -1], [0, -2], [-1, -2], [-1, -1], [-1, 0],
                    [-2, 0], [-3, 0]], [1, 17, 25], 18),
            (HP3D, [[0, 0, 0], [0, 1, 0], [0, 2, 0], [-1, 2, 0], [-1, 1, 0],
                    [-1, 1, -1], [-1, 2, -1], [-1, 3, -1]], [1, 22, 31], 54),
        ]
        for model, points, evaluations, sweep in examples:
            original = model(points, None, SEQUENCES[8])
            for mode in Mode:
                with self.subTest(dimension=model.dimension, mode=mode):
                    ga = GeneticAlgorithm([original], mode=mode, max_generations=0,
                                          local_search="first-improvement")
                    best = ga.run_algorithm()
                    individual = ga.population[0]
                    if mode == Mode.DARWIN:
                        self.assertEqual(ga.evaluations, 1)
                        self.assertEqual(individual.after, 0)
                        continue
                    self.assertEqual([u["contacts"] for u in ga.improvements], [0, 1, 2])
                    self.assertEqual([u["evaluations"] for u in ga.improvements], evaluations)
                    self.assertEqual(ga.evaluations, evaluations[-1] + sweep)
                    self.assertEqual((individual.before, individual.after), (0, 2))
                    expected = best.array if mode == Mode.LAMARCK else points
                    np.testing.assert_array_equal(individual.inherited.array, expected)
                    np.testing.assert_array_equal(original.array, points)
                    for neighbor in hp_ga.pivot_neighbors(best):
                        score = neighbor.get_contacts()
                        self.assertTrue(score is None or score <= 2)

    def test_first_improvement_rejects_ties(self):
        for model in (HP2D, HP3D):
            points = np.zeros((4, model.dimension), dtype=int)
            points[:, 0] = np.arange(4)
            fold = model(points, None, "HPPH")
            ga = GeneticAlgorithm([fold], mode="lamarck", max_generations=0,
                                  local_search="first-improvement")
            ga.run_algorithm()
            np.testing.assert_array_equal(ga.population[0].inherited.array, points)
            self.assertEqual(ga.evaluations, 7 if model == HP2D else 19)

    def test_unbounded_search_cannot_take_a_step_limit(self):
        with self.assertRaises(ValueError):
            GeneticAlgorithm(initial_population("HPPH", 2, 1, 0),
                             local_search="first-improvement", local_steps=10)

    def test_learning_selection_inheritance_and_archive(self):
        # 末端だけを曲げて、5番目と8番目の H を接触させる。
        for model in (HP2D, HP3D):
            points = np.zeros((8, model.dimension), dtype=int)
            points[:, 0] = [0, 1, 2, 3, 4, 5, 5, 5]
            points[:, 1] = [0, 0, 0, 0, 0, 0, 1, 2]
            original = model(points, None, SEQUENCES[8])
            rng = Mock()
            rng.randrange.side_effect = [6, 1]
            rng.choice.return_value = (0, 1)
            improved = hp_ga.rotate_tail(original, rng)
            self.assertEqual(original.get_contacts(), 0)
            self.assertEqual(improved.get_contacts(), 1)
            straight = points.copy()
            straight[:, 0] = np.arange(8)
            straight[:, 1] = 0
            other = original.with_points(straight)

            def learn(fold, _rng):
                return improved.copy() if np.array_equal(fold.array, points) else fold.copy()

            for mode in Mode:
                with self.subTest(dimension=model.dimension, mode=mode):
                    ga = GeneticAlgorithm(
                        [other, original, other], mode=mode, local_steps=1,
                        max_generations=1, mutation_probability=0, crossover_probability=1,
                    )
                    with (patch.object(hp_ga, "rotate_tail", side_effect=learn) as search,
                          patch.object(hp_ga, "crossover", wraps=hp_ga.crossover) as cross):
                        best = ga.run_algorithm()
                    self.assertEqual(search.call_count, 0 if mode == Mode.DARWIN else 5)
                    self.assertEqual(ga.history[0]["before"], [0, 0, 0])
                    learned = int(mode != Mode.DARWIN)
                    self.assertEqual(ga.history[0]["after"], [0, learned, 0])
                    self.assertEqual(best.get_contacts(), learned)
                    self.assertEqual(ga.population[0].after, learned)
                    if mode != Mode.DARWIN:
                        expected = improved if mode == Mode.LAMARCK else original
                        np.testing.assert_array_equal(best.array, improved.array)
                        for fold in [ga.population[0].inherited, *cross.call_args.args[:2]]:
                            np.testing.assert_array_equal(fold.array, expected.array)
                            self.assertFalse(np.shares_memory(best.array, fold.array))

    def test_valid_worse_move_is_allowed_only_outside_learning(self):
        for model in (HP2D, HP3D):
            square = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])[:, :model.dimension]
            parent = model(square, None, "HPPH")
            worse = parent.copy()
            worse.array[-1, :2] = [2, 1]
            overlap = parent.copy()
            overlap.array[-1] = overlap.array[1]
            self.assertEqual(hp_ga.feasible_or_copy(worse, parent).get_contacts(), 0)
            fallback = hp_ga.feasible_or_copy(overlap, parent)
            np.testing.assert_array_equal(fallback.array, square)
            self.assertFalse(np.shares_memory(fallback.array, square))
            for mode in (Mode.BALDWIN, Mode.LAMARCK):
                ga = GeneticAlgorithm([parent], mode=mode, local_steps=2, max_generations=0)
                with patch.object(hp_ga, "rotate_tail", side_effect=[overlap, worse]):
                    ga.run_algorithm()
                self.assertEqual(ga.evaluations, 3)
                self.assertEqual(ga.population[0].after, 1)
                np.testing.assert_array_equal(ga.population[0].inherited.array, square)

    def test_all_modes_reproducible_with_even_and_odd_populations(self):
        for dim, size in [(2, 8), (2, 9), (3, 8), (3, 9)]:
            population = initial_population(SEQUENCES[8], dim, size, seed=42)
            original = np.stack([fold.array for fold in population])
            self.assertGreater(len(np.unique(original, axis=0)), 1)
            for mode in Mode:
                with self.subTest(dimension=dim, size=size, mode=mode):
                    ga = GeneticAlgorithm(population, mode=mode, seed=42, max_generations=5)
                    best = ga.run_algorithm()
                    self.assertEqual(len(ga.population), size)
                    self.assertEqual(len(ga.history), 6)
                    self.assertEqual(ga.history[0]["before"], [p.get_contacts() for p in population])
                    self.assertEqual(ga.evaluations, (size + 5 * (size - 1)) *
                                     (1 if mode == Mode.DARWIN else 11))
                    for individual in ga.population:
                        expected = individual.after if mode == Mode.LAMARCK else individual.before
                        self.assertEqual(individual.inherited.get_contacts(), expected)
                    scores = [row["best_contacts"] for row in ga.history]
                    self.assertEqual(scores, sorted(scores))
                    self.assertEqual(best.get_contacts(), scores[-1])
                    np.testing.assert_array_equal(best.array, ga.run_algorithm().array)
                    np.testing.assert_array_equal(original, [fold.array for fold in population])

    def test_benchmark_operators_preserve_constraints(self):
        for dim in (2, 3):
            for length, hp in SEQUENCES.items():
                with self.subTest(dimension=dim, length=length):
                    self.assertEqual(length, len(hp))
                    rng = Random(7)
                    first, second = initial_population(hp, dim, 2, seed=7)
                    for _ in range(20):
                        first, second = hp_ga.crossover(first, second, rng)
                        first = hp_ga.feasible_or_copy(hp_ga.rotate_tail(first, rng), first)
                        self.assertIsNotNone(first.get_contacts())
                        self.assertIsNotNone(second.get_contacts())
