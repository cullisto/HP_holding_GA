"""Run with python -m unittest discover -s tests -v."""

import unittest
from collections import Counter
from unittest.mock import patch

import numpy as np

from src import GA_2d, GA_3d


def straight_fold(model, hp):
    points = np.zeros((len(hp), model.dimension), dtype=int)
    points[:, 0] = np.arange(len(hp))
    return model(points, None, hp)


def neighbors(point):
    for axis in range(len(point)):
        for step in (-1, 1):
            other = list(point)
            other[axis] += step
            yield tuple(other)


def walks_with_contacts(hp, dimension):
    """全列挙の途中で、既に置いた H の隣接点を調べて独立に採点する。"""
    origin = (0,) * dimension
    path = [origin]
    occupied = {origin: hp[0]}

    def visit(contacts):
        if len(path) == len(hp):
            yield np.array(path), contacts
            return
        previous = path[-1]
        residue = hp[len(path)]
        for point in neighbors(previous):
            if point in occupied:
                continue
            added = 0
            if residue == "H":
                added = sum(q != previous and occupied.get(q) == "H"
                            for q in neighbors(point))
            path.append(point)
            occupied[point] = residue
            yield from visit(contacts + added)
            del occupied[point]
            path.pop()

    yield from visit(0)


class TestHPScoring(unittest.TestCase):
    def test_simple_structures(self):
        for dim, model in [(2, GA_2d.HP), (3, GA_3d.HP)]:
            with self.subTest(dimension=dim):
                self.assertEqual(straight_fold(model, "HHHH").get_contacts(), 0)
                square = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])[:, :dim]
                for hp, expected in [("HPPH", 1), ("HHHH", 1), ("HPPP", 0),
                                     ("PPPH", 0), ("PPPP", 0)]:
                    fold = model(square, square, hp)
                    self.assertEqual(fold.get_contacts(), expected)
                    self.assertEqual(fold.get_fitness(), expected + 1)

    def test_target_uses_contacts_without_roulette_offset(self):
        for module in (GA_2d, GA_3d):
            straight = straight_fold(module.HP, "HPPH")
            for target in (0, 1):
                with self.subTest(module=module.__name__, target=target):
                    ga = module.GeneticAlgorithm(
                        initial_population=[straight], threshold=target, max_generations=1,
                        mutation_probability=0, crossover_probability=0,
                        selection_type=module.GeneticAlgorithm.SELECTION_TYPE_ROULETTE_WHEEL,
                    )
                    with patch.object(ga, "_to_next_generation") as advance:
                        ga.run_algorithm()
                        self.assertEqual(advance.called, target == 1)

    def test_invalid_structures(self):
        for dim, model in [(2, GA_2d.HP), (3, GA_3d.HP)]:
            for end in (0, 3):  # overlap or broken chain
                with self.subTest(dimension=dim, end=end):
                    points = np.array([(0, 0, 0), (1, 0, 0), (end, 0, 0)])[:, :dim]
                    fold = model(points, points, "PPP")
                    self.assertIsNone(fold.get_contacts())
                    self.assertEqual(fold.get_fitness(ignore=True), -1000)

    def test_y_and_z_do_not_cancel(self):
        # The old formula treated the endpoints of this bend as identical.
        bend = np.array([(0, 0, 0), (0, 1, 0), (0, 1, 1)])
        self.assertEqual(GA_3d.HP(bend, bend, "HHH").get_contacts(), 0)
        jump = np.array([(0, 0, 0), (1, 1, 1)])
        self.assertIsNone(GA_3d.HP(jump, jump, "HH").get_contacts())

    def test_notebook_examples(self):
        # Fixed copies of the 48-residue examples in visualize.ipynb.
        # Uppercase means a positive step, lowercase a negative step.
        hp = "PPHPPHHPPHHPPPPPHHHHHHHHHHPPPPPPHHPPHHPPHPPHHHHH"
        examples = [
            (GA_2d.HP, 2, "XYYXyXYXyXXXXyxxxxxxyXXXXXXXyxxxyXyxxyxYxYXXYxx", 21),
            (GA_3d.HP, 3, "yXXXXYYXyyXXXXYXYYYYXzzzzzzyZZZZZZyzzzzXXYYYxZy", 7),
        ]
        for model, dim, steps, expected in examples:
            with self.subTest(dimension=dim):
                points = np.zeros((len(steps) + 1, dim), dtype=int)
                for i, step in enumerate(steps, start=1):
                    points[i, "XYZ".index(step.upper())] = 1 if step.isupper() else -1
                points = points.cumsum(axis=0)
                self.assertEqual(model(points, points, hp).get_contacts(), expected)

    def test_all_length_eight_walks(self):
        hp = "HPHPHPPH"
        for dim, model, expected in [
            (2, GA_2d.HP, {0: 1660, 1: 432, 2: 72, 3: 8}),
            (3, GA_3d.HP, {0: 64926, 1: 14112, 2: 2184, 3: 168}),
        ]:
            with self.subTest(dimension=dim):
                histogram = Counter()
                for points, reference in walks_with_contacts(hp, dim):
                    contacts = model(points, points, hp).get_contacts()
                    self.assertEqual(contacts, reference, points)
                    histogram[contacts] += 1
                self.assertEqual(histogram, expected)


if __name__ == "__main__":
    unittest.main()
