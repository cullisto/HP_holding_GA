"""2次元と3次元で共通の HP 格子モデル用 GA。"""

from dataclasses import dataclass
from enum import StrEnum
from itertools import combinations
from math import isfinite
from random import Random
from time import perf_counter

import numpy as np

if __package__:
    from .hp_scoring import count_contacts
else:
    from hp_scoring import count_contacts


class Mode(StrEnum):
    DARWIN = "darwin"
    BALDWIN = "baldwin"
    LAMARCK = "lamarck"


class HP:
    dimension: int

    def __init__(self, array, parent, hp: str):
        self.array = np.asarray(array)
        self.hp = hp
        # 従来の呼び出しと互換にするため parent を受け取る。隔世遺伝は使わない。

    def with_points(self, points):
        return type(self)(points, None, self.hp)

    def copy(self):
        return self.with_points(self.array.copy())

    def get_contacts(self) -> int | None:
        return count_contacts(self.array, self.hp, self.dimension)

    def get_fitness(self, ignore=False) -> int:
        contacts = self.get_contacts()
        return -1000 if contacts is None else contacts + 1

    @classmethod
    def make_random_instance(cls, hp: str, rng: Random | None = None):
        """格子上をランダムに延ばし、行き止まりなら直前の分岐に戻る。"""
        if not hp or set(hp) - {"H", "P"}:
            raise ValueError("The sequence must contain only H and P")
        rng = rng if rng is not None else Random()
        origin = (0,) * cls.dimension
        directions = [(axis, step) for axis in range(cls.dimension) for step in (-1, 1)]
        path = [origin]
        occupied = {origin}
        remaining = [directions.copy()]
        while len(path) < len(hp):
            options = remaining[-1]
            if not options:
                remaining.pop()
                occupied.remove(path.pop())
                continue
            axis, step = options.pop(rng.randrange(len(options)))
            point = list(path[-1])
            point[axis] += step
            point = tuple(point)
            if point not in occupied:
                path.append(point)
                occupied.add(point)
                remaining.append(directions.copy())
        return cls(np.array(path), None, hp)


class HP2D(HP):
    dimension = 2


class HP3D(HP):
    dimension = 3


def initial_population(hp: str, dimension: int, size: int, seed: int) -> list[HP]:
    if dimension not in (2, 3) or size < 1:
        raise ValueError("Use dimension 2 or 3 and a positive population size")
    model = HP2D if dimension == 2 else HP3D
    rng = Random(seed)
    return [model.make_random_instance(hp, rng) for _ in range(size)]


def rotate_tail(fold: HP, rng: Random) -> HP:
    """内部の支点から先を、座標平面内で 90、180、270 度のいずれか回転。"""
    if len(fold.hp) < 3:
        return fold.copy()
    pivot = rng.randrange(1, len(fold.hp) - 1)
    i, j = rng.choice(list(combinations(range(fold.dimension), 2)))
    turns = rng.randrange(1, 4)
    points = fold.array.copy()
    tail = points[pivot + 1:]
    x = tail[:, i] - points[pivot, i]
    y = tail[:, j] - points[pivot, j]
    for _ in range(turns):
        x, y = -y, x
    tail[:, i] = points[pivot, i] + x
    tail[:, j] = points[pivot, j] + y
    return fold.with_points(points)


def feasible_or_copy(candidate: HP, parent: HP) -> HP:
    # 回転と平行移動では鎖が切れないため、重複だけ検査すればよい。
    points = candidate.array.tolist()
    if len(set(map(tuple, points))) != len(points):
        return parent.copy()
    return candidate


def crossover(first: HP, second: HP, rng: Random) -> tuple[HP, HP]:
    """結合方向の列を一点で交叉し、接合点を平行移動で一致させる。"""
    if len(first.hp) < 3:
        return first.copy(), second.copy()
    pivot = rng.randrange(1, len(first.hp) - 1)

    def splice(head, tail):
        points = head.array.copy()
        offset = head.array[pivot] - tail.array[pivot]
        points[pivot + 1:] = tail.array[pivot + 1:] + offset
        return feasible_or_copy(head.with_points(points), head)

    return splice(first, second), splice(second, first)


@dataclass(frozen=True)
class Individual:
    inherited: HP  # 次の交叉・突然変異に渡す構造
    before: int
    after: int     # 親選択・エリート選択で使う接触数


class GeneticAlgorithm:
    SELECTION_TYPE_ROULETTE_WHEEL = 1
    SELECTION_TYPE_TOURNAMENT = 2

    def __init__(
        self, initial_population: list[HP], threshold: int | None = None,
        max_generations: int = 200, mutation_probability: float = 0.2,
        crossover_probability: float = 0.8, selection_type: int = SELECTION_TYPE_TOURNAMENT,
        *, mode: Mode | str = Mode.DARWIN, seed: int = 0, local_steps: int = 10,
        comparison_seconds: float | None = None,
    ):
        if comparison_seconds is not None:
            if not isfinite(comparison_seconds) or comparison_seconds <= 0:
                raise ValueError("Comparison time must be finite and positive")
            if threshold is not None:
                raise ValueError("Early stopping cannot be used with timed comparisons")
        self.comparison_seconds = comparison_seconds
        if not initial_population or max_generations < 0 or local_steps < 0:
            raise ValueError("Invalid population size, generation count or local search steps")
        if not 0 <= mutation_probability <= 1 or not 0 <= crossover_probability <= 1:
            raise ValueError("Probabilities must be between 0 and 1")
        if selection_type not in (self.SELECTION_TYPE_ROULETTE_WHEEL, self.SELECTION_TYPE_TOURNAMENT):
            raise ValueError("Unknown selection type")
        first = initial_population[0]
        if any((p.hp, p.dimension) != (first.hp, first.dimension) for p in initial_population):
            raise ValueError("All individuals must share the same sequence and dimension")
        self.initial = [p.copy() for p in initial_population]
        self.mode = Mode(mode)
        self.seed = seed
        self.local_steps = local_steps
        self.threshold = threshold
        self.max_generations = max_generations
        self.mutation_probability = mutation_probability
        self.crossover_probability = crossover_probability
        self.selection_type = selection_type

    def _score(self, fold: HP) -> int | None:
        contacts = fold.get_contacts()
        self.evaluations += 1
        if contacts is not None and contacts > self.best_contacts:
            # 発見解は遺伝用の構造から分離し、局所探索の途中の改善も記録する。
            self.best_contacts = contacts
            self.best = fold.copy()
            self.improvements.append(dict(
                generation=self.generation, seconds=perf_counter() - self.started,
                evaluations=self.evaluations, contacts=contacts, points=fold.array.tolist(),
            ))
        return contacts

    def _evaluate(self, fold: HP) -> Individual:
        before = self._score(fold)
        if before is None:
            raise ValueError("Invalid fold in population")
        improved, after = fold, before
        if self.mode != Mode.DARWIN:
            for _ in range(self.local_steps):
                candidate = rotate_tail(improved, self.learning_rng)
                score = self._score(candidate)
                if score is not None and score > after:
                    improved, after = candidate, score
        inherited = improved if self.mode == Mode.LAMARCK else fold
        return Individual(inherited, before, after)

    def _select(self) -> HP:
        if self.selection_type == self.SELECTION_TYPE_ROULETTE_WHEEL:
            weights = [individual.after + 1 for individual in self.population]
            return self.rng.choices(self.population, weights=weights)[0].inherited
        participants = self.rng.sample(self.population, min(3, len(self.population)))
        return max(participants, key=lambda p: p.after).inherited

    def _to_next_generation(self):
        # エリートの評価値を保ち、同じ個体を再学習させない。
        size = len(self.population)
        next_population = [max(self.population, key=lambda p: p.after)]
        while len(next_population) < size:
            a, b = self._select(), self._select()
            if self.rng.random() < self.crossover_probability:
                children = crossover(a, b, self.rng)
            else:
                children = a.copy(), b.copy()
            for child in children[:size - len(next_population)]:
                if self.rng.random() < self.mutation_probability:
                    child = feasible_or_copy(rotate_tail(child, self.rng), child)
                next_population.append(self._evaluate(child))
        self.population = next_population

    def run_algorithm(self) -> HP:
        # 局所探索の有無によって交叉・突然変異の乱数列がずれないようにする。
        self.rng = Random(f"ga:{self.seed}")
        self.learning_rng = Random(f"learning:{self.seed}")
        self.best_contacts = -1
        self.evaluations = 0
        self.improvements = []
        self.history = []
        self.started = perf_counter()
        self.generation = 0
        while True:
            if self.generation == 0:
                self.population = [self._evaluate(fold) for fold in self.initial]
            else:
                self._to_next_generation()
            self.history.append(dict(
                generation=self.generation, seconds=perf_counter() - self.started,
                evaluations=self.evaluations, best_contacts=self.best_contacts,
                before=[p.before for p in self.population],
                after=[p.after for p in self.population],
            ))
            if self.threshold is not None and self.best_contacts >= self.threshold:
                break
            # 世代・時間の両方の比較点を通過するまで探索を続ける。
            if self.generation >= self.max_generations and (
                self.comparison_seconds is None
                or self.history[-1]["seconds"] >= self.comparison_seconds
            ):
                break
            self.generation += 1
        return self.best

    def comparison(self) -> dict:
        """各比較点までの最良解。時間境界をまたぐ世代では個々の更新時刻を使う。"""
        if self.comparison_seconds is None:
            raise ValueError("No comparison time configured")
        return {
            "by_time": next((u for u in reversed(self.improvements)
                             if u["seconds"] <= self.comparison_seconds), None),
            "by_generation": next(u for u in reversed(self.improvements)
                                  if u["generation"] <= self.max_generations),
        }
