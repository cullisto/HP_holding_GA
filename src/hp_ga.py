"""2次元と3次元で共通の HP 格子モデル用 GA。"""

from dataclasses import dataclass
from enum import StrEnum
from itertools import combinations, product
from math import isfinite
from random import Random
from time import perf_counter

import numpy as np

if __package__:
    from .hp_scoring import count_contacts, reference_contacts
else:
    from hp_scoring import count_contacts, reference_contacts


class Backend(StrEnum):
    REFERENCE = "reference"
    PYTHON = "python"
    NUMBA = "numba"


class Mode(StrEnum):
    DARWIN = "darwin"
    BALDWIN = "baldwin"
    LAMARCK = "lamarck"


class LocalSearch(StrEnum):
    FIXED = "fixed"
    FIRST_IMPROVEMENT = "first-improvement"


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
    plane = rng.choice(list(combinations(range(fold.dimension), 2)))
    turns = rng.randrange(1, 4)
    return rotate_at(fold, pivot, plane, turns)


def rotate_at(fold: HP, pivot: int, plane: tuple[int, int], turns: int) -> HP:
    """乱択と全列挙で共通の末尾回転。元の座標は変更しない。"""
    i, j = plane
    points = fold.array.copy()
    tail = points[pivot + 1:]
    x = tail[:, i] - points[pivot, i]
    y = tail[:, j] - points[pivot, j]
    for _ in range(turns):
        x, y = -y, x
    tail[:, i] = points[pivot, i] + x
    tail[:, j] = points[pivot, j] + y
    return fold.with_points(points)


def pivot_neighbors(fold: HP):
    """支点、座標平面、90度単位の回転数の順で全指定を1回ずつ試す。"""
    for pivot, plane, turns in product(
        range(1, len(fold.hp) - 1), combinations(range(fold.dimension), 2), range(1, 4)
    ):
        yield rotate_at(fold, pivot, plane, turns)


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
        *, mode: Mode | str = Mode.DARWIN, seed: int = 0, local_steps: int | None = None,
        local_search: LocalSearch | str = LocalSearch.FIXED,
        backend: Backend | str = Backend.NUMBA,
        comparison_seconds: float | None = None,
    ):
        if comparison_seconds is not None:
            if not isfinite(comparison_seconds) or comparison_seconds <= 0:
                raise ValueError("Comparison time must be finite and positive")
            if threshold is not None:
                raise ValueError("Early stopping cannot be used with timed comparisons")
        self.comparison_seconds = comparison_seconds
        self.local_search = LocalSearch(local_search)
        if self.local_search == LocalSearch.FIXED and local_steps is None:
            local_steps = 10
        if self.local_search == LocalSearch.FIRST_IMPROVEMENT and local_steps is not None:
            raise ValueError("Use --local-steps only with --local-search fixed")
        if not initial_population or max_generations < 0 or (local_steps is not None and local_steps < 0):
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
        self.backend = Backend(backend)
        self.workspace = None
        # 実験配列には密な格子を使う。長鎖・特殊な整数型などは疎な格子で扱う。
        if (self.backend == Backend.NUMBA and 0 < len(first.hp) <= 64
                and all(p.array.shape == (len(first.hp), first.dimension)
                        and p.array.dtype == np.int64 and p.array.flags.c_contiguous
                        and p.array.min() >= -(1 << 60) and p.array.max() <= 1 << 60
                        for p in self.initial)):
            if __package__:
                from .hp_numba import Workspace
            else:
                from hp_numba import Workspace
            self.workspace = Workspace(first.hp, first.dimension,
                                       self.local_search == LocalSearch.FIRST_IMPROVEMENT
                                       and self.mode != Mode.DARWIN)

    def _score(self, fold: HP) -> int | None:
        if self.workspace is not None:
            contacts = self.workspace.contacts(fold.array)
        elif self.backend == Backend.REFERENCE:
            contacts = reference_contacts(fold.array, fold.hp, fold.dimension)
        else:
            contacts = fold.get_contacts()
        self.evaluations += 1
        self._record(fold, contacts)
        return contacts

    def _record(self, fold, contacts):
        if contacts is not None and contacts > self.best_contacts:
            # 発見解は遺伝用の構造から分離し、局所探索の途中の改善も記録する。
            self.best_contacts = contacts
            self.best = fold.copy()
            self.improvements.append(dict(
                generation=self.generation, seconds=perf_counter() - self.started,
                evaluations=self.evaluations, contacts=contacts, points=fold.array.tolist(),
            ))

    def _evaluate(self, fold: HP) -> Individual:
        before = self._score(fold)
        if before is None:
            raise ValueError("Invalid fold in population")
        improved, after = fold, before
        if self.mode == Mode.DARWIN:
            return Individual(fold, before, before)
        if self.local_search == LocalSearch.FIRST_IMPROVEMENT:
            improved, after = self._first_improvement(fold, before)
        else:
            for _ in range(self.local_steps):
                candidate = rotate_tail(improved, self.learning_rng)
                score = self._score(candidate)
                if score is not None and score > after:
                    improved, after = candidate, score
        inherited = improved if self.mode == Mode.LAMARCK else fold
        return Individual(inherited, before, after)

    def _first_improvement(self, fold: HP, contacts: int) -> tuple[HP, int]:
        """厳密に改善するたびに、新しい構造の回転を先頭から調べ直す。"""
        if self.workspace is not None:
            while True:
                points, score, attempts = self.workspace.improve(fold.array, contacts)
                self.evaluations += attempts
                if score == contacts:
                    return fold, contacts
                fold, contacts = fold.with_points(points), score
                self._record(fold, contacts)
        while True:
            for candidate in pivot_neighbors(fold):
                score = self._score(candidate)
                if score is not None and score > contacts:
                    fold, contacts = candidate, score
                    break
            else:
                return fold, contacts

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

    def checkpoint(self):
        """世代末の状態。遺伝する座標と学習後の評価値を別々に残す。"""
        return dict(history=self.history, improvements=self.improvements,
                    inherited=[p.inherited.array.tolist() for p in self.population],
                    rng=self.rng.getstate(), learning_rng=self.learning_rng.getstate())

    def _restore(self, state):
        def restore_rng(rng, values):
            version, internal, gaussian = values
            rng.setstate((version, tuple(internal), gaussian))

        restore_rng(self.rng, state["rng"])
        restore_rng(self.learning_rng, state["learning_rng"])
        self.history = state["history"].copy()
        self.improvements = state["improvements"].copy()
        last, best = self.history[-1], self.improvements[-1]
        self.generation = last["generation"] + 1
        self.evaluations = last["evaluations"]
        self.best_contacts = best["contacts"]
        self.best = self.initial[0].with_points(best["points"])
        self.population = [
            Individual(fold.with_points(points), before, after)
            for fold, points, before, after in zip(
                self.initial, state["inherited"], last["before"], last["after"], strict=True)
        ]
        if (self.generation != len(self.history) or last["best_contacts"] != self.best_contacts
                or self.best.get_contacts() != self.best_contacts
                or any(p.inherited.get_contacts() != (p.after if self.mode == Mode.LAMARCK else p.before)
                       for p in self.population)):
            raise ValueError("Invalid checkpoint")

    def run_algorithm(self, *, resume=None, save_checkpoint=None, checkpoint_seconds=300) -> HP:
        # 局所探索の有無によって交叉・突然変異の乱数列がずれないようにする。
        self.rng = Random(f"ga:{self.seed}")
        self.learning_rng = Random(f"learning:{self.seed}")
        self.best_contacts = -1
        self.evaluations = 0
        self.improvements = []
        self.history = []
        self.generation = 0
        if resume is not None:
            self._restore(resume)
        elapsed = self.history[-1]["seconds"] if self.history else 0
        next_save = elapsed + checkpoint_seconds
        self.started = perf_counter() - elapsed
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
            # 時間比較が終わるまで保存しない。保存処理と中断中の時間は計測から除く。
            elapsed = self.history[-1]["seconds"]
            if (save_checkpoint is not None and elapsed >= next_save
                    and elapsed >= (self.comparison_seconds or 0)):
                save_checkpoint(self.checkpoint())
                next_save = elapsed + checkpoint_seconds
                self.started = perf_counter() - elapsed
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
