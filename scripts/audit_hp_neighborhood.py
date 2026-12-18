"""予備実験の局所最適性を調べる。ルートから python -m scripts.audit_hp_neighborhood"""

import json
from itertools import combinations, product
from pathlib import Path

from src.hp_ga import GeneticAlgorithm, HP2D, HP3D, initial_population, rotate_tail


class FixedRotation:
    """rotate_tail の乱択を、指定した支点・平面・回転数に固定する。"""

    def __init__(self, pivot, plane, turns):
        self.numbers = iter((pivot, turns))
        self.plane = plane

    def randrange(self, start, stop):
        n = next(self.numbers)
        assert start <= n < stop
        return n

    def choice(self, planes):
        assert self.plane in planes
        return self.plane


def pivots(fold):
    for args in product(range(1, len(fold.hp) - 1),
                        combinations(range(fold.dimension), 2), range(1, 4)):
        yield rotate_tail(fold, FixedRotation(*args))


def short_segments(fold, size):
    # 固定側から連続1〜2残基を置き直す。先頭を含むときは逆向きに伸ばす。
    # 反対側との連結と重複は採点時に確認。指定した個数の残基が全て動く場合だけ返す。
    directions = list(product(range(fold.dimension), (-1, 1)))
    for start in range(len(fold.hp) - size + 1):
        step = 1 if start else -1
        indices = range(start, start + size) if start else reversed(range(size))
        indices = tuple(indices)
        for moves in product(directions, repeat=size):
            candidate = fold.copy()
            for i, (axis, sign) in zip(indices, moves):
                candidate.array[i] = candidate.array[i - step]
                candidate.array[i, axis] += sign
                if (candidate.array[i] == fold.array[i]).all():
                    break
            else:
                yield candidate


def can_improve(fold, moves=pivots, *args):
    score = fold.get_contacts()
    assert score is not None
    return any((c := candidate.get_contacts()) is not None and c > score
               for candidate in moves(fold, *args))


def via_tie(fold):
    score = fold.get_contacts()
    return any((mid.array != fold.array).any() and mid.get_contacts() == score
               and can_improve(mid) for mid in pivots(fold))


def audit(dim, length):
    still_improvable = learned = direct = single = neutral = pair = either = 0
    for seed in range(3):
        prefix = f"{dim}d_{length}_{seed}"
        for mode in ("lamarck", "baldwin"):
            path = Path("output/pilot") / f"{prefix}_{mode}_10.json"
            record = json.loads(path.read_text(encoding="utf-8"))
            hp = record["sequence"]
            assert (record["dimension"], len(hp), record["seed"], record["mode"]) == (dim, length, seed, mode)
            assert (record["size"], record["local_steps"], record["max_generations"]) == (100, 10, 200)
            if mode == "lamarck":
                # 第0世代では両手法の学習結果が同じ。学習後の座標を保持する方で再現する。
                ga = GeneticAlgorithm(initial_population(hp, dim, 100, seed),
                                      mode=mode, seed=seed, max_generations=0, local_steps=10)
                ga.run_algorithm()
                for p in ga.population:
                    assert p.inherited.get_contacts() == p.after
                    learned += p.after > p.before
                    still_improvable += can_improve(p.inherited)
            for key in ("before", "after"):
                assert ga.history[0][key] == record["history"][0][key]

            best = record["improvements"][-1]
            fold = (HP2D if dim == 2 else HP3D)(best["points"], None, hp)
            assert fold.get_contacts() == best["contacts"] == record["history"][200]["best_contacts"]
            if can_improve(fold):
                direct += 1
            else:
                one = can_improve(fold, short_segments, 1)
                two = can_improve(fold, short_segments, 2)
                single += one
                pair += two
                either += one or two
                neutral += via_tie(fold)
    print(dim, length, learned, still_improvable, direct, single, pair, either, neutral, flush=True)


def generation_stats():
    # 第1世代以降は先頭がエリート。学習機会のあった新規個体だけを数える。
    print("dim mode generations n improved mean_before")
    for d, mode in product((2, 3), ("baldwin", "lamarck")):
        paths = sorted(Path("output/pilot").glob(f"{d}d_*_{mode}_10.json"))
        assert len(paths) == 9
        histories = [json.loads(p.read_text(encoding="utf-8"))["history"] for p in paths]
        for start in (1, 151):
            improved = before = n = 0
            for history in histories:
                for row in history[start:start + 50]:
                    for a, b in zip(row["before"][1:], row["after"][1:], strict=True):
                        improved += b > a
                        before += a
                        n += 1
            assert n == 9 * 50 * 99
            print(d, mode, f"{start}-{start + 49}", n, improved, round(before / n, 2))


if __name__ == "__main__":
    print("dim length gen0_learned gen0_improvable best_pivot blocked_single blocked_pair blocked_either blocked_tie_pivot")
    for d, n in product((2, 3), (20, 36, 48)):
        audit(d, n)
    generation_stats()
