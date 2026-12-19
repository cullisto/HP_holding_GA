"""正方格子の18、20残基で自己回避歩行を全列挙し、基底状態数を検証する。"""

import json

import numpy as np
from numba import njit

from scripts.diversity_pilot import CASES, ROOT
from scripts.audit_hp_neighborhood import short_segments
from src.hp_ga import HP2D, pivot_neighbors
from src.hp_scoring import reference_contacts


@njit
def visit(depth, grid, moves, flags, path, ca, cb, hist, highest, example):
    if depth == len(path):
        hist[0, ca] += 1
        hist[1, cb] += 1
        for k in range(2):
            c = ca if k == 0 else cb
            if c > highest[k]:
                highest[k] = c
            if c == highest[k] and hist[k, c] <= example.shape[1]:
                example[k, hist[k, c]-1, :] = path
        return
    last = path[depth-1]
    for step in moves:
        new = last + step
        if grid[new] != 0:
            continue
        a, b = ca, cb
        # 既配置のHのうち、直前の残基以外の格子隣接点を数える。
        for offset in moves:
            neighbor = new + offset
            if neighbor != last:
                index = grid[neighbor]  # 空点は0、残基は1から数える
                a += flags[0, depth+1] * flags[0, index]
                b += flags[1, depth+1] * flags[1, index]
        path[depth] = new
        grid[new] = depth+1
        visit(depth+1, grid, moves, flags, path, a, b, hist, highest, example)
        grid[new] = 0


def enumerate_pair(hp1, hp2):
    """始点を原点、最初の結合を右に固定する。鏡像は区別する。"""
    n = len(hp1)
    if n != len(hp2) or n < 2 or n > 20:
        raise ValueError("Use two sequences of the same length from 2 to 20")
    width = 2*n + 3
    grid = np.zeros(width**2, dtype=np.int32)
    path = np.zeros(n, dtype=np.int32)
    path[0] = width**2 // 2
    path[1] = path[0]+1
    grid[path[:2]] = [1, 2]
    flags = np.array([[0] + [int(c == "H") for c in hp] for hp in (hp1, hp2)], dtype=np.int32)
    hist = np.zeros((2, 2*n+1), dtype=np.int64)
    highest = np.full(2, -1, dtype=np.int32)
    example = np.zeros((2, 16, n), dtype=np.int32)
    visit(2, grid, np.array([1, -1, width, -width]), flags, path, 0, 0, hist, highest, example)
    for k, hp in enumerate((hp1, hp2)):
        best = int(highest[k])
        optima = []
        for path in example[k, :hist[k, best]]:
            coords = np.column_stack((path % width, path // width)) - width//2
            if reference_contacts(coords, hp, 2) != best:
                raise ValueError("Incorrect witness")
            optima.append(coords.tolist())
        yield dict(sequence=hp, total=int(hist[k].sum()), best=best,
                   optimal=int(hist[k, best]), histogram=hist[k, :best+1].tolist(),
                   examples=optima)


def predecessors(result):
    """末尾回転の逆も末尾回転。全最適構造から逆向きに1手の構造を数える。"""
    if len(result["examples"]) != result["optimal"]:
        raise ValueError("All optimal conformations are required")
    by_score = [set() for _ in range(result["best"] + 1)]
    for points in result["examples"]:
        fold = HP2D(points, None, result["sequence"])
        for neighbor in pivot_neighbors(fold):
            c = neighbor.get_contacts()
            if c is not None:
                by_score[c].add(tuple(map(tuple, neighbor.array.tolist())))
    return [len(items) for items in by_score]


def normalized(points):
    """平行移動・回転で全列挙と同じ基準に戻す。鏡映はしない。"""
    coords = np.asarray(points) - np.asarray(points[0])
    x, y = coords[1]
    return tuple(map(tuple, (coords @ np.array([[x, -y], [y, x]])).tolist()))


def segment_predecessors(result):
    """同じく逆向きに、連続k残基すべての位置が変わる置き直しを調べる。"""
    if len(result["examples"]) != result["optimal"]:
        raise ValueError("All optimal conformations are required")
    for size in (1, 2, 3, 4):
        states = set()
        for points in result["examples"]:
            fold = HP2D(points, None, result["sequence"])
            for neighbor in short_segments(fold, size):
                if neighbor.get_contacts() == result["best"] - 1:
                    states.add(normalized(neighbor.array))
        yield states


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    toy = next(enumerate_pair("HPHPHPPH", "HHHHHHHH"))
    if toy["histogram"] != [415, 108, 18, 2]:
        raise ValueError(toy)
    results = {}
    for n in (18, 20):
        cases = [c for c in CASES if c[1] == 2 and len(c[2]) == n]
        for (name, _, hp, target), result in zip(cases, enumerate_pair(*(c[2] for c in cases)), strict=True):
            result["predecessors"] = predecessors(result)
            result["segment_counts"] = [len(s) for s in segment_predecessors(result)]
            if result["best"] != target:
                raise ValueError(name)
            print(name, target, result["best"], result["optimal"], result["total"],
                  result["predecessors"], flush=True)
            results[name] = result
    (ROOT / "exact.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
