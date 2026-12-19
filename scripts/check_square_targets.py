"""短い2D配列の文献値以上の構造を分枝限定で数える。始点・最初の向きを固定。"""

import json

import numpy as np
from numba import njit

from scripts.diversity_pilot import CASES, EXTRA_25, ROOT
from src.hp_scoring import reference_contacts


@njit
def count(depth, grid, offsets, h, path, contacts, open0, open1, future, target, hist, example):
    # どの新接触も、未配置のHを少なくとも1個、両パリティのHを各1個消費する。
    f0, f1 = future[depth, 0], future[depth, 1]
    if contacts + min(f0+f1, f0+open0, f1+open1) < target:
        return
    if depth == len(path):
        if hist[contacts] < example.shape[1]:
            example[contacts, hist[contacts], :] = path
        hist[contacts] += 1
        return
    last = path[depth-1]
    for move in offsets:
        site = last + move
        if grid[site] != 0:
            continue
        # 鎖上の直前の点はあらかじめ接触枠から差し引いている。
        used, hh = 0, 0
        for step in offsets:
            neighbor = site + step
            if neighbor == last:
                continue
            occupied = grid[neighbor]
            if occupied:
                used += 1
                hh += occupied == 1
        free = 2 + (depth == len(path)-1) - used if h[depth] else 0
        next0 = open0 + (free if depth % 2 == 0 else -hh)
        next1 = open1 + (free if depth % 2 == 1 else -hh)
        grid[site] = 1 if h[depth] else -1
        path[depth] = site
        count(depth+1, grid, offsets, h, path, contacts + (hh if h[depth] else 0),
              next0, next1, future, target, hist, example)
        grid[site] = 0


def solve(hp, target, *, keep=1):
    n = len(hp)
    if not 2 <= n <= 25:
        raise ValueError(n)
    # 末端にPの多い向きで探索しても、鎖の順序を戻せば構造は一対一で対応する。
    reverse = hp[:n//2].count("H") < hp[-(n//2):].count("H")
    h = np.array([c == "H" for c in (hp[::-1] if reverse else hp)])
    future = np.zeros((n+1, 2), dtype=np.int64)
    for i in reversed(range(n)):
        future[i] = future[i+1]
        if h[i]:
            future[i, i%2] += 2 + int(i == 0 or i == n-1)
    width = n*2+3
    grid = np.zeros(width**2, dtype=np.int8)
    path = np.zeros(n, dtype=np.int32)
    path[0] = width**2//2
    path[1] = path[0]+1
    grid[path[:2]] = np.where(h[:2], 1, -1)
    hist = np.zeros(2*n+1, dtype=np.int64)
    if keep < 1:
        raise ValueError(keep)
    example = np.zeros((2*n+1, keep, n), dtype=np.int32)
    count(2, grid, np.array([1,-1,width,-width]), h, path, 0,
          int(3*h[0]), int((2+int(n==2))*h[1]), future, target, hist, example)
    if not hist.any():
        raise ValueError(f"Unreachable target: {hp}, {target}")
    best = int(np.flatnonzero(hist)[-1])
    witnesses = []
    for path in example[best, :hist[best]]:
        points = np.column_stack((path % width, path // width)) - width//2
        if reverse:
            points = points[::-1] - points[-1]
            x, y = points[1]
            points = points @ np.array([[x, -y], [y, x]])
        if reference_contacts(points, hp, 2) != best:
            raise ValueError("Invalid witness")
        witnesses.append(points.tolist())
    result = dict(best=best, count=int(hist[best]), example=witnesses[0])
    if keep > 1:
        result["examples"] = witnesses
        if best > target:
            result["near"] = int(hist[best - 1])
    return result


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    results = {}
    for name, dim, hp, target in CASES + EXTRA_25:
        if dim != 2 or len(hp) > 25:
            continue
        result = solve(hp, target)
        print(name, target, result["best"], result["count"], flush=True)
        if result["best"] != target:
            raise ValueError(name)
        results[name] = result
        (ROOT / "targets.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
