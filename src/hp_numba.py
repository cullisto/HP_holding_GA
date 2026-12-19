"""HP 配列ごとに作業用の格子を使い回す。探索の順序と乱数は変更しない。"""

import numpy as np
from numba import njit


@njit(cache=True)
def score(points, is_h, grid, placed):
    """先頭座標を原点に移す。格子は空き 0、P は -1、H は 1。無効なら -1。"""
    n, dim = points.shape
    side = 2*n + 3
    plane = side * side
    contacts = used = 0
    px = py = pz = 0
    for i in range(n):
        x = points[i, 0] - points[0, 0]
        y = points[i, 1] - points[0, 1]
        z = points[i, 2] - points[0, 2] if dim == 3 else 0
        # 到達可能な座標は原点から各軸で最大 n-1。外側の空き1層も確保。
        if x < -n or x > n or y < -n or y > n or z < -n or z > n:
            contacts = -1
            break
        if i and abs(x - px) + abs(y - py) + abs(z - pz) != 1:
            contacts = -1
            break
        k = (x+n+1) + side*(y+n+1)
        if dim == 3:
            k += plane*(z+n+1)
        if grid[k]:
            contacts = -1
            break
        if is_h[i]:
            contacts += (grid[k-1] == 1) + (grid[k+1] == 1)
            contacts += (grid[k-side] == 1) + (grid[k+side] == 1)
            if dim == 3:
                contacts += (grid[k-plane] == 1) + (grid[k+plane] == 1)
            if i and is_h[i-1]:
                contacts -= 1
        grid[k] = 1 if is_h[i] else -1
        placed[used] = k
        used += 1
        px, py, pz = x, y, z

    # 無効候補も含め、書き込んだ格子点だけを消す。
    for i in range(used):
        grid[placed[i]] = 0
    return contacts


@njit(cache=True)
def first_better(points, before, is_h, grid, placed):
    """最初の厳密な改善で Python に戻り、発見時刻と累積採点回数を記録する。"""
    n, dim = points.shape
    candidate = points.copy()
    attempts = 0
    for pivot in range(1, n-1):
        for a in range(dim-1):
            for b in range(a+1, dim):
                candidate[:, :] = points
                for _ in range(3):
                    # 同じ平面で90度ずつ回し、90、180、270度を順に試す。
                    for i in range(pivot+1, n):
                        x = candidate[i, a] - points[pivot, a]
                        y = candidate[i, b] - points[pivot, b]
                        candidate[i, a] = points[pivot, a] - y
                        candidate[i, b] = points[pivot, b] + x
                    value = score(candidate, is_h, grid, placed)
                    attempts += 1
                    if value > before:
                        return candidate, value, attempts
    return points, before, attempts


class Workspace:
    """GA単位で確保し、他の試行と共有しない。大きな格子にはPython版を使う。"""

    def __init__(self, hp, dim, exhaustive):
        self.is_h = np.array([c == "H" for c in hp], dtype=np.bool_)
        self.grid = np.zeros((2*len(hp)+3)**dim, dtype=np.int8)
        self.placed = np.empty(len(hp), dtype=np.int64)
        # JIT 初回のコンパイルとキャッシュの読み込みは探索の計測開始前に済ませる。
        sample = np.zeros((1, dim), dtype=np.int64)
        score(sample, self.is_h, self.grid, self.placed)
        if exhaustive:
            first_better(sample, 0, self.is_h, self.grid, self.placed)

    def contacts(self, points):
        result = score(points, self.is_h, self.grid, self.placed)
        return result if result >= 0 else None

    def improve(self, points, before):
        return first_better(points, before, self.is_h, self.grid, self.placed)
