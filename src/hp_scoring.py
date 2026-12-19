"""正方格子・単純立方格子での HP 配列の採点。"""

from typing import Optional

import numpy as np


def count_contacts(array: np.ndarray, hp: str, dimension: int) -> Optional[int]:
    """既に配置した残基との接触だけを数える。座標の辞書で平均 O(N)。"""
    if dimension not in (2, 3):
        raise ValueError("Only 2D and 3D lattices are supported")
    coords = np.asarray(array)
    if coords.shape != (len(hp), dimension) or not np.issubdtype(coords.dtype, np.integer):
        return None
    occupied = set()
    hydrophobic = set()
    contacts = 0
    # Python 整数で隣接判定し、符号なし整数や int64 の端でも差を正しく取る。
    for i, point in enumerate(coords.tolist()):
        x, y = point[:2]
        z = point[2] if dimension == 3 else 0
        key = x, y, z
        if key in occupied:
            return None
        if i and abs(x - px) + abs(y - py) + abs(z - pz) != 1:
            return None
        if hp[i] == "H":
            contacts += ((x-1, y, z) in hydrophobic) + ((x+1, y, z) in hydrophobic)
            contacts += ((x, y-1, z) in hydrophobic) + ((x, y+1, z) in hydrophobic)
            if dimension == 3:
                contacts += ((x, y, z-1) in hydrophobic) + ((x, y, z+1) in hydrophobic)
            if i and hp[i-1] == "H":
                contacts -= 1
            hydrophobic.add(key)
        occupied.add(key)
        px, py, pz = key
    return contacts


def reference_contacts(array: np.ndarray, hp: str, dimension: int) -> Optional[int]:
    """非連続な H–H 接触数を返す。重複・切断などの無効な構造は None。"""
    if dimension not in (2, 3):
        raise ValueError("Only 2D and 3D lattices are supported")
    coords = np.asarray(array)
    if coords.shape != (len(hp), dimension) or not np.issubdtype(coords.dtype, np.integer):
        return None

    # Python の整数にしてから差を取り、固定幅整数の桁あふれを防ぐ。
    points = coords.tolist()
    if len(set(map(tuple, points))) != len(points):
        return None

    contacts = 0
    for i, a in enumerate(points):
        for j in range(i + 1, len(points)):
            if j > i + 1 and (hp[i] != "H" or hp[j] != "H"):
                continue
            b = points[j]
            distance = abs(a[0] - b[0]) + abs(a[1] - b[1])
            if dimension == 3:
                distance += abs(a[2] - b[2])
            if j == i + 1:
                if distance != 1:
                    return None
            elif distance == 1:
                contacts += 1
    return contacts
