"""HP構造のSVG描画。保存した試行は python -m src.fold_plot で再描画できる。"""

import argparse
import gzip
import json
from html import escape
from math import cos, radians, sin
from pathlib import Path

import numpy as np

from .hp_scoring import reference_contacts


INK, H, P, CONTACT = "#19344c", "#155363", "#f5fafb", "#c54c1b"
W, HEIGHT = 600, 556


def _geometry(hp, points):
    xyz = np.asarray(points)
    if not hp or set(hp) - {"H", "P"} or xyz.ndim != 2:
        raise ValueError("HP配列と格子座標を指定してください")
    score = reference_contacts(xyz, hp, xyz.shape[1])
    if score is None:
        raise ValueError("座標の次元・長さ・整数型・鎖の連結・重複を確認してください")
    # Python整数のまま原点を引き、座標の符号・精度による差を防ぐ。
    coords = xyz.tolist()
    centered = [tuple(a-b for a, b in zip(row, coords[0])) for row in coords]
    pairs = []
    for i, p in enumerate(centered):
        if hp[i] == "H":
            for j in range(i+2, len(hp)):
                if hp[j] == "H" and sum(abs(a-b) for a, b in zip(p, centered[j])) == 1:
                    pairs.append((i, j))
    if len(pairs) != score:
        raise ValueError("描画する接触数が採点結果と一致しません")
    return np.array(centered, dtype=float), pairs


def _project(points, angle):
    az, el = map(radians, angle)
    matrix = np.array([[-sin(az), cos(az), 0],
                       [-cos(az)*sin(el), -sin(az)*sin(el), cos(el)],
                       [cos(az)*cos(el), sin(az)*cos(el), sin(el)]])
    return points @ matrix.T


def _layout(points, angle, edges):
    if points.shape[1] == 2:
        if angle is not None:
            raise ValueError("視点指定は3次元のみです")
        candidates = [np.column_stack((points, np.zeros(len(points))))]
    elif angle is not None:
        candidates = [_project(points, angle)]
    else:
        candidates = (_project(points, (az, el)) for az in range(15, 180, 15)
                      for el in (18, 27, 37, 53, 65))
    # 正射影で残基が重なりにくく、他の結合が残基の裏を通りにくい方向を選ぶ。
    best = None
    best_quality = -1
    for projected in candidates:
        xy = projected[:, :2]
        dx, dy = np.ptp(xy, axis=0)
        scale = min(480/max(dx, 1), 348/max(dy, 1))
        pos = (xy - (xy.min(axis=0)+xy.max(axis=0))/2) * [scale, -scale] + [300, 286]
        spacing = scale
        if points.shape[1] == 3 and len(pos) > 1:
            delta = pos[:, None] - pos[None, :]
            distances = np.sum(delta**2, axis=2)
            np.fill_diagonal(distances, np.inf)
            spacing = float(np.sqrt(distances.min()))
        quality = spacing
        if points.shape[1] == 3 and len(pos) > 1 and angle is None:
            start, end = np.asarray(edges).T
            v = pos[end] - pos[start]
            d = pos[:, None] - pos[start]
            t = (d*v).sum(axis=2) / (v*v).sum(axis=1)
            squared = ((d - t[:, :, None]*v)**2).sum(axis=2)
            blocked = (t > 0.001) & (t < 0.999) & (squared < (spacing*0.38)**2)
            quality /= 1 + 0.12 * blocked.sum()
        if quality > best_quality:
            best_quality = quality
            best = spacing, pos, projected[:, 2]
    if best is None or best[0] < 1e-6:
        raise ValueError("投影で残基が重なります。別の視点を指定してください")
    return best


def _text(x, y, s, size, color=INK, bold=False, anchor="start"):
    return (f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}" font-size="{size:.2f}" '
            f'font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(s))}</text>')


def _line(a, b, color, width, extra=""):
    return (f'<line x1="{a[0]:.2f}" y1="{a[1]:.2f}" x2="{b[0]:.2f}" y2="{b[1]:.2f}" '
            f'stroke="{color}" stroke-width="{width:.2f}" {extra}/>')


def _circle(x, y, r, kind):
    color = H if kind == "H" else P
    return (f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{color}" '
            f'stroke="{H}" stroke-width="{min(2, r/6):.2f}"/>')


def fold_svg(hp, points, *, title=None, subtitle="", target=None, numbers=True, angle=None):
    """有効な2D/3D格子のSVG文字列を返す。targetは目標接触数、angleは方位・仰角（度）。"""
    xyz, contacts = _geometry(hp, points)
    dim = xyz.shape[1]
    edges = [(i, i+1) for i in range(len(hp)-1)] + contacts
    spacing, xy, depth = _layout(xyz, angle, edges)
    r = min(19, spacing*0.30)
    title = title or f"{dim}D  /  {len(hp)} residues"
    score = len(contacts)
    label = f"C = {score}" + (f" / {target}" if target is not None else "") + f"　 E = {-score}"
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{HEIGHT}" '
             f'viewBox="0 0 {W} {HEIGHT}">', f'<title>{escape(title)} · {label}</title>',
             f'<desc>{dim}D · {hp} · {escape(subtitle)}</desc>',
             '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="Arial, Yu Gothic, sans-serif">',
             _text(26, 37, title, 23, bold=True),
             _text(574, 37, label, 20, H, True, "end"),
             _text(26, 65, subtitle, 16, "#446176"),
             _line((26, 81), (574, 81), "#cedde1", 1.3)]
    if dim == 2:
        for axis in (0, 1):
            for coord in np.unique(xy[:, axis]):
                a, b = xy.min(axis=0)-r*1.4, xy.max(axis=0)+r*1.4
                a[axis] = b[axis] = coord
                parts.append(_line(a, b, "#dfebed", 1))
    for i, j in sorted(edges, key=lambda e: depth[e[0]]+depth[e[1]]):
        a, b = xy[i], xy[j]
        dist = np.linalg.norm(b-a)
        if dist <= 2*r:
            raise ValueError("投影で残基が重なります。別の視点を指定してください")
        inset = (b-a) * (r / dist)
        if j == i+1:
            style = 'class="backbone"'
            color, width = INK, min(5, r*0.34)
        else:
            dash = (dist - 2*r) / (2 * max(2, round((dist - 2*r)/13)) - 0.6)
            style = f'class="contact" stroke-dasharray="{1.4*dash:.2f} {0.6*dash:.2f}"'
            color, width = CONTACT, min(4, r*0.28)
        if dim == 3:
            parts.append(_line(a+inset, b-inset, "white", width + 3))
        parts.append(_line(a+inset, b-inset, color, width, style))
    for i in np.argsort(depth):
        x, y = xy[i]
        parts.append(f'<g class="residue"><title>{hp[i]}{i+1}</title>')
        parts.append(_circle(x, y, r, hp[i]))
        if numbers:
            size = r * (0.94 if i < 99 else 0.69)
            parts.append(_text(x, y+size*0.35, i+1, size, "white" if hp[i]=="H" else INK,
                               True, "middle"))
        parts.append('</g>')
    parts.extend([_line((26, 493), (574, 493), "#cedde1", 1.3),
                  _circle(47, 524, 10, "H"), _text(66, 530, "H", 18, bold=True),
                  _circle(122, 524, 10, "P"), _text(141, 530, "P", 18, bold=True),
                  _line((207, 524), (252, 524), INK, 4), _text(264, 530, "Backbone", 17),
                  _line((410, 524), (456, 524), CONTACT, 4, 'stroke-dasharray="9 4"'),
                  _text(468, 530, "H–H contact", 17), "</g></svg>"])
    return "\n".join(parts)


def save_fold(hp, points, path, **options):
    """fold_svg の結果をSVGファイルに保存する。"""
    path = Path(path)
    if path.suffix.lower() != ".svg":
        raise ValueError("出力先の拡張子は .svg にしてください")
    svg = fold_svg(hp, points, **options)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(svg, encoding="utf-8")
    return path


def trial_svg(path, *, mode=None, by="last", **options):
    """src.main、src.experiment、diversity_pilot の保存記録から1試行を描く。"""
    path = Path(path)
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    meta = data.get("meta", data.get("conditions", data))
    if "results" in data:
        if mode is None and len(data["results"]) != 1:
            raise ValueError("複数の手法があります。--mode を指定してください")
        mode = mode or next(iter(data["results"]))
        data = data["results"][mode]
    else:
        if mode is not None and mode != meta["mode"]:
            raise ValueError("試行のGAと指定手法が異なります")
        mode = meta["mode"]
    if by == "last":
        event = data["improvements"][-1]
    elif by in ("time", "generation") and "comparison" in data:
        event = data["comparison"][f"by_{by}"]
    else:
        raise ValueError("指定した比較時点の記録がありません")
    if event is None:
        raise ValueError("指定時点までの有効な構造がありません")
    hp, dim = meta["sequence"], meta["dimension"]
    if reference_contacts(np.asarray(event["points"]), hp, dim) != event["contacts"]:
        raise ValueError("保存された接触数と座標が一致しません")
    search = meta.get("local_search", "fixed")
    method = mode.capitalize()
    if mode != "darwin":
        method += " / " + ("first improvement" if search == "first-improvement"
                           else f'fixed {meta["local_steps"]}')
    name = meta.get("name", f"{len(hp)} residues")
    options.setdefault("title", f"{name}   ·   {dim}D")
    options.setdefault("subtitle", f'{method}     ·     Seed {meta["seed"]}     ·     Gen. {event["generation"]}')
    options.setdefault("target", meta.get("target"))
    return fold_svg(hp, event["points"], **options)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("darwin", "baldwin", "lamarck"))
    parser.add_argument("--by", choices=("last", "time", "generation"), default="last")
    parser.add_argument("--angle", type=float, nargs=2, metavar=("AZ", "EL"))
    parser.add_argument("--no-numbers", action="store_true")
    args = parser.parse_args()
    try:
        svg = trial_svg(args.record, mode=args.mode, by=args.by, angle=args.angle,
                        numbers=not args.no_numbers)
        if args.output.suffix.lower() != ".svg":
            parser.error("出力先の拡張子は .svg にしてください")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(svg, encoding="utf-8")
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))
