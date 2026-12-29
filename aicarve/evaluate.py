"""Cham diem ket qua carving theo ba luat so khop.

Bai cua Gernot (arXiv 2612.13225, 12/2026) cho thay doi luat so khop thi doi
luon thu hang cong cu, nen o day moi bang deu ghi ro dang dung luat nao, va
luon bao precision cung khoi luong ghi ra ben canh recall.

Cach gan ket qua ve tep that: dua vao vi tri byte, dung nhu cach bai do lam.
Mot ket qua duoc quy cho tep nao co doan dau tien bat dau dung tai offset cua
header. Khong khop offset nao thi tinh la duong tinh gia.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from .carver import Carved
from .validators import validate

RULES = ("exact", "cover90", "decodable")


@dataclass
class Score:
    rule: str
    recall: float
    precision: float
    matched: int
    n_truth: int
    n_output: int


def coverage(carved: bytes, truth: bytes) -> float:
    """Ty le byte cua tep that xuat hien dung vi tri trong ket qua carve."""
    if not truth:
        return 0.0
    n = min(len(carved), len(truth))
    if n == 0:
        return 0.0
    same = sum(1 for i in range(0, n, 1) if carved[i] == truth[i])
    return same / len(truth)


def fast_coverage(carved: bytes, truth: bytes) -> float:
    import numpy as np

    if not truth or not carved:
        return 0.0
    n = min(len(carved), len(truth))
    a = np.frombuffer(carved[:n], dtype=np.uint8)
    b = np.frombuffer(truth[:n], dtype=np.uint8)
    return float((a == b).sum()) / len(truth)


def evaluate(outputs: list[Carved], truth: dict, img: bytes,
             target_types: tuple[str, ...]) -> dict:
    files = [f for f in truth["files"] if f["type"] in target_types]
    by_offset = {f["extents"][0][0]: f for f in files}

    # gan mot doi mot: moi tep that giu ket qua tot nhat tro toi no
    best: dict[int, tuple[Carved, bytes, float]] = {}
    unattributed = 0
    total_written = 0
    for c in outputs:
        total_written += len(c.data)
        tf = by_offset.get(c.header_offset)
        if tf is None or tf["type"] != c.ftype:
            unattributed += 1
            continue
        blob = b"".join(img[o:o + l] for o, l in tf["extents"])
        cov = fast_coverage(c.data, blob)
        key = c.header_offset
        if key not in best or cov > best[key][2]:
            best[key] = (c, blob, cov)

    scores: dict[str, Score] = {}
    per_type: dict[str, dict[str, dict]] = {r: {} for r in RULES}
    frag_split: dict[str, dict[str, dict]] = {r: {} for r in RULES}

    for rule in RULES:
        matched = 0
        tally: dict[str, list[int]] = {t: [0, 0] for t in target_types}
        frag: dict[str, list[int]] = {"lien khoi": [0, 0], "phan manh": [0, 0]}
        for f in files:
            key = f["extents"][0][0]
            bucket = "lien khoi" if f["fragments"] == 1 else "phan manh"
            tally[f["type"]][1] += 1
            frag[bucket][1] += 1
            got = best.get(key)
            if got is None:
                continue
            c, blob, cov = got
            if rule == "exact":
                ok = (hashlib.sha256(c.data).hexdigest() == f["sha256"])
            elif rule == "cover90":
                ok = cov >= 0.90
            else:
                ok = cov >= 0.50 and validate(c.ftype, c.data)
            if ok:
                matched += 1
                tally[f["type"]][0] += 1
                frag[bucket][0] += 1
        n_out = len(outputs)
        scores[rule] = Score(rule, matched / len(files) if files else 0.0,
                             matched / n_out if n_out else 0.0,
                             matched, len(files), n_out)
        per_type[rule] = {t: {"matched": v[0], "total": v[1],
                              "recall": v[0] / v[1] if v[1] else 0.0}
                          for t, v in tally.items()}
        frag_split[rule] = {k: {"matched": v[0], "total": v[1],
                                "recall": v[0] / v[1] if v[1] else 0.0}
                            for k, v in frag.items()}

    return {
        "n_truth": len(files),
        "n_output": len(outputs),
        "unattributed": unattributed,
        "written_bytes": total_written,
        "written_ratio": total_written / truth["image_bytes"],
        "scores": {r: vars(s) for r, s in scores.items()},
        "per_type": per_type,
        "fragmentation": frag_split,
    }
