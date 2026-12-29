"""Ba chien luoc carving dung chung mot khung do.

signature  carving theo chu ky, cat tu header toi footer, khong kiem chung.
           Day la cach Foremost va Scalpel lam o muc loi.
bgc        them fast object validation va bifragment gap carving cua Garfinkel:
           neu doan lien khoi khong hop le thi thu tach lam hai manh co khoang
           trong o giua.
ai         dung bo phan loai khoi de cham diem, roi beam search ghep nhieu manh.
           Xu ly duoc ca truong hop dao thu tu va ba manh tro len.
"""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .features import BLOCK, block_features, split_blocks
from .validators import FOOTER_TAIL, MAX_SIZE, SIGNATURES, validate

SECTOR = 512


@dataclass
class Carved:
    ftype: str
    data: bytes
    header_offset: int
    extents: list[tuple[int, int]]
    validated: bool


@dataclass
class Stats:
    validator_calls: int = 0
    headers: int = 0
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)


def scan_headers(img: bytes, step: int = SECTOR) -> list[tuple[int, str]]:
    """Tim moi vi tri canh sector co chu ky dau file."""
    found: list[tuple[int, str]] = []
    for ftype, (head, _) in SIGNATURES.items():
        start = 0
        while True:
            i = img.find(head, start)
            if i < 0:
                break
            if i % step == 0:
                found.append((i, ftype))
            start = i + 1
    found.sort()
    return found


def _footer_positions(img: bytes, ftype: str, start: int, limit: int) -> list[int]:
    """Vi tri ket thuc cua cac footer ung vien, tinh ca duoi footer."""
    _, foot = SIGNATURES[ftype]
    tail = FOOTER_TAIL[ftype]
    out, pos = [], start
    stop = min(len(img), start + limit)
    while True:
        i = img.find(foot, pos, stop)
        if i < 0:
            break
        out.append(i + tail)
        pos = i + 1
    return out


# ---------------------------------------------------------------- signature

def carve_signature(img: bytes, headers: list[tuple[int, str]],
                    max_per_header: int = 1) -> tuple[list[Carved], Stats]:
    st = Stats(headers=len(headers))
    out: list[Carved] = []
    for off, ftype in headers:
        ends = _footer_positions(img, ftype, off, MAX_SIZE[ftype])
        if not ends:
            continue
        for end in ends[:max_per_header]:
            data = img[off:end]
            out.append(Carved(ftype, data, off, [(off, len(data))], False))
    return out, st


# ---------------------------------------------------------------------- bgc

def carve_bgc(img: bytes, headers: list[tuple[int, str]], unit: int,
              max_gap_units: int = 8, budget: int = 1200
              ) -> tuple[list[Carved], Stats]:
    st = Stats(headers=len(headers))
    out: list[Carved] = []
    claimed: set[int] = set()

    for off, ftype in headers:
        if off // unit in claimed:
            continue
        ends = _footer_positions(img, ftype, off, MAX_SIZE[ftype])
        if not ends:
            continue
        spent = 0
        hit: Carved | None = None

        # 1. thu doan lien khoi truoc
        for end in ends:
            if spent >= budget:
                break
            data = img[off:end]
            st.validator_calls += 1
            spent += 1
            if validate(ftype, data):
                hit = Carved(ftype, data, off, [(off, len(data))], True)
                break

        # 2. khong duoc thi thu hai manh co khoang trong
        if hit is None:
            for end in ends:
                total = end - off
                if total <= unit or spent >= budget:
                    continue
                n_units = (total + unit - 1) // unit
                done = False
                for gap in range(1, max_gap_units + 1):
                    for s1 in range(1, min(n_units, 128)):
                        if spent >= budget:
                            done = True
                            break
                        cut = off + s1 * unit
                        second = cut + gap * unit
                        if second >= end:
                            break
                        data = img[off:cut] + img[second:end]
                        st.validator_calls += 1
                        spent += 1
                        if validate(ftype, data):
                            hit = Carved(ftype, data, off,
                                         [(off, cut - off), (second, end - second)],
                                         True)
                            done = True
                            break
                    if done:
                        break
                if hit is not None:
                    break

        if hit is not None:
            out.append(hit)
            for o, ln in hit.extents:
                for u in range(o // unit, (o + ln + unit - 1) // unit):
                    claimed.add(u)
    return out, st


# ----------------------------------------------------------------------- ai

class BlockModel:
    def __init__(self, path: Path):
        with Path(path).open("rb") as fh:
            blob = pickle.load(fh)
        self.clf = blob["clf"]
        self.classes: list[str] = blob["classes"]
        self.index = {c: i for i, c in enumerate(self.classes)}

    def unit_probs(self, img: bytes, unit: int) -> np.ndarray:
        """Xac suat moi loai cho tung unit, lay trung binh tren cac khoi 512 byte."""
        blocks = split_blocks(img, BLOCK)
        feats = block_features(blocks)
        probs = self.clf.predict_proba(feats)
        per_unit = unit // BLOCK
        n = len(probs) // per_unit
        return probs[:n * per_unit].reshape(n, per_unit, -1).mean(axis=1)


def _try_assembly(img: bytes, ftype: str, pieces: list[tuple[int, int]],
                  st: Stats) -> bytes | None:
    """Ghep cac doan lai, cat tai footer cuoi cung roi goi validator."""
    _, foot = SIGNATURES[ftype]
    tail = FOOTER_TAIL[ftype]
    data = b"".join(img[o:o + ln] for o, ln in pieces)
    i = data.rfind(foot)
    if i < 0:
        return None
    data = data[:i + tail]
    if len(data) < 64:
        return None
    st.validator_calls += 1
    return data if validate(ftype, data) else None


def carve_ai(img: bytes, headers: list[tuple[int, str]], unit: int,
             model: BlockModel, jump_cands: int = 24, window_units: int = 260,
             budget: int = 900, max_units: int = 512, locality: float = 0.35,
             max_cut: int = 80, neighbourhood: int = 16,
             cut_penalty: float = 0.8
             ) -> tuple[list[Carved], Stats]:
    """Carver hai pha, mo hinh chi dan duong o pha thu hai.

    Pha 1 di lien khoi tu header va kiem chung moi lan gap footer. Phan lon
    tep khong phan manh duoc cuu o day, khong ton mot lan goi mo hinh nao.
    Pha 1 chay het moi header truoc, roi pha 2 moi bat dau: neu de mot phuong
    an doan mo cua pha 2 chiem truoc cluster thi tep ma pha 1 cuu duoc tron
    ven se bi mat.

    Pha 2 chi chay cho header ma pha 1 bo cuoc. Moi phuong an la mot cap
    (cho cat manh dau, cluster bat dau manh sau). Thay vi duyet het nhu
    bifragment gap carving, danh sach duoc xep theo hai tin hieu:

      - xac suat cua dung loai tep tai cluster dich, do mo hinh cham
      - khoang cach toi cho cat, vi manh sau thuong nam gan manh dau

    Khac biet quan trong so voi BGC: dich nhay khong bat buoc nam sau manh
    dau, nen truong hop dao thu tu tren dia van xu ly duoc.
    """
    st = Stats(headers=len(headers))
    probs = model.unit_probs(img, unit)
    n_units = len(probs)
    claimed: set[int] = set()
    out: list[Carved] = []
    n_frag = 0

    def claim(ext: list[tuple[int, int]]) -> None:
        for o, ln in ext:
            for u in range(o // unit, (o + ln + unit - 1) // unit):
                claimed.add(u)

    # Danh dau truoc nhung cluster co chua footer cua tung loai. Khong lam
    # buoc nay thi moi cap (cho cat, dich nhay) deu phai quet lai ca vung dia.
    foot_at: dict[str, np.ndarray] = {}
    for ft, (_, foot) in SIGNATURES.items():
        flags = np.zeros(n_units, dtype=bool)
        pos = img.find(foot)
        while pos >= 0:
            u = pos // unit
            if u < n_units:
                flags[u] = True
            pos = img.find(foot, pos + 1)
        foot_at[ft] = flags

    def contiguous_end(ftype: str, start_u: int, max_k: int, take: int) -> list[int]:
        """Cac vi tri k ma cluster thu k ke tu start_u co chua footer."""
        flags = foot_at[ftype]
        end = min(n_units, start_u + max_k)
        if start_u >= end:
            return []
        ks = (np.flatnonzero(flags[start_u:end]) + 1).tolist()
        return ks[:take]

    # ---------- pha 1: lien khoi, co kiem chung ----------
    pending: list[tuple[int, str]] = []
    for off, ftype in headers:
        u0 = off // unit
        if u0 in claimed or u0 >= n_units:
            continue
        limit = min(MAX_SIZE[ftype] // unit, max_units)
        hit = None
        for k in contiguous_end(ftype, u0, limit, 10**6):
            data = _try_assembly(img, ftype, [(off, k * unit)], st)
            if data is not None:
                hit = Carved(ftype, data, off, [(off, len(data))], True)
                break
        if hit is not None:
            out.append(hit)
            claim(hit.extents)
        else:
            pending.append((off, ftype))

    # ---------- pha 2: mo hinh dan duong ----------
    for off, ftype in pending:
        u0 = off // unit
        if u0 in claimed:
            continue
        col = model.index[ftype]
        logp = np.log(probs[:, col] + 1e-6)
        limit = min(MAX_SIZE[ftype] // unit, max_units)
        lo = max(0, u0 - window_units)
        hi = min(n_units, u0 + window_units)
        order = (np.argsort(-probs[lo:hi, col]) + lo).tolist()
        far = [int(u) for u in order if u not in claimed and u != u0][:jump_cands]

        pairs = []
        cut_limit = min(limit, max_cut)
        for cut in range(1, cut_limit + 1):
            if u0 + cut - 1 >= n_units or (cut > 1 and u0 + cut - 1 in claimed):
                break
            base = u0 + cut
            # Ung vien gan: Garfinkel do duoc rang khoang trong giua hai manh
            # thuong rat nho, nen vung ngay sau cho cat phai duoc xet het chu
            # khong chi xet theo diem mo hinh.
            near = [base + g for g in range(1, neighbourhood + 1)]
            near += [base - g for g in range(2, neighbourhood + 1)]
            for j in near + far:
                if j < 0 or j >= n_units or j in claimed:
                    continue
                if u0 <= j < u0 + cut:
                    continue
                # Ba tin hieu: manh sau nen nam gan, cluster dich nen giong
                # dung loai tep, va cluster ngay sau cho cat thi nguoc lai nen
                # KHONG giong loai do, vi neu con giong thi file van con chay
                # tiep lien khoi chu chua dut.
                pairs.append((locality * abs(j - base) - float(logp[j])
                              + cut_penalty * float(logp[base]), cut, j))
        pairs.sort()

        spent0 = st.validator_calls
        hit = None
        for _, cut, j in pairs:
            if st.validator_calls - spent0 > budget:
                break
            for k2 in contiguous_end(ftype, j, limit - cut, 6):
                pieces = [(off, cut * unit), (j * unit, k2 * unit)]
                data = _try_assembly(img, ftype, pieces, st)
                if data is not None:
                    left = len(data) - cut * unit
                    hit = Carved(ftype, data, off,
                                 [(off, cut * unit), (j * unit, left)], True)
                    break
            if hit is not None:
                break
        if hit is not None:
            out.append(hit)
            claim(hit.extents)
            n_frag += 1

    st.extra["fragmented_recovered"] = n_frag
    return out, st
