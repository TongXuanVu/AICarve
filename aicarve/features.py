"""Trich dac trung tu mot khoi byte tho.

FiFTy dung CNN 1D hoc thang tu byte nen khong can buoc nay. O day khong co
GPU va khong co PyTorch, nen dung dac trung thu cong cong cay tang cuong, vi
do la duong co the chay o moi may. Giu nguyen giao dien ham de sau nay thay
bang CNN ma khong phai sua cho khac.
"""

from __future__ import annotations

import numpy as np

BLOCK = 512
N_FEATURES = 256 + 10


def block_features(blocks: np.ndarray) -> np.ndarray:
    """blocks: mang uint8 dang (n, BLOCK). Tra ve (n, N_FEATURES) float32."""
    n, size = blocks.shape
    out = np.empty((n, N_FEATURES), dtype=np.float32)

    # 0..255: histogram byte, chuan hoa. Tinh mot lan cho ca mang bang cach
    # don moi hang sang mot khoang rieng roi bincount, nhanh hon lap tung hang.
    flat = (np.arange(n, dtype=np.int64)[:, None] * 256
            + blocks.astype(np.int64)).ravel()
    hist = np.bincount(flat, minlength=n * 256).reshape(n, 256).astype(np.float32)
    hist /= size
    out[:, :256] = hist

    # entropy Shannon
    safe = np.where(hist > 0, hist, 1.0)
    out[:, 256] = -(hist * np.log2(safe)).sum(axis=1)

    b = blocks.astype(np.float32)
    out[:, 257] = b.mean(axis=1) / 255.0
    out[:, 258] = b.std(axis=1) / 255.0

    # ty le byte in duoc, byte null, byte cao
    printable = ((blocks >= 32) & (blocks < 127)) | np.isin(blocks, (9, 10, 13))
    out[:, 259] = printable.mean(axis=1)
    out[:, 260] = (blocks == 0).mean(axis=1)
    out[:, 261] = (blocks >= 128).mean(axis=1)

    # so byte khac nhau
    out[:, 262] = (hist > 0).sum(axis=1) / 256.0

    # bien thien trung binh giua hai byte lien tiep, do muot cua tin hieu
    diff = np.abs(np.diff(b, axis=1))
    out[:, 263] = diff.mean(axis=1) / 255.0

    # chuoi byte lap dai nhat, tinh vector hoa: voi moi vi tri lay khoang cach
    # toi lan gan nhat hai byte lien tiep khac nhau
    same = blocks[:, 1:] == blocks[:, :-1]
    ar = np.arange(same.shape[1], dtype=np.int32)
    last_break = np.where(~same, ar, -1)
    np.maximum.accumulate(last_break, axis=1, out=last_break)
    out[:, 264] = (ar - last_break).max(axis=1) / size

    # ty le byte 0xFF, dau hieu cua marker JPEG
    out[:, 265] = (blocks == 0xFF).mean(axis=1)
    return out


def split_blocks(data: bytes, size: int = BLOCK) -> np.ndarray:
    n = len(data) // size
    if n == 0:
        return np.empty((0, size), dtype=np.uint8)
    arr = np.frombuffer(data[:n * size], dtype=np.uint8)
    return arr.reshape(n, size)
