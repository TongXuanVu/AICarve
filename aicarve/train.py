"""Huan luyen bo phan loai khoi 512 byte theo loai tep.

Chong ro ri du lieu: corpus huan luyen sinh bang mot seed khac han corpus dung
de dung anh dia, nen khong co tep nao xuat hien o ca hai ben.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix

from .corpus import TARGET_TYPES, build_corpus
from .features import BLOCK, block_features, split_blocks

CLASSES = list(TARGET_TYPES) + ["other"]
LABEL = {c: i for i, c in enumerate(CLASSES)}


def collect(seed: int, per_type: int, filler: int, max_blocks_per_file: int,
            rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    files = build_corpus(seed, per_type, filler)
    xs, ys = [], []
    for f in files:
        blocks = split_blocks(f.data, BLOCK)
        if len(blocks) == 0:
            continue
        if len(blocks) > max_blocks_per_file:
            idx = rng.choice(len(blocks), max_blocks_per_file, replace=False)
            blocks = blocks[idx]
        xs.append(blocks)
        label = LABEL.get(f.ftype, LABEL["other"])
        ys.append(np.full(len(blocks), label, dtype=np.int64))
    X = np.concatenate(xs)
    y = np.concatenate(ys)
    # Can bang lop: ZIP va BMP cho it khoi hon JPEG/PDF nen neu de nguyen,
    # mo hinh hoc thien ve lop dong.
    counts = [int((y == i).sum()) for i in range(len(CLASSES))]
    cap = min(c for c in counts if c > 0)
    keep = []
    for i in range(len(CLASSES)):
        idx = np.flatnonzero(y == i)
        if len(idx) > cap:
            idx = rng.choice(idx, cap, replace=False)
        keep.append(idx)
    sel = np.sort(np.concatenate(keep))
    return X[sel], y[sel]


def main() -> None:
    ap = argparse.ArgumentParser(description="Huan luyen bo phan loai khoi")
    ap.add_argument("--out", default="data/model")
    ap.add_argument("--train-seed", type=int, default=777777)
    ap.add_argument("--test-seed", type=int, default=999999)
    ap.add_argument("--per-type", type=int, default=40)
    ap.add_argument("--filler", type=int, default=35)
    ap.add_argument("--blocks-per-file", type=int, default=60)
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    print("sinh du lieu huan luyen...")
    Xtr_raw, ytr = collect(args.train_seed, args.per_type, args.filler,
                           args.blocks_per_file, rng)
    print("sinh du lieu kiem tra...")
    Xte_raw, yte = collect(args.test_seed, max(8, args.per_type // 3),
                           max(8, args.filler // 3), args.blocks_per_file, rng)

    print(f"khoi huan luyen {len(ytr)}, khoi kiem tra {len(yte)}")
    Xtr = block_features(Xtr_raw)
    Xte = block_features(Xte_raw)

    clf = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.12, max_leaf_nodes=31,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
        random_state=0,
    )
    clf.fit(Xtr, ytr)

    pred = clf.predict(Xte)
    acc = float((pred == yte).mean())
    rep = classification_report(yte, pred, target_names=CLASSES,
                                output_dict=True, zero_division=0)
    cm = confusion_matrix(yte, pred).tolist()

    print(classification_report(yte, pred, target_names=CLASSES, zero_division=0))
    print("accuracy tong:", round(acc, 4))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "block_clf.pkl").open("wb") as fh:
        pickle.dump({"clf": clf, "classes": CLASSES, "block": BLOCK}, fh)
    (out / "metrics.json").write_text(json.dumps(
        {"accuracy": acc, "report": rep, "confusion": cm, "classes": CLASSES,
         "n_train": int(len(ytr)), "n_test": int(len(yte)),
         "train_seed": args.train_seed, "test_seed": args.test_seed}, indent=1))
    print("da luu", out / "block_clf.pkl")


if __name__ == "__main__":
    main()
