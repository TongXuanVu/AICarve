"""Dung anh dia FAT32 cho bon kich ban, kem ground truth muc byte."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from .corpus import TARGET_TYPES, build_corpus
from .fat32 import Fat32Image
from .layout import SCENARIOS, ClusterPlanner


def junk_pool(seed: int, n_bytes: int) -> bytes:
    """Du lieu rac lap day cho trong, dong vai tan du cua file da xoa."""
    rng = random.Random(seed ^ 0x5A5A)
    out = bytearray()
    files = build_corpus(seed ^ 0x1234, n_per_target=4, n_filler=10)
    while len(out) < n_bytes:
        f = rng.choice(files)
        start = rng.randrange(0, max(1, len(f.data) - 1))
        out += f.data[start:start + rng.randrange(2048, 40000)]
    return bytes(out[:n_bytes])


def build_one(scenario: str, out_dir: Path, seed: int, size_mb: int,
              n_per_target: int, n_filler: int, keep_intact: bool = False) -> dict:
    rng = random.Random(seed)
    img = Fat32Image(size_mb * 1024 * 1024)
    planner = ClusterPlanner(first_cluster=3, rng=rng)
    files = build_corpus(seed, n_per_target, n_filler)

    placed = []
    for f in files:
        need = max(1, (len(f.data) + img.cluster_size - 1) // img.cluster_size)
        # file phu lam nhieu, luon dat lien khoi de khong bop meo ket qua
        sc = scenario if f.ftype in TARGET_TYPES else "contiguous"
        clusters = planner.plan(need, sc)
        pf = img.write_file(f.name, f.data, clusters, f.ftype, f.sha256)
        placed.append(pf)

    # lap day moi cluster con trong bang rac
    free = [c for c in range(2, img.cluster_count + 2) if img.fat[c] == 0]
    pool = junk_pool(seed, len(free) * img.cluster_size)
    for i, c in enumerate(free):
        off = img.cluster_offset(c)
        img.data[off:off + img.cluster_size] = pool[i * img.cluster_size:(i + 1) * img.cluster_size]

    out_dir.mkdir(parents=True, exist_ok=True)
    if keep_intact:
        # Ban con nguyen metadata, de demo tren lop: mount duoc, xem duoc file,
        # roi moi xoa FAT de thay o tro thanh trong rong.
        (out_dir / f"fat32_{scenario}_intact.img").write_bytes(img.build())
    raw = img.build_wiped()
    img_path = out_dir / f"fat32_{scenario}.img"
    img_path.write_bytes(raw)

    truth = {
        "scenario": scenario,
        "image": img_path.name,
        "image_bytes": len(raw),
        "cluster_size": img.cluster_size,
        "data_start": img.data_start_sector * 512,
        "files": [
            {
                "name": p.name,
                "type": p.ftype,
                "size": p.size,
                "sha256": p.sha256,
                "fragments": len(p.extents),
                "extents": [[e.offset, e.length] for e in p.extents],
            }
            for p in placed
        ],
    }
    (out_dir / f"truth_{scenario}.json").write_text(json.dumps(truth, indent=1))
    return truth


def main() -> None:
    ap = argparse.ArgumentParser(description="Sinh anh dia FAT32 co ground truth")
    ap.add_argument("--out", default="data/images")
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--size-mb", type=int, default=32)
    ap.add_argument("--per-type", type=int, default=30)
    ap.add_argument("--filler", type=int, default=25)
    ap.add_argument("--keep-intact", action="store_true",
                    help="giu them ban anh dia con nguyen metadata de demo")
    args = ap.parse_args()

    for sc in SCENARIOS:
        t = build_one(sc, Path(args.out), args.seed, args.size_mb,
                      args.per_type, args.filler, args.keep_intact)
        n_t = sum(1 for f in t["files"] if f["type"] in TARGET_TYPES)
        frag = sum(1 for f in t["files"]
                   if f["type"] in TARGET_TYPES and f["fragments"] > 1)
        print(f"{sc:11s} {t['image']:24s} {t['image_bytes'] // 1024:6d} KB  "
              f"{n_t} tep muc tieu, {frag} tep bi phan manh")


if __name__ == "__main__":
    main()
