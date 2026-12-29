"""Ket xuat bang ket qua dang markdown va bieu do tu results.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

NAMES = {"signature": "Chu ky", "bgc": "BGC", "ai": "AI dan duong"}
SC_NAMES = {"contiguous": "Lien khoi", "gap": "Co khoang trong",
            "shuffled": "Dao thu tu", "both": "Ca hai"}
RULE_NAMES = {"exact": "Trung tung byte", "cover90": "Phu tu 90% byte",
              "decodable": "Mo duoc bang trinh xem"}


def markdown(res: dict) -> str:
    lines: list[str] = []
    for rule in ("exact", "cover90", "decodable"):
        lines.append(f"### Luat so khop: {RULE_NAMES[rule]}\n")
        lines.append("| Kich ban | Cong cu | Recall | Precision | Ghi ra "
                     "(lan kich thuoc anh dia) | Lan goi validator | Giay |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for sc, per_tool in res.items():
            for tool, ev in per_tool.items():
                s = ev["scores"][rule]
                lines.append(
                    f"| {SC_NAMES[sc]} | {NAMES[tool]} | {s['recall']:.3f} | "
                    f"{s['precision']:.3f} | {ev['written_ratio']:.2f} | "
                    f"{ev['validator_calls']} | {ev['seconds']:.1f} |")
        lines.append("")
    return "\n".join(lines)


def chart(res: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    scs = list(res.keys())
    tools = ["signature", "bgc", "ai"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    x = np.arange(len(scs))
    w = 0.26
    for i, t in enumerate(tools):
        vals = [res[s][t]["scores"]["exact"]["recall"] for s in scs]
        axes[0].bar(x + (i - 1) * w, vals, w, label=NAMES[t])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([SC_NAMES[s] for s in scs], fontsize=9)
    axes[0].set_ylabel("Recall")
    axes[0].set_title("Luat trung tung byte")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    for i, t in enumerate(tools):
        vals = [res[s][t]["validator_calls"] for s in scs]
        axes[1].bar(x + (i - 1) * w, vals, w, label=NAMES[t])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([SC_NAMES[s] for s in scs], fontsize=9)
    axes[1].set_ylabel("So lan goi validator")
    axes[1].set_title("Chi phi tim kiem")
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="data/results.json")
    ap.add_argument("--out-md", default="data/results.md")
    ap.add_argument("--out-png", default="data/results.png")
    args = ap.parse_args()

    res = json.loads(Path(args.results).read_text())
    Path(args.out_md).write_text(markdown(res))
    chart(res, Path(args.out_png))
    print("da ghi", args.out_md, "va", args.out_png)


if __name__ == "__main__":
    main()
