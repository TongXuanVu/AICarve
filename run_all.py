"""Chay toan bo thuc nghiem: sinh anh dia, huan luyen, carve, cham diem.

    python run_all.py --quick      # ban nhe de thu
    python run_all.py              # ban day du
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from aicarve.carver import BlockModel, carve_ai, carve_bgc, carve_signature, scan_headers
from aicarve.corpus import TARGET_TYPES
from aicarve.evaluate import evaluate
from aicarve.layout import SCENARIOS

UNIT = 4096


def run_scenario(scenario: str, img_dir: Path, model: BlockModel,
                 budget_bgc: int, budget_ai: int) -> dict:
    truth = json.loads((img_dir / f"truth_{scenario}.json").read_text())
    img = (img_dir / truth["image"]).read_bytes()
    headers = scan_headers(img)
    headers = [(o, t) for o, t in headers if t in TARGET_TYPES]

    results = {}
    for name, fn in (
        ("signature", lambda: carve_signature(img, headers)),
        ("bgc", lambda: carve_bgc(img, headers, UNIT, budget=budget_bgc)),
        ("ai", lambda: carve_ai(img, headers, UNIT, model, budget=budget_ai)),
    ):
        t0 = time.time()
        outputs, st = fn()
        elapsed = time.time() - t0
        ev = evaluate(outputs, truth, img, TARGET_TYPES)
        ev["seconds"] = elapsed
        ev["validator_calls"] = st.validator_calls
        ev["headers_scanned"] = len(headers)
        results[name] = ev
        print(f"  {name:10s} {elapsed:6.1f}s  "
              f"exact {ev['scores']['exact']['recall']:.3f}  "
              f"cover90 {ev['scores']['cover90']['recall']:.3f}  "
              f"decodable {ev['scores']['decodable']['recall']:.3f}  "
              f"prec(exact) {ev['scores']['exact']['precision']:.3f}  "
              f"ghi {ev['written_ratio']:.2f}x  "
              f"validator {ev['validator_calls']}")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/images")
    ap.add_argument("--model", default="data/model/block_clf.pkl")
    ap.add_argument("--out", default="data/results.json")
    ap.add_argument("--bgc-budget", type=int, default=1200)
    ap.add_argument("--ai-budget", type=int, default=160)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    if args.quick:
        args.bgc_budget, args.ai_budget = 300, 60

    model = BlockModel(Path(args.model))
    img_dir = Path(args.images)
    all_results = {}
    for sc in SCENARIOS:
        print(f"[{sc}]")
        all_results[sc] = run_scenario(sc, img_dir, model,
                                       args.bgc_budget, args.ai_budget)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(all_results, indent=1))
    print("da luu", out)


if __name__ == "__main__":
    main()
