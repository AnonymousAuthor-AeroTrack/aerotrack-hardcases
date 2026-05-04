from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.aerotrack.models.rvfm.gates import RVFMGateThresholds, rvfm_gate_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize RVFM reconstruction metrics against the current gate.")
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--high-valid-max", type=float, default=0.80)
    parser.add_argument("--excluding-h0-clear-max", type=float, default=0.85)
    args = parser.parse_args()

    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    report = rvfm_gate_report(
        metrics,
        thresholds=RVFMGateThresholds(
            high_valid_model_over_persistence_max=args.high_valid_max,
            excluding_h0_clear_model_over_persistence_max=args.excluding_h0_clear_max,
        ),
    )
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
