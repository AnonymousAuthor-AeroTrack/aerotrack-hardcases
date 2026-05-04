#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

try:
    from aerotrack_hardcases.schemas import MethodOutput
except ImportError:  # pragma: no cover - repo-root fallback
    from src.aerotrack_hardcases.schemas import MethodOutput


def dummy_output_from_case_json(case_json: str | Path, *, method_name: str = "external_dummy") -> MethodOutput:
    payload = json.loads(Path(case_json).read_text(encoding="utf-8"))
    volumes = list(payload.get("volumes", []))
    if not volumes:
        raise ValueError("case JSON does not contain any volumes")
    shape = tuple(int(value) for value in volumes[0].get("shape", ()))
    if len(shape) < 3:
        raise ValueError(f"volume shape must have at least 3 dimensions, got {shape}")
    p_bio = np.zeros(shape, dtype=np.float32)
    return MethodOutput(
        case_id=str(payload["case_id"]),
        method_name=str(method_name),
        method_version="0.1-smoke",
        p_bio=p_bio,
        runtime_seconds=0.0,
        metadata={"purpose": "external-method interface smoke test"},
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Minimal external HardCases method that emits all-zero probabilities.")
    parser.add_argument("--case-json", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--method-name", default="external_dummy")
    args = parser.parse_args(argv)
    start = time.perf_counter()
    output = dummy_output_from_case_json(args.case_json, method_name=args.method_name)
    output = MethodOutput(
        case_id=output.case_id,
        method_name=output.method_name,
        method_version=output.method_version,
        p_bio=output.p_bio,
        runtime_seconds=float(time.perf_counter() - start),
        metadata=output.metadata,
    )
    output.save_npz(args.output)
    print(json.dumps({"case_id": output.case_id, "output": str(args.output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
