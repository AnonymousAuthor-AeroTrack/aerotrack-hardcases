from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        parsed = float(value)
        return None if not np.isfinite(parsed) else parsed
    if isinstance(value, float):
        return None if not np.isfinite(value) else value
    return value


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for filename in filenames:
            try:
                total += (Path(dirpath) / filename).stat().st_size
            except FileNotFoundError:
                pass
    return total


def _file_count(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return 1
    return sum(1 for candidate in path.rglob("*") if candidate.is_file())


def _maybe_report(path: Path) -> dict[str, Any] | None:
    return _load_json(path) if path.exists() else None


def _nvidia_smi() -> list[dict[str, str]]:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return []
    cmd = [
        exe,
        "--query-gpu=name,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=10)
    except Exception:
        return []
    out: list[dict[str, str]] = []
    for line in proc.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 3:
            out.append({"name": parts[0], "memory_total_mib": parts[1], "driver_version": parts[2]})
    return out


def _torch_info() -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "error": repr(exc)}
    info: dict[str, Any] = {
        "available": True,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
    }
    if torch.cuda.is_available():
        info["devices"] = [
            {"index": idx, "name": torch.cuda.get_device_name(idx)} for idx in range(torch.cuda.device_count())
        ]
    return info


def build_compute_report(
    *,
    config_path: Path,
    out_dir: Path,
    baseline_report: Path | None = None,
    level2_report: Path | None = None,
    paper_artifact_summary: Path | None = None,
) -> dict[str, Any]:
    start = time.perf_counter()
    config = _load_json(config_path)
    model_config_path = ROOT / str(config["model_config"])
    model_config = _load_json(model_config_path)
    shard_root = ROOT / str(config["shard_root"])
    transfer_run_dir = ROOT / str(config.get("transfer_run_dir", ""))
    checkpoint = ROOT / str(config.get("checkpoint", ""))
    reports = {
        "tensor_baseline": _maybe_report(baseline_report) if baseline_report is not None else None,
        "level2_baseline": _maybe_report(level2_report) if level2_report is not None else None,
        "paper_artifacts": _maybe_report(paper_artifact_summary) if paper_artifact_summary is not None else None,
    }
    command_runtimes = {}
    for name, payload in reports.items():
        if isinstance(payload, Mapping) and payload.get("runtime_seconds") is not None:
            command_runtimes[name] = float(payload["runtime_seconds"])
    summary = {
        "config_path": _display_path(config_path),
        "model_config": _display_path(model_config_path),
        "checkpoint": _display_path(checkpoint),
        "platform": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "processor": platform.processor(),
        },
        "torch": _torch_info(),
        "nvidia_smi": _nvidia_smi(),
        "model": {
            "input": model_config.get("input"),
            "patch": model_config.get("patch"),
            "encoder": model_config.get("encoder"),
            "decoder": model_config.get("decoder"),
            "training": model_config.get("training"),
        },
        "storage": {
            "shard_root": _display_path(shard_root),
            "shard_root_bytes": _dir_bytes(shard_root),
            "shard_root_file_count": _file_count(shard_root),
            "transfer_run_dir": _display_path(transfer_run_dir),
            "transfer_run_dir_bytes": _dir_bytes(transfer_run_dir),
            "transfer_run_dir_file_count": _file_count(transfer_run_dir),
            "checkpoint_bytes": _dir_bytes(checkpoint),
        },
        "reports": {
            key: value
            for key, value in {
                "baseline_report": _display_path(baseline_report) if baseline_report is not None else None,
                "level2_report": _display_path(level2_report) if level2_report is not None else None,
                "paper_artifact_summary": _display_path(paper_artifact_summary) if paper_artifact_summary is not None else None,
            }.items()
        },
        "command_runtimes_seconds": command_runtimes,
        "runtime_seconds": float(time.perf_counter() - start),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "compute_report.json"
    md_path = out_dir / "compute_report.md"
    json_path.write_text(json.dumps(_json_safe(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md = [
        "# Layer 1 Compute and Runtime Report",
        "",
        f"- config: `{_display_path(config_path)}`",
        f"- shard root files: `{summary['storage']['shard_root_file_count']}`",
        f"- shard root bytes: `{summary['storage']['shard_root_bytes']}`",
        f"- checkpoint bytes: `{summary['storage']['checkpoint_bytes']}`",
        f"- torch cuda available: `{summary['torch'].get('cuda_available')}`",
        f"- command runtimes seconds: `{json.dumps(command_runtimes, sort_keys=True)}`",
        "",
    ]
    md_path.write_text("\n".join(md), encoding="utf-8")
    return {**summary, "compute_json": _display_path(json_path), "compute_markdown": _display_path(md_path)}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a compute, storage, GPU, and command-runtime report for Layer 1.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--baseline-report", type=Path, default=None)
    parser.add_argument("--level2-report", type=Path, default=None)
    parser.add_argument("--paper-artifact-summary", type=Path, default=None)
    args = parser.parse_args(argv)
    summary = build_compute_report(
        config_path=args.config,
        out_dir=args.out_dir,
        baseline_report=args.baseline_report,
        level2_report=args.level2_report,
        paper_artifact_summary=args.paper_artifact_summary,
    )
    print(json.dumps(_json_safe(summary), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
