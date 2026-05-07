from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


REQUIRED_TOP_LEVEL = {
    "@context",
    "@type",
    "name",
    "description",
    "version",
    "license",
    "distribution",
    "isBasedOn",
    "rai:dataCollection",
    "rai:dataSocialImpact",
    "rai:hasSyntheticData",
    "rai:dataUseCases",
    "rai:dataLimitations",
    "rai:personalSensitiveInformation",
}


def _load_json(path: Path) -> dict[str, Any]:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return parsed


def validate_metadata(path: Path) -> dict[str, Any]:
    metadata = _load_json(path)
    errors: list[str] = []

    missing = sorted(REQUIRED_TOP_LEVEL.difference(metadata))
    if missing:
        errors.append(f"missing required top-level keys: {missing}")

    text_blob = json.dumps(metadata, sort_keys=True).lower()
    forbidden_terms = ["replace_me", "to_be_filled", "todo", "all rights reserved", "template"]
    found_forbidden = [term for term in forbidden_terms if term in text_blob]
    if found_forbidden:
        errors.append(f"metadata still contains placeholder/blocked terms: {found_forbidden}")

    distributions = metadata.get("distribution", [])
    if not isinstance(distributions, list) or not distributions:
        errors.append("distribution must be a non-empty list")
    else:
        for idx, item in enumerate(distributions):
            if not isinstance(item, dict):
                errors.append(f"distribution[{idx}] must be an object")
                continue
            for key in ("name", "contentUrl", "encodingFormat"):
                if not item.get(key):
                    errors.append(f"distribution[{idx}] missing {key}")
            sha = str(item.get("sha256", ""))
            if not re.fullmatch(r"[0-9a-f]{64}", sha):
                errors.append(f"distribution[{idx}] missing valid sha256")

    licenses = metadata.get("license", [])
    if isinstance(licenses, str):
        licenses = [licenses]
    if not isinstance(licenses, list) or not licenses:
        errors.append("license must be a string or non-empty list")
    else:
        license_text = " ".join(str(item).lower() for item in licenses)
        if "mit" not in license_text:
            errors.append("license list should include MIT for code")
        if "creativecommons.org/licenses/by/4.0" not in license_text:
            errors.append("license list should include CC BY 4.0 for derived artifacts")

    if "cr:recordSet" not in metadata and "recordSet" not in metadata:
        errors.append("metadata must contain recordSet or cr:recordSet")
    record_sets = metadata.get("recordSet", metadata.get("cr:recordSet", []))
    if not isinstance(record_sets, list) or not record_sets:
        errors.append("cr:recordSet must be a non-empty list")
    else:
        for idx, item in enumerate(record_sets):
            if not isinstance(item, dict):
                errors.append(f"cr:recordSet[{idx}] must be an object")
                continue
            if not item.get("name"):
                errors.append(f"cr:recordSet[{idx}] missing name")
            fields = item.get("field", [])
            if not isinstance(fields, list) or not fields:
                errors.append(f"cr:recordSet[{idx}] must contain at least one field")

    if not isinstance(metadata.get("rai:hasSyntheticData"), bool):
        errors.append("rai:hasSyntheticData must be a boolean")

    if errors:
        raise ValueError("; ".join(errors))

    return {
        "path": str(path),
        "name": metadata["name"],
        "version": metadata["version"],
        "distribution_count": len(distributions),
        "record_set_count": len(record_sets),
        "license": metadata["license"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the AeroTrack Croissant metadata file.")
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("paper/artifact/croissant_hardcases_prototype_v0_1.json"),
    )
    args = parser.parse_args(argv)

    try:
        summary = validate_metadata(args.metadata)
    except ValueError as exc:
        print(f"Croissant metadata validation failed: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
