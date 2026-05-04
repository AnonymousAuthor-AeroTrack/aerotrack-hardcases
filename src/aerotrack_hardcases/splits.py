from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping

from .manifest import HardCase, manifest_summary, validate_manifest, write_manifest_csv, write_manifest_jsonl


DEFAULT_SPLIT_COUNTS = {"train": 28, "validation": 18, "test": 26}


@dataclass(frozen=True)
class LineageGroup:
    group_id: str
    cases: tuple[HardCase, ...]
    class_counts: Counter[str]
    radar_ids: tuple[str, ...]

    @property
    def size(self) -> int:
        return len(self.cases)


@dataclass(frozen=True)
class _SubsetCandidate:
    ids: frozenset[str]
    class_counts: Counter[str]
    score: float


def lineage_key(case: HardCase) -> str:
    return str(case.derived_from_case_id or case.source_case_id or case.case_id)


def lineage_groups(cases: Iterable[HardCase]) -> list[LineageGroup]:
    by_group: dict[str, list[HardCase]] = defaultdict(list)
    for case in cases:
        by_group[lineage_key(case)].append(case)
    groups: list[LineageGroup] = []
    for group_id, rows in by_group.items():
        rows = sorted(rows, key=lambda case: case.case_id)
        groups.append(
            LineageGroup(
                group_id=group_id,
                cases=tuple(rows),
                class_counts=Counter(case.case_class for case in rows),
                radar_ids=tuple(sorted({case.radar_id for case in rows})),
            )
        )
    return sorted(groups, key=lambda group: (group.group_id, group.size))


def _desired_class_counts(total_counts: Counter[str], split_size: int, total_size: int) -> dict[str, float]:
    return {key: float(value) * float(split_size) / float(total_size) for key, value in total_counts.items()}


def _class_l1(counts: Counter[str], desired: Mapping[str, float]) -> float:
    keys = set(counts) | set(desired)
    return sum(abs(float(counts.get(key, 0)) - float(desired.get(key, 0.0))) for key in keys)


def _subset_score(counts: Counter[str], desired: Mapping[str, float]) -> float:
    score = _class_l1(counts, desired)
    if sum(value for key, value in counts.items() if key.startswith("H0")) <= 0:
        score += 25.0
    return score


def _best_subsets(
    groups: list[LineageGroup],
    *,
    target_size: int,
    desired: Mapping[str, float],
    top_k: int,
) -> list[_SubsetCandidate]:
    states: dict[int, list[_SubsetCandidate]] = {
        0: [_SubsetCandidate(ids=frozenset(), class_counts=Counter(), score=_subset_score(Counter(), desired))]
    }
    for group in groups:
        current = {count: list(candidates) for count, candidates in states.items()}
        for count, candidates in current.items():
            new_count = count + group.size
            if new_count > int(target_size):
                continue
            for candidate in candidates:
                if group.group_id in candidate.ids:
                    continue
                class_counts = Counter(candidate.class_counts)
                class_counts.update(group.class_counts)
                ids = frozenset((*candidate.ids, group.group_id))
                states.setdefault(new_count, []).append(
                    _SubsetCandidate(
                        ids=ids,
                        class_counts=class_counts,
                        score=_subset_score(class_counts, desired),
                    )
                )
        for count, candidates in list(states.items()):
            unique: dict[frozenset[str], _SubsetCandidate] = {}
            for candidate in candidates:
                prior = unique.get(candidate.ids)
                if prior is None or candidate.score < prior.score:
                    unique[candidate.ids] = candidate
            states[count] = sorted(unique.values(), key=lambda item: (item.score, sorted(item.ids)))[: int(top_k)]
    return states.get(int(target_size), [])


def _counts_for_groups(groups: Iterable[LineageGroup]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for group in groups:
        counts.update(group.class_counts)
    return counts


def _heldout_test_radars(assignments: Mapping[str, str], groups: Iterable[LineageGroup]) -> list[str]:
    by_radar: dict[str, set[str]] = defaultdict(set)
    for group in groups:
        split = assignments[group.group_id]
        for radar in group.radar_ids:
            by_radar[radar].add(split)
    return sorted(radar for radar, splits in by_radar.items() if splits == {"test"})


def _assignment_objective(assignments: Mapping[str, str], groups: list[LineageGroup], split_counts: Mapping[str, int]) -> float:
    total_counts = _counts_for_groups(groups)
    total_size = sum(group.size for group in groups)
    by_split: dict[str, list[LineageGroup]] = defaultdict(list)
    for group in groups:
        by_split[assignments[group.group_id]].append(group)

    score = 0.0
    for split, target_size in split_counts.items():
        desired = _desired_class_counts(total_counts, int(target_size), total_size)
        score += _class_l1(_counts_for_groups(by_split[split]), desired)

    train_counts = _counts_for_groups(by_split["train"])
    if train_counts.get("H0_CLEAR", 0) <= 0:
        score += 500.0
    if sum(value for key, value in train_counts.items() if key.startswith("H0")) <= 0:
        score += 1000.0
    heldout = _heldout_test_radars(assignments, groups)
    if not heldout:
        score += 50.0
    return score


def freeze_splits(
    cases: Iterable[HardCase],
    *,
    split_counts: Mapping[str, int] = DEFAULT_SPLIT_COUNTS,
    beam_width: int = 50,
) -> tuple[list[HardCase], dict[str, Any]]:
    rows = list(cases)
    if sum(int(v) for v in split_counts.values()) != len(rows):
        raise ValueError(f"split counts {dict(split_counts)} do not sum to {len(rows)} cases")
    groups = lineage_groups(rows)
    total_counts = _counts_for_groups(groups)
    total_size = len(rows)
    train_target = int(split_counts["train"])
    validation_target = int(split_counts["validation"])
    train_desired = _desired_class_counts(total_counts, train_target, total_size)
    validation_desired = _desired_class_counts(total_counts, validation_target, total_size)

    train_candidates = _best_subsets(groups, target_size=train_target, desired=train_desired, top_k=beam_width)
    if not train_candidates:
        raise ValueError(f"could not find any lineage-safe train split with {train_target} cases")

    by_id = {group.group_id: group for group in groups}
    best_assignment: dict[str, str] | None = None
    best_score: float | None = None
    for train in train_candidates:
        remaining = [group for group in groups if group.group_id not in train.ids]
        validation_candidates = _best_subsets(
            remaining,
            target_size=validation_target,
            desired=validation_desired,
            top_k=max(50, int(beam_width // 5)),
        )
        for validation in validation_candidates:
            assignments: dict[str, str] = {}
            for group_id in train.ids:
                assignments[group_id] = "train"
            for group_id in validation.ids:
                assignments[group_id] = "validation"
            for group in groups:
                assignments.setdefault(group.group_id, "test")
            score = _assignment_objective(assignments, groups, split_counts)
            if best_score is None or score < best_score or (score == best_score and sorted(assignments.items()) < sorted(best_assignment.items())):  # type: ignore[union-attr]
                best_score = score
                best_assignment = assignments
    if best_assignment is None:
        raise ValueError("could not find a lineage-safe exact split assignment")

    frozen: list[HardCase] = []
    for case in rows:
        frozen.append(replace(case, split=best_assignment[lineage_key(case)], usable_for_calibration=case.case_class.startswith("H0") and best_assignment[lineage_key(case)] == "train"))
    validate_manifest(frozen)
    report = split_report(frozen, split_counts=split_counts, objective=best_score)
    return sorted(frozen, key=lambda case: (case.split, case.case_class, case.radar_id, case.case_id)), report


def split_report(
    cases: Iterable[HardCase],
    *,
    split_counts: Mapping[str, int] = DEFAULT_SPLIT_COUNTS,
    objective: float | None = None,
) -> dict[str, Any]:
    rows = list(cases)
    groups = lineage_groups(rows)
    assignments = {group.group_id: group.cases[0].split for group in groups}
    class_by_split: dict[str, dict[str, int]] = {}
    for split in split_counts:
        class_by_split[split] = dict(sorted(Counter(case.case_class for case in rows if case.split == split).items()))
    return {
        "summary": manifest_summary(rows),
        "target_split_counts": {str(k): int(v) for k, v in split_counts.items()},
        "actual_split_counts": dict(sorted(Counter(case.split for case in rows).items())),
        "class_counts_by_split": class_by_split,
        "num_lineage_groups": len(groups),
        "lineage_group_size_counts": dict(sorted(Counter(group.size for group in groups).items())),
        "heldout_test_radars": _heldout_test_radars(assignments, groups),
        "objective": objective,
        "lineage_assignments": dict(sorted(assignments.items())),
    }


def freeze_manifest_file(
    manifest: str | Path,
    *,
    out_jsonl: str | Path,
    out_csv: str | Path | None = None,
    out_report: str | Path | None = None,
    split_counts: Mapping[str, int] = DEFAULT_SPLIT_COUNTS,
    beam_width: int = 50,
) -> list[HardCase]:
    from .manifest import load_manifest

    frozen, report = freeze_splits(load_manifest(manifest), split_counts=split_counts, beam_width=beam_width)
    write_manifest_jsonl(frozen, out_jsonl)
    if out_csv is not None:
        write_manifest_csv(frozen, out_csv)
    if out_report is not None:
        out = Path(out_report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return frozen
