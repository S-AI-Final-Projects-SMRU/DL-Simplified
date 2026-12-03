"""Deterministic group-aware splits for the synthetic image smoke fixture."""

from __future__ import annotations

import random
from collections import defaultdict
from datetime import datetime, timezone
from typing import Mapping, Sequence

SPLIT_NAMES = ("train", "validation", "test")
DEFAULT_SEED = 0
DEFAULT_FRACTIONS = (1 / 3, 1 / 3, 1 / 3)


def _validate_records(records: Sequence[Mapping[str, object]]) -> None:
    seen_ids: set[str] = set()
    for index, record in enumerate(records):
        record_id = record.get("record_id")
        group_id = record.get("group_id")
        if not isinstance(record_id, str) or not record_id.strip():
            raise ValueError(f"record at index {index} has no non-empty record_id")
        if record_id in seen_ids:
            raise ValueError(f"duplicate record_id: {record_id}")
        seen_ids.add(record_id)
        if not isinstance(group_id, str) or not group_id.strip():
            raise ValueError(f"record {record_id} has no non-empty group_id")
        user_id = record.get("user_id")
        if user_id is not None and (not isinstance(user_id, str) or not user_id.strip()):
            raise ValueError(f"record {record_id} has an invalid user_id")


def _timestamp(record: Mapping[str, object]) -> datetime:
    value = record.get("timestamp")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("when timestamps are used, every record needs an ISO timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"invalid ISO timestamp: {value}") from error
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _components(records: Sequence[Mapping[str, object]]) -> list[list[int]]:
    """Join records that share a group or, when supplied, a user."""
    parent = list(range(len(records)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def join(left: int, right: int) -> None:
        parent[find(right)] = find(left)

    seen: dict[tuple[str, str], int] = {}
    for index, record in enumerate(records):
        keys = [("group_id", str(record["group_id"]))]
        if record.get("user_id") is not None:
            keys.append(("user_id", str(record["user_id"])))
        for key in keys:
            if key in seen:
                join(index, seen[key])
            else:
                seen[key] = index

    grouped: dict[int, list[int]] = defaultdict(list)
    for index in range(len(records)):
        grouped[find(index)].append(index)
    return list(grouped.values())


def validate_manifest(
    records: Sequence[Mapping[str, object]], manifest: Mapping[str, Sequence[str]]
) -> None:
    """Raise ValueError unless every record appears once and groups stay together."""
    _validate_records(records)
    if set(manifest) != set(SPLIT_NAMES):
        raise ValueError(f"manifest must contain exactly {', '.join(SPLIT_NAMES)}")

    split_for_id: dict[str, str] = {}
    for split_name in SPLIT_NAMES:
        for record_id in manifest[split_name]:
            if record_id in split_for_id:
                raise ValueError(f"record_id appears more than once: {record_id}")
            split_for_id[record_id] = split_name

    expected_ids = {str(record["record_id"]) for record in records}
    if set(split_for_id) != expected_ids:
        missing = sorted(expected_ids - set(split_for_id))
        unknown = sorted(set(split_for_id) - expected_ids)
        raise ValueError(f"manifest record IDs differ; missing={missing}, unknown={unknown}")

    split_for_group: dict[str, str] = {}
    split_for_user: dict[str, str] = {}
    for record in records:
        record_id = str(record["record_id"])
        group_id = str(record["group_id"])
        split_name = split_for_id[record_id]
        previous = split_for_group.setdefault(group_id, split_name)
        if previous != split_name:
            raise ValueError(f"group_id crosses splits: {group_id}")
        user_id = record.get("user_id")
        if user_id is not None:
            user = str(user_id)
            previous_user_split = split_for_user.setdefault(user, split_name)
            if previous_user_split != split_name:
                raise ValueError(f"user_id crosses splits: {user}")

    if any(record.get("timestamp") is not None for record in records):
        timestamps = [_timestamp(record) for record in records]
        ranges = {
            split_name: [timestamps[index] for index, record in enumerate(records)
                         if split_for_id[str(record["record_id"])] == split_name]
            for split_name in SPLIT_NAMES
        }
        previous_end = None
        for split_name in SPLIT_NAMES:
            current = ranges[split_name]
            if not current:
                raise ValueError(f"time-aware manifest has an empty {split_name} split")
            start, end = min(current), max(current)
            if previous_end is not None and start < previous_end:
                raise ValueError("timestamp splits are not chronological")
            previous_end = end


def _target_sizes(total: int, fractions: Sequence[float]) -> list[int]:
    if len(fractions) != len(SPLIT_NAMES) or any(f <= 0 for f in fractions):
        raise ValueError("fractions must contain three positive values")
    fraction_sum = sum(fractions)
    if abs(fraction_sum - 1.0) > 1e-9:
        raise ValueError("fractions must sum to 1")
    raw = [total * f / fraction_sum for f in fractions]
    sizes = [int(value) for value in raw]
    for index in sorted(range(len(raw)), key=lambda i: (-(raw[i] - sizes[i]), i))[: total - sum(sizes)]:
        sizes[index] += 1
    return sizes


def build_split_manifest(
    records: Sequence[Mapping[str, object]],
    seed: int = DEFAULT_SEED,
    fractions: Sequence[float] = DEFAULT_FRACTIONS,
) -> dict[str, list[str]]:
    """Split whole groups reproducibly; IDs in each output split are sorted."""
    _validate_records(records)
    if len(records) < len(SPLIT_NAMES):
        raise ValueError("at least three records are required for non-empty splits")

    target_sizes = _target_sizes(len(records), fractions)
    if any(size == 0 for size in target_sizes):
        raise ValueError("fractions produce an empty split; adjust fractions or add records")
    split_records: list[list[str]] = [[] for _ in SPLIT_NAMES]
    components = _components(records)
    if len(components) < len(SPLIT_NAMES):
        raise ValueError("at least three distinct group/user components are required for non-empty splits")

    record_ids = [str(record["record_id"]) for record in records]
    if any(record.get("timestamp") is not None for record in records):
        # Time-aware splits use contiguous chronological components. If a component's
        # time span overlaps another component, chronology and isolation cannot both
        # be guaranteed, so fail clearly rather than leaking across a boundary.
        timestamps = [_timestamp(record) for record in records]
        components.sort(key=lambda component: (min(timestamps[i] for i in component),
                                               max(timestamps[i] for i in component),
                                               min(record_ids[i] for i in component)))
        previous_end = None
        for component in components:
            start = min(timestamps[i] for i in component)
            end = max(timestamps[i] for i in component)
            if previous_end is not None and start < previous_end:
                raise ValueError("group/user components overlap in time; chronological isolation is impossible")
            previous_end = end

        # Find contiguous component boundaries closest to the desired record counts.
        best = None
        for first_cut in range(1, len(components) - 1):
            for second_cut in range(first_cut + 1, len(components)):
                chunks = (components[:first_cut], components[first_cut:second_cut], components[second_cut:])
                counts = [sum(len(component) for component in chunk) for chunk in chunks]
                score = sum((counts[i] - target_sizes[i]) ** 2 for i in range(3))
                candidate = (score, first_cut, second_cut, chunks)
                if best is None or candidate[:3] < best[:3]:
                    best = candidate
        if best is None:
            raise ValueError("at least three distinct group/user components are required for non-empty splits")
        for split_index, chunk in enumerate(best[3]):
            split_records[split_index] = [record_ids[i] for component in chunk for i in component]
    else:
        rng = random.Random(seed)
        component_order = list(components)
        rng.shuffle(component_order)
        component_order.sort(key=lambda component: -len(component))
        for component in component_order:
            eligible = [i for i in range(len(SPLIT_NAMES)) if len(split_records[i]) < target_sizes[i]]
            if not eligible:
                eligible = list(range(len(SPLIT_NAMES)))
            chosen = min(
                eligible,
                key=lambda i: (len(split_records[i]) / target_sizes[i], len(split_records[i]), i),
            )
            split_records[chosen].extend(record_ids[index] for index in component)

    manifest = {
        split_name: sorted(split_records[index])
        for index, split_name in enumerate(SPLIT_NAMES)
    }
    validate_manifest(records, manifest)
    return manifest
