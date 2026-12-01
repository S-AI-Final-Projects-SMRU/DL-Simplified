"""Small, dependency-free validator for the synthetic image contract."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral, Real


@dataclass(frozen=True)
class ValidationIssue:
    record_id: str
    field: str
    reason: str

    def __str__(self) -> str:
        return f"record {self.record_id!r}, field {self.field}: {self.reason}"


def validate_records(records: Sequence[Mapping[str, object]]) -> list[ValidationIssue]:
    """Return every contract violation without dropping or mutating records.

    Each record must have a unique non-empty record_id, a non-empty group_id,
    a 4x4 grayscale pixel matrix containing finite numbers from 0 to 255, and
    a binary integer label (0 or 1).
    """
    issues: list[ValidationIssue] = []
    seen_ids: set[str] = set()

    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            issues.append(ValidationIssue(f"index:{index}", "record", "must be an object"))
            continue

        raw_id = record.get("record_id")
        record_id = raw_id if isinstance(raw_id, str) and raw_id else f"index:{index}"
        if not isinstance(raw_id, str) or not raw_id.strip():
            issues.append(ValidationIssue(record_id, "record_id", "must be a non-empty string"))
        elif raw_id in seen_ids:
            issues.append(ValidationIssue(record_id, "record_id", "must be unique"))
        else:
            seen_ids.add(raw_id)

        group_id = record.get("group_id")
        if not isinstance(group_id, str) or not group_id.strip():
            issues.append(ValidationIssue(record_id, "group_id", "must be a non-empty string"))

        pixels = record.get("pixels")
        if not isinstance(pixels, Sequence) or isinstance(pixels, (str, bytes)) or len(pixels) != 4:
            issues.append(ValidationIssue(record_id, "pixels", "must contain exactly 4 rows"))
        else:
            for row_index, row in enumerate(pixels):
                if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) != 4:
                    issues.append(ValidationIssue(record_id, "pixels", f"row {row_index} must contain exactly 4 values"))
                    continue
                for column_index, value in enumerate(row):
                    if isinstance(value, bool) or not isinstance(value, Real):
                        reason = "must be a numeric grayscale value from 0 to 255"
                    elif not float("-inf") < float(value) < float("inf") or not 0 <= value <= 255:
                        reason = "must be a finite grayscale value from 0 to 255"
                    else:
                        continue
                    issues.append(ValidationIssue(record_id, f"pixels[{row_index}][{column_index}]", reason))

        label = record.get("label")
        if isinstance(label, bool) or not isinstance(label, Integral) or label not in (0, 1):
            issues.append(ValidationIssue(record_id, "label", "must be integer 0 or 1"))

    return issues
