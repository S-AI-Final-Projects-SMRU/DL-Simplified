import json
import unittest
from pathlib import Path

from pipeline import build_split_manifest, validate_manifest

FIXTURE = Path(__file__).with_name("fixture.json")


class SplitManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def test_fixture_has_six_records_and_expected_pixel_patterns(self):
        self.assertEqual(len(self.records), 6)
        zeros = [row for row in self.records if row["label"] == 0]
        diagonals = [row for row in self.records if row["label"] == 1]
        self.assertEqual(len(zeros), 3)
        self.assertTrue(all(all(pixel == 0 for line in row["pixels"] for pixel in line) for row in zeros))
        self.assertEqual(len(diagonals), 3)
        expected = [[255, 0, 0, 0], [0, 255, 0, 0], [0, 0, 255, 0], [0, 0, 0, 255]]
        self.assertTrue(all(row["pixels"] == expected for row in diagonals))

    def test_manifest_is_deterministic_and_has_explicit_splits(self):
        first = build_split_manifest(self.records, seed=42)
        second = build_split_manifest(self.records, seed=42)
        self.assertEqual(first, second)
        self.assertEqual(set(first), {"train", "validation", "test"})
        validate_manifest(self.records, first)

    def test_default_manifest_matches_checked_in_record_ids(self):
        expected = {
            "train": ["diagonal-02", "zero-01"],
            "validation": ["diagonal-03", "zero-03"],
            "test": ["diagonal-01", "zero-02"],
        }
        actual = json.loads(Path(__file__).with_name("manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(actual, expected)
        self.assertEqual(build_split_manifest(self.records), expected)

    def test_split_ids_are_disjoint_and_cover_fixture(self):
        manifest = build_split_manifest(self.records)
        split_sets = [set(manifest[name]) for name in ("train", "validation", "test")]
        self.assertEqual(len(split_sets[0] & split_sets[1]), 0)
        self.assertEqual(len(split_sets[0] & split_sets[2]), 0)
        self.assertEqual(len(split_sets[1] & split_sets[2]), 0)
        self.assertEqual(set.union(*split_sets), {row["record_id"] for row in self.records})
        labels = {row["record_id"]: row["label"] for row in self.records}
        for split in manifest.values():
            self.assertEqual(len(split), 2)
            self.assertEqual({labels[record_id] for record_id in split}, {0, 1})

    def test_each_group_stays_in_one_split(self):
        records = [dict(row) for row in self.records]
        records[1]["group_id"] = records[0]["group_id"]
        manifest = build_split_manifest(records)
        validate_manifest(records, manifest)
        split_for = {record_id: name for name, ids in manifest.items() for record_id in ids}
        self.assertEqual(split_for[records[0]["record_id"]], split_for[records[1]["record_id"]])

    def test_validator_rejects_duplicate_record_ids(self):
        records = [dict(row) for row in self.records]
        records[1]["record_id"] = records[0]["record_id"]
        with self.assertRaisesRegex(ValueError, "duplicate record_id"):
            build_split_manifest(records)

    def test_validator_rejects_group_leakage(self):
        records = [dict(row) for row in self.records]
        records[1]["group_id"] = records[0]["group_id"]
        bad = {"train": ["zero-01"], "validation": ["zero-02"], "test": ["zero-03", "diagonal-01", "diagonal-02", "diagonal-03"]}
        with self.assertRaisesRegex(ValueError, "group_id crosses splits"):
            validate_manifest(records, bad)

    def test_validator_rejects_missing_or_unknown_manifest_ids(self):
        bad = {"train": ["zero-01"], "validation": ["unknown"], "test": []}
        with self.assertRaisesRegex(ValueError, "manifest record IDs differ"):
            validate_manifest(self.records, bad)

    def test_requires_three_distinct_groups_for_nonempty_splits(self):
        records = [dict(row, group_id="same") for row in self.records]
        with self.assertRaisesRegex(ValueError, "three distinct group/user components"):
            build_split_manifest(records)

    def test_time_aware_records_are_chronological_and_keep_users_together(self):
        records = [dict(row) for row in self.records]
        for index, row in enumerate(records):
            row["timestamp"] = f"2026-01-{index + 1:02d}T00:00:00Z"
        records[0]["user_id"] = "same-user"
        records[1]["user_id"] = "same-user"
        manifest = build_split_manifest(records)
        validate_manifest(records, manifest)
        split_for = {record_id: name for name, ids in manifest.items() for record_id in ids}
        self.assertEqual(split_for[records[0]["record_id"]], split_for[records[1]["record_id"]])
        time_ranges = []
        for split_name in ("train", "validation", "test"):
            dates = [row["timestamp"] for row in records if split_for[row["record_id"]] == split_name]
            time_ranges.append((min(dates), max(dates)))
        self.assertLessEqual(time_ranges[0][1], time_ranges[1][0])
        self.assertLessEqual(time_ranges[1][1], time_ranges[2][0])

    def test_time_aware_split_rejects_interleaved_group_times(self):
        records = [dict(row) for row in self.records]
        for index, row in enumerate(records):
            row["timestamp"] = f"2026-01-{index + 1:02d}T00:00:00Z"
        records[0]["group_id"] = "spans-time"
        records[3]["group_id"] = "spans-time"
        with self.assertRaisesRegex(ValueError, "overlap in time"):
            build_split_manifest(records)

    def test_rejects_invalid_split_fractions(self):
        with self.assertRaisesRegex(ValueError, "sum to 1"):
            build_split_manifest(self.records, fractions=(0.5, 0.3, 0.3))


if __name__ == "__main__":
    unittest.main()
