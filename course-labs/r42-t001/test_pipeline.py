import json
import unittest
from pathlib import Path

from pipeline import validate_records


FIXTURE = Path(__file__).with_name("fixture.json")


class ValidateRecordsTests(unittest.TestCase):
    def setUp(self):
        self.records = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def test_synthetic_fixture_matches_contract(self):
        self.assertEqual(len(self.records), 6)
        self.assertEqual(validate_records(self.records), [])
        self.assertEqual([record["label"] for record in self.records], [0, 0, 0, 1, 1, 1])

    def test_missing_record_id_is_reported(self):
        del self.records[0]["record_id"]
        self.assertIn("record_id", {issue.field for issue in validate_records(self.records)})

    def test_bad_text_pixel_is_reported_with_location(self):
        self.records[0]["pixels"][2][1] = "dark"
        issues = validate_records(self.records)
        self.assertIn("pixels[2][1]", {issue.field for issue in issues})

    def test_out_of_range_numeric_pixel_is_reported(self):
        self.records[0]["pixels"][0][0] = 256
        issues = validate_records(self.records)
        self.assertTrue(any(issue.field == "pixels[0][0]" and "finite" in issue.reason for issue in issues))

    def test_wrong_tensor_shape_is_reported(self):
        self.records[0]["pixels"] = [[0, 0], [0, 0]]
        self.assertTrue(any(issue.field == "pixels" for issue in validate_records(self.records)))

    def test_invalid_label_is_reported(self):
        self.records[0]["label"] = 2
        self.assertTrue(any(issue.field == "label" for issue in validate_records(self.records)))

    def test_duplicate_record_id_is_reported(self):
        self.records[1]["record_id"] = self.records[0]["record_id"]
        self.assertTrue(any(issue.field == "record_id" and "unique" in issue.reason for issue in validate_records(self.records)))

    def test_issue_names_record_field_and_reason(self):
        self.records[0]["group_id"] = ""
        issue = next(issue for issue in validate_records(self.records) if issue.field == "group_id")
        self.assertIn("image-01", str(issue))
        self.assertIn("group_id", str(issue))
        self.assertIn("non-empty", str(issue))


if __name__ == "__main__":
    unittest.main()
