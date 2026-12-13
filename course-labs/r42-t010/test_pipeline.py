import json
import tempfile
import unittest
from pathlib import Path
from pipeline import DEFAULT_CONFIG, SPLITS, load_config, predict, save_config, validate_config, validate_records
HERE = Path(__file__).parent

class SavedPipelineTests(unittest.TestCase):
    def setUp(self):
        self.records = json.loads((HERE / "fixture.json").read_text(encoding="utf-8"))
    def test_fixture_ids_groups_labels(self):
        self.assertEqual(len(self.records), 6)
        self.assertEqual(len({r["record_id"] for r in self.records}), 6)
        self.assertEqual(len({r["group_id"] for r in self.records}), 6)
        self.assertEqual([r["label"] for r in self.records], [0,0,0,1,1,1])
        validate_records(self.records)
    def test_explicit_disjoint_splits(self):
        ids = [x for values in SPLITS.values() for x in values]
        self.assertEqual(len(ids), 6)
        self.assertEqual(len(set(ids)), 6)
    def test_save_reload_preserves_outputs(self):
        before = predict(self.records, DEFAULT_CONFIG)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "pipeline.json"
            save_config(DEFAULT_CONFIG, p)
            after = predict(self.records, load_config(p))
        for a,b in zip(before, after):
            self.assertEqual(a["record_id"], b["record_id"])
            self.assertAlmostEqual(a["score"], b["score"], delta=1e-12)
            self.assertEqual(a["label"], b["label"])
    def test_json_not_pickle(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "pipeline.json"
            save_config(DEFAULT_CONFIG, p)
            self.assertEqual(json.loads(p.read_text()), DEFAULT_CONFIG)
            self.assertNotEqual(p.read_bytes()[:1], bytes([128]))
    def test_unknown_version_rejected(self):
        with self.assertRaisesRegex(ValueError, "unsupported config schema_version"):
            validate_config(dict(DEFAULT_CONFIG, schema_version=99))
    def test_bad_config_shape_rejected(self):
        with self.assertRaisesRegex(ValueError, "input_shape"):
            validate_config(dict(DEFAULT_CONFIG, input_shape=[3,4]))
    def test_bad_record_shape_rejected(self):
        records = [dict(r) for r in self.records]
        records[0]["pixels"] = [[0,0,0]]
        with self.assertRaisesRegex(ValueError, "shape 4x4"):
            predict(records, DEFAULT_CONFIG)
    def test_duplicate_record_id_rejected(self):
        records = [dict(r) for r in self.records]
        records[1]["record_id"] = records[0]["record_id"]
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_records(records)
if __name__ == "__main__":
    unittest.main()

