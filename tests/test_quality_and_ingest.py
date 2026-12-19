import json
import tempfile
import unittest
from pathlib import Path

from src.ingest import load_records
from src.quality import missing_rates, out_of_range_rates, schema_drift


class TestIngest(unittest.TestCase):
    def test_csv_types_and_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "logs.csv"
            path.write_text("timestamp,age,channel,prediction,label\n"
                            "2026-12-01T00:00:00,34,web,1,1\n"
                            "2026-12-01T01:00:00,,mobile,0,\n", encoding="utf-8")
            records = load_records(path)
        self.assertEqual(records[0]["age"], 34)
        self.assertEqual(records[0]["channel"], "web")
        self.assertIsNone(records[1]["age"])
        self.assertIsNone(records[1]["label"])

    def test_json_list_and_records_wrapper_and_jsonl(self):
        rows = [{"timestamp": "2026-12-01", "age": 30, "prediction": 1}]
        with tempfile.TemporaryDirectory() as tmp:
            for name, text in (("a.json", json.dumps(rows)),
                               ("b.json", json.dumps({"records": rows})),
                               ("c.jsonl", json.dumps(rows[0]) + "\n")):
                path = Path(tmp) / name
                path.write_text(text, encoding="utf-8")
                self.assertEqual(load_records(path), rows, name)

    def test_unsupported_extension_raises(self):
        with self.assertRaises(ValueError):
            load_records("logs.parquet")


class TestQuality(unittest.TestCase):
    def setUp(self):
        self.reference = [{"age": 30, "channel": "web"},
                          {"age": 40, "channel": "mobile"}]

    def test_missing_rates(self):
        records = [{"age": 30}, {"age": None}, {"age": 50}, {"age": ""}]
        self.assertEqual(missing_rates(records)["age"], 0.5)

    def test_schema_drift_missing_extra_and_type_change(self):
        current = [{"age": "old", "device": "ios"}, {"age": "young", "device": "web"}]
        drift = schema_drift(self.reference, current)
        self.assertEqual(drift["missing_columns"], ["channel"])
        self.assertEqual(drift["extra_columns"], ["device"])
        self.assertEqual(drift["type_changes"]["age"],
                         {"reference": "number", "current": "string"})

    def test_schema_drift_clean(self):
        drift = schema_drift(self.reference, self.reference)
        self.assertEqual(drift, {"missing_columns": [], "extra_columns": [],
                                 "type_changes": {}})

    def test_out_of_range_against_reference_range(self):
        current = [{"age": 35}, {"age": 99}, {"age": 10}, {"age": 40}]
        result = out_of_range_rates(self.reference, current)
        self.assertEqual(result["age"]["count"], 2)
        self.assertEqual(result["age"]["rate"], 0.5)
        self.assertEqual(result["age"]["allowed_range"], [30, 40])

    def test_out_of_range_config_range_overrides(self):
        current = [{"age": 35}, {"age": 99}]
        result = out_of_range_rates(self.reference, current, {"age": [0, 120]})
        self.assertEqual(result["age"]["rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
