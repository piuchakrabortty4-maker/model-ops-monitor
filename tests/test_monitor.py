import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from src.generate_sample import generate
from src.ingest import load_records
from src.monitor import build_report, load_config, main, render_markdown


def _rows(n, age, prediction, label, start_day=1):
    return [{"timestamp": f"2026-12-{start_day:02d}T{i % 24:02d}:00:00",
             "age": age + (i % 5), "channel": "web",
             "prediction": prediction, "label": label} for i in range(n)]


class TestMonitor(unittest.TestCase):
    def setUp(self):
        self.config = load_config()

    def test_stable_windows_produce_no_alerts(self):
        reference = _rows(100, 35, 0, 0)
        report = build_report(reference, list(reference), self.config)
        self.assertEqual(report["summary"]["status"], "OK")
        self.assertEqual(report["alerts"], [])

    def test_drift_and_accuracy_decay_raise_alerts(self):
        reference = _rows(200, 35, 0, 0)
        current = _rows(200, 70, 1, 0)  # older, all predicted positive, all wrong
        report = build_report(reference, current, self.config)
        self.assertEqual(report["summary"]["status"], "ALERT")
        metrics = {a["metric"] for a in report["alerts"]}
        self.assertIn("psi", metrics)
        self.assertIn("accuracy_drop", metrics)

    def test_missing_column_is_an_alert(self):
        reference = _rows(50, 35, 0, 0)
        current = [{k: v for k, v in row.items() if k != "channel"}
                   for row in reference]
        report = build_report(reference, current, self.config)
        self.assertTrue(any(a["metric"] == "schema_drift"
                            and a["severity"] == "ALERT" for a in report["alerts"]))

    def test_custom_thresholds_are_respected(self):
        config = load_config()
        config["thresholds"].update({k: 999 for k in config["thresholds"]})
        report = build_report(_rows(100, 35, 0, 0), _rows(100, 70, 1, 0), config)
        drift_alerts = [a for a in report["alerts"] if a["metric"] == "psi"]
        self.assertEqual(drift_alerts, [])

    def test_performance_windows_split_current(self):
        reference = _rows(100, 35, 0, 0)
        current = _rows(100, 35, 0, 0)
        report = build_report(reference, current, self.config)
        windows = report["performance"]["current_windows"]
        self.assertEqual(len(windows), 4)
        self.assertEqual(sum(w["n"] for w in windows), 100)
        self.assertTrue(all(w["accuracy"] == 1.0 for w in windows))

    def test_markdown_report_has_all_sections(self):
        report = build_report(_rows(50, 35, 0, 0), _rows(50, 60, 1, 0), self.config)
        text = render_markdown(report)
        for heading in ("## Drift", "## Data quality", "## Performance", "## Alerts"):
            self.assertIn(heading, text)

    def test_report_is_json_serialisable(self):
        report = build_report(_rows(50, 35, 0, 0), _rows(50, 60, 1, 0), self.config)
        parsed = json.loads(json.dumps(report))
        self.assertIn("feature_drift", parsed)
        self.assertIn("prediction_drift", parsed)

    def test_sample_generator_shows_drift_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref_path, cur_path = generate(tmp, rows=300, seed=7)
            report = build_report(load_records(ref_path), load_records(cur_path),
                                  self.config)
        self.assertGreater(report["feature_drift"]["age"]["psi"], 0.1)
        self.assertLess(report["performance"]["current"]["accuracy"],
                        report["performance"]["reference"]["accuracy"])
        self.assertNotEqual(report["summary"]["status"], "OK")

    def test_cli_json_and_markdown_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref_path, cur_path = generate(tmp, rows=100, seed=3)
            out = io.StringIO()
            with redirect_stdout(out):
                rc = main(["--reference", str(ref_path), "--current", str(cur_path),
                           "--format", "json"])
            self.assertEqual(rc, 0)
            self.assertIn("summary", json.loads(out.getvalue()))

            report_path = Path(tmp) / "report.md"
            with redirect_stdout(io.StringIO()):
                rc = main(["--reference", str(ref_path), "--current", str(cur_path),
                           "--format", "md", "--output", str(report_path)])
            self.assertEqual(rc, 0)
            self.assertIn("# Model Operations Monitor Report",
                          report_path.read_text(encoding="utf-8"))

    def test_config_file_merges_thresholds(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps({"thresholds": {"psi_alert": 0.5}}),
                            encoding="utf-8")
            config = load_config(path)
        self.assertEqual(config["thresholds"]["psi_alert"], 0.5)
        self.assertEqual(config["thresholds"]["psi_warn"], 0.10)  # default kept


if __name__ == "__main__":
    unittest.main()
