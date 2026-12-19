"""Tests for the advanced checks: multivariate drift, concept drift,
fairness/slice analysis, statistical rigor, alert processing, the CLI
subcommands and the HTTP API."""
import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

from src.alerts import deduplicate_alerts, escalate_alerts, webhook_payload
from src.concept_drift import cusum, page_hinkley, sliding_window_performance
from src.fairness import detect_slice_column, slice_analysis
from src.metrics import ks_p_value, sample_size_warnings
from src.monitor import build_report, load_config, main, render_markdown
from src.multivariate import correlation_shift, pearson_correlation
from src.server import create_server


def _rows(n, channel="web", prediction=0, label=0):
    return [{"timestamp": f"2026-12-01T{i // 60:02d}:{i % 60:02d}:00",
             "age": 30 + (i % 20), "income_k": 40 + (i % 30),
             "channel": channel, "prediction": prediction,
             "label": label} for i in range(n)]


class TestMultivariateDrift(unittest.TestCase):
    def test_pearson_known_values(self):
        self.assertAlmostEqual(pearson_correlation([1, 2, 3, 4], [2, 4, 6, 8]), 1.0)
        self.assertAlmostEqual(pearson_correlation([1, 2, 3, 4], [8, 6, 4, 2]), -1.0)
        self.assertAlmostEqual(pearson_correlation([1, 2, 3, 4], [1, -1, -1, 1]), 0.0)

    def test_pearson_undefined_cases(self):
        self.assertIsNone(pearson_correlation([1, 1, 1], [1, 2, 3]))  # no variance
        self.assertIsNone(pearson_correlation([1, 2], [1, 2]))        # too few
        self.assertIsNone(pearson_correlation([None, None], [1, 2]))  # all missing

    def test_correlation_shift_detects_broken_relationship(self):
        reference = [{"x": i, "y": 2 * i} for i in range(50)]          # r = 1
        current = [{"x": i, "y": (i * 37) % 50} for i in range(50)]     # r ~ 0
        result = correlation_shift(reference, current, ["x", "y"])
        self.assertGreater(result["max_abs_shift"], 0.8)
        self.assertEqual(result["pairs"][0]["pair"], "x~y")
        self.assertGreater(result["frobenius_norm"], 0)

    def test_correlation_shift_stable_is_near_zero(self):
        rows = [{"x": i, "y": i + (i % 3)} for i in range(60)]
        result = correlation_shift(rows, list(rows), ["x", "y"])
        self.assertAlmostEqual(result["max_abs_shift"], 0.0, places=9)


class TestConceptDrift(unittest.TestCase):
    def test_page_hinkley_detects_error_rate_jump(self):
        errors = [1 if i % 10 == 0 else 0 for i in range(200)] + [1, 0] * 50  # 10% -> 50%
        result = page_hinkley(errors)
        self.assertTrue(result["detected"])
        self.assertGreaterEqual(result["alarm_index"], 200)
        self.assertGreater(result["mean_error_after"], result["mean_error_before"])

    def test_page_hinkley_quiet_on_stable_stream(self):
        errors = [1 if i % 10 == 0 else 0 for i in range(500)]  # steady 10%
        self.assertFalse(page_hinkley(errors)["detected"])

    def test_cusum_detects_and_calibrates_target(self):
        errors = [0] * 100 + [1] * 100
        result = cusum(errors)
        self.assertTrue(result["detected"])
        self.assertEqual(result["target"], 0.0)  # baseline quarter all correct

    def test_cusum_quiet_on_stable_stream(self):
        errors = [1 if i % 10 == 0 else 0 for i in range(400)]
        self.assertFalse(cusum(errors)["detected"])

    def test_sliding_windows_overlap_and_cover_tail(self):
        config = load_config()
        windows = sliding_window_performance(_rows(250), config,
                                             window_size=100, step=50)
        self.assertEqual([w["start_index"] for w in windows], [0, 50, 100, 150])
        self.assertTrue(all(w["n"] == 100 for w in windows))
        self.assertTrue(all(w["accuracy"] == 1.0 for w in windows))


class TestFairness(unittest.TestCase):
    def test_detect_slice_column(self):
        rows = _rows(10, "web") + _rows(10, "mobile")
        self.assertEqual(detect_slice_column(rows, ["age", "channel"]), "channel")
        self.assertIsNone(detect_slice_column(rows, ["age", "income_k"]))

    def test_slice_disparity_flagged(self):
        config = load_config()
        reference = _rows(100, "web") + _rows(100, "branch")
        # branch slice: half the predictions wrong, all predicted positive
        current = (_rows(100, "web")
                   + _rows(50, "branch", prediction=1, label=1)
                   + _rows(50, "branch", prediction=1, label=0))
        result = slice_analysis(reference, current, config, ["age", "channel"])
        self.assertEqual(result["slice_column"], "channel")
        disparity = result["disparity_current"]
        self.assertEqual(disparity["worst_slice"], "branch")
        self.assertAlmostEqual(disparity["accuracy_gap"], 0.5)
        self.assertEqual(disparity["positive_rate_ratio"], 0.0)

    def test_small_slices_excluded_from_disparity(self):
        config = load_config()
        reference = _rows(100, "web") + _rows(100, "mobile")
        current = (_rows(100, "web") + _rows(100, "mobile")
                   + _rows(5, "kiosk", prediction=1, label=0))  # tiny, all wrong
        result = slice_analysis(reference, current, config, ["age", "channel"])
        self.assertEqual(result["small_slices"], ["kiosk"])
        self.assertEqual(result["disparity_current"]["accuracy_gap"], 0.0)


class TestStatisticalRigor(unittest.TestCase):
    def test_ks_p_value_extremes_and_monotonicity(self):
        self.assertEqual(ks_p_value(0.0, 100, 100), 1.0)
        self.assertLess(ks_p_value(1.0, 50, 50), 1e-6)
        self.assertGreater(ks_p_value(0.05, 500, 500),
                           ks_p_value(0.2, 500, 500))
        self.assertIsNone(ks_p_value(0.5, 0, 10))

    def test_ks_p_value_shrinks_with_sample_size(self):
        # Same effect size, more data -> stronger evidence.
        self.assertGreater(ks_p_value(0.15, 50, 50), ks_p_value(0.15, 1000, 1000))

    def test_sample_size_warnings(self):
        self.assertEqual(sample_size_warnings(500, 500, bins=10), [])
        warnings = sample_size_warnings(30, 500, bins=10)
        self.assertTrue(any("reference" in w for w in warnings))
        self.assertTrue(any("empty" in w for w in sample_size_warnings(0, 10)))


class TestAlertProcessing(unittest.TestCase):
    def _alert(self, severity, metric, subject):
        return {"severity": severity, "metric": metric, "subject": subject,
                "value": 1.0, "threshold": 0.5, "message": f"{subject} {metric}"}

    def test_deduplication_keeps_worst_and_counts(self):
        alerts = [self._alert("WARN", "psi", "age"),
                  self._alert("ALERT", "psi", "age"),
                  self._alert("WARN", "kl_divergence", "age")]
        result = deduplicate_alerts(alerts)
        self.assertEqual(len(result), 2)
        psi = next(a for a in result if a["metric"] == "psi")
        self.assertEqual(psi["severity"], "ALERT")
        self.assertEqual(psi["occurrences"], 2)

    def test_warning_cluster_escalates(self):
        alerts = [self._alert("WARN", m, "age")
                  for m in ("psi", "kl_divergence", "ks_statistic")]
        result = escalate_alerts(alerts)
        self.assertTrue(all(a["severity"] == "ALERT" for a in result))
        self.assertTrue(all("escalation_reason" in a for a in result))

    def test_persistent_warning_escalates(self):
        previous = [self._alert("WARN", "missing_rate", "income_k")]
        result = escalate_alerts(
            [self._alert("WARN", "missing_rate", "income_k")], previous)
        self.assertEqual(result[0]["severity"], "ALERT")
        self.assertIn("previous run", result[0]["escalation_reason"])

    def test_single_fresh_warning_not_escalated(self):
        result = escalate_alerts([self._alert("WARN", "psi", "age")])
        self.assertEqual(result[0]["severity"], "WARN")

    def test_webhook_payload_shape(self):
        report = build_report(_rows(100), _rows(100, prediction=1, label=0),
                              load_config())
        payload = webhook_payload(report)
        self.assertEqual(payload["event"], "model_monitor.alert")
        self.assertEqual(payload["status"], report["summary"]["status"])
        self.assertIn("generated_at", payload)
        self.assertIn("text", payload)
        json.dumps(payload)  # must be serialisable


class TestReportIntegration(unittest.TestCase):
    def test_report_has_advanced_sections(self):
        report = build_report(_rows(200), _rows(200, prediction=1, label=0),
                              load_config())
        for key in ("multivariate_drift", "concept_drift", "fairness",
                    "statistical_notes"):
            self.assertIn(key, report)
        self.assertIn("ks_p_value_approx", report["feature_drift"]["age"])
        text = render_markdown(report)
        for heading in ("## Multivariate drift", "## Concept drift",
                        "## Fairness / slice analysis", "## Statistical notes"):
            self.assertIn(heading, text)

    def test_cli_check_subcommand_and_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref, cur = Path(tmp) / "ref.json", Path(tmp) / "cur.json"
            ref.write_text(json.dumps(_rows(100)), encoding="utf-8")
            cur.write_text(json.dumps(_rows(100, prediction=1, label=0)),
                           encoding="utf-8")
            payload_path = Path(tmp) / "payload.json"
            with redirect_stdout(io.StringIO()):
                rc = main(["check", "--reference", str(ref), "--current", str(cur),
                           "--format", "json",
                           "--alert-payload", str(payload_path)])
            self.assertEqual(rc, 0)
            payload = json.loads(payload_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["source"], "model-ops-monitor")


class TestHttpApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = create_server("127.0.0.1", 0, load_config())
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever,
                                      daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def _request(self, path, body=None):
        url = f"http://127.0.0.1:{self.port}{path}"
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(
            url, data=data,
            headers={"Content-Type": "application/json"},
            method="POST" if body is not None else "GET")
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_health(self):
        status, body = self._request("/health")
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "ok")

    def test_check_returns_report(self):
        status, body = self._request("/check", {
            "reference": _rows(100),
            "current": _rows(100, prediction=1, label=0)})
        self.assertEqual(status, 200)
        self.assertEqual(body["summary"]["status"], "ALERT")
        self.assertIn("multivariate_drift", body)

    def test_check_rejects_bad_body_and_unknown_path(self):
        status, _ = self._request("/check", {"reference": []})
        self.assertEqual(status, 400)
        status, _ = self._request("/nope")
        self.assertEqual(status, 404)


if __name__ == "__main__":
    unittest.main()
