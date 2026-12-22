"""Integration tests for the Gradio GUI connected to the FastAPI backend."""

from __future__ import annotations

import unittest
from pathlib import Path

import httpx

from api.app import app
from gui.api_client import SentimentAPIClient, get_api_base_url
from gui.app import (
    build_gradio_app,
    fetch_model_catalog,
    format_model_notice_html,
    run_api_prediction,
)


class _ASGIBridgeTransport(httpx.BaseTransport):
    """Sync httpx transport bridging requests directly to the FastAPI ASGI app."""

    def __init__(self, client: httpx.Client) -> None:
        self._client = client

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        resp = self._client.request(
            method=request.method,
            url=str(request.url),
            headers=request.headers,
            content=request.content,
        )
        return httpx.Response(
            status_code=resp.status_code,
            headers=resp.headers,
            content=resp.content,
        )


_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ARTIFACTS_READY = (
    (_PROJECT_ROOT / "models" / "tfidf_logreg" / "tfidf_vectorizer.joblib").is_file()
    and (_PROJECT_ROOT / "models" / "tfidf_logreg" / "logreg_model.joblib").is_file()
    and any(
        (_PROJECT_ROOT / "models" / "bert" / name).is_file()
        for name in ("model.safetensors", "pytorch_model.bin")
    )
)
_ARTIFACTS_HINT = (
    "Trained artifacts are missing (models/tfidf_logreg/tfidf_vectorizer.joblib and "
    "models/bert/model.safetensors). Run notebooks/00_Data_Preprocessing_Baseline.ipynb first, "
    "then re-run the tests."
)


@unittest.skipUnless(_ARTIFACTS_READY, _ARTIFACTS_HINT)
class GUIIntegrationTests(unittest.TestCase):
    """Verify GUI-to-API client, model selection warnings, and error resilience."""

    @classmethod
    def setUpClass(cls) -> None:
        from fastapi.testclient import TestClient

        cls._tc_ctx = TestClient(app)
        cls._tc = cls._tc_ctx.__enter__()
        cls.client = SentimentAPIClient(
            base_url="http://testserver",
            transport=_ASGIBridgeTransport(cls._tc),
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tc_ctx.__exit__(None, None, None)

    def test_default_api_url_and_override(self) -> None:
        self.assertEqual(get_api_base_url(None), "http://127.0.0.1:8000")
        self.assertEqual(get_api_base_url("http://localhost:9000/"), "http://localhost:9000")

    def test_gui_has_no_local_model_loading_imports(self) -> None:
        gui_dir = Path(__file__).resolve().parent.parent / "gui"
        for py_file in gui_dir.glob("*.py"):
            src = py_file.read_text(encoding="utf-8")
            self.assertNotIn("import torch", src)
            self.assertNotIn("import joblib", src)
            self.assertNotIn("AutoModelForSequenceClassification", src)

    def test_dynamic_model_catalog_and_bert_selection_warning(self) -> None:
        choices, default_key, meta, err = fetch_model_catalog(self.client)
        self.assertIsNone(err)
        self.assertEqual(default_key, "tfidf_logreg")
        self.assertEqual([k for _, k in choices], ["tfidf_logreg", "bert"])

        bert_label = next(lbl for lbl, k in choices if k == "bert")
        self.assertIn("Experimental", bert_label)

        bert_notice = format_model_notice_html("bert", meta, api_url=self.client.base_url)
        self.assertIn("Experimental Model Selected", bert_notice)

        base_notice = format_model_notice_html("tfidf_logreg", meta, api_url=self.client.base_url)
        self.assertIn("Verified Model", base_notice)

    def test_prediction_flow_for_tfidf_and_bert(self) -> None:
        pos_html, _fig, _detail = run_api_prediction(
            "This movie was absolutely wonderful! Brilliant acting and engaging story.",
            "tfidf_logreg",
            self.client,
        )
        self.assertIn("Positive", pos_html)
        self.assertIn("Confidence Score", pos_html)
        self.assertIn("Inference Time:", pos_html)
        self.assertIn("tfidf_logreg", pos_html)
        self.assertNotIn("Experimental Warning", pos_html)

        neg_html, _fig2, _detail2 = run_api_prediction(
            "Worst film ever. Total waste of time and awful acting.",
            "tfidf_logreg",
            self.client,
        )
        self.assertIn("Negative", neg_html)
        self.assertIn("Inference Time:", neg_html)

        bert_html, _fig3, _detail3 = run_api_prediction(
            "A deeply moving masterpiece with unforgettable performances.",
            "bert",
            self.client,
        )
        self.assertIn("Positive", bert_html)
        self.assertIn("Experimental Warning", bert_html)
        self.assertIn("bert", bert_html)

    def test_defensive_error_handling_html_invalid_json_and_connect_error(self) -> None:
        html_transport = httpx.MockTransport(
            lambda req: httpx.Response(
                502,
                headers={"content-type": "text/html; charset=utf-8"},
                text="<!DOCTYPE html><html><body><h1>502 Bad Gateway</h1></body></html>",
            )
        )
        html_client = SentimentAPIClient(base_url="http://mock", transport=html_transport)
        res_html = html_client.predict("Great film!", "tfidf_logreg")
        self.assertFalse(res_html.ok)
        self.assertIn("HTML response instead of JSON", res_html.error)

        bad_json_transport = httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                headers={"content-type": "application/json"},
                text="{broken-json",
            )
        )
        bad_json_client = SentimentAPIClient(base_url="http://mock", transport=bad_json_transport)
        res_bad = bad_json_client.fetch_models()
        self.assertFalse(res_bad.ok)
        self.assertIn("Could not parse JSON", res_bad.error)

        def _raise_connect(_req: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("Connection refused")

        down_client = SentimentAPIClient(
            base_url="http://127.0.0.1:59999",
            transport=httpx.MockTransport(_raise_connect),
        )
        card_html, _fig, _detail = run_api_prediction("Good film", "tfidf_logreg", down_client)
        self.assertIn("Prediction Error", card_html)
        self.assertIn("Could not connect to FastAPI backend", card_html)

    def test_build_gradio_app_with_api_and_offline_fallback(self) -> None:
        demo_online = build_gradio_app(self.client)
        self.assertIsNotNone(demo_online)

        def _raise_connect(_req: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("Offline")

        offline_client = SentimentAPIClient(
            base_url="http://127.0.0.1:59999",
            transport=httpx.MockTransport(_raise_connect),
        )
        demo_offline = build_gradio_app(offline_client)
        self.assertIsNotNone(demo_offline)

    def test_gui_dropdown_refresh_with_seven_models(self) -> None:
        seven_payload = {
            "count": 7,
            "default_model": "tfidf_logreg",
            "models": [
                {
                    "key": k,
                    "display_name": f"Model {k}",
                    "short_name": k,
                    "model_type": "baseline" if k == "tfidf_logreg" else "transformer",
                    "status": "available",
                    "evaluated": True,
                    "experimental": False,
                    "fair_comparison": True,
                    "evaluation_scope": "Full fair test split",
                    "loaded": True,
                    "note": "Verified model.",
                    "metrics": {"accuracy": 0.9, "precision": 0.9, "recall": 0.9, "f1": 0.9},
                }
                for k in ["tfidf_logreg", "distilbert", "bert", "roberta", "albert", "electra", "deberta"]
            ],
        }
        seven_transport = httpx.MockTransport(
            lambda req: httpx.Response(200, json=seven_payload)
        )
        seven_client = SentimentAPIClient(base_url="http://mock7", transport=seven_transport)
        choices, dflt, meta, err = fetch_model_catalog(seven_client)
        self.assertIsNone(err)
        self.assertEqual(dflt, "tfidf_logreg")
        self.assertEqual(len(choices), 7)
        for label, _key in choices:
            self.assertNotIn("Experimental", label)
        bert_notice = format_model_notice_html("bert", meta, api_url="http://mock7")
        self.assertIn("Verified Model", bert_notice)

    def test_comparison_and_evaluation_display(self) -> None:
        import matplotlib.pyplot as plt
        from gui.app import make_cm_fig_and_summary, make_comparison_fig
        from scripts.evaluate_comparison import build_comparison_dataframe

        df = build_comparison_dataframe()
        self.assertEqual(len(df), 7)
        tfidf_row = df[df["Model Key"] == "tfidf_logreg"].iloc[0]
        self.assertEqual(tfidf_row["Status"], "Executed")
        self.assertAlmostEqual(float(tfidf_row["Accuracy"]), 0.8893, places=4)
        pending_rows = df[df["Model Key"] != "tfidf_logreg"]
        self.assertTrue(pending_rows["Accuracy"].isna().all())

        comp_fig = make_comparison_fig("F1-Score")
        cm_fig, cm_html = make_cm_fig_and_summary("tfidf_logreg")
        self.assertIn("Evaluation Scope:", cm_html)
        self.assertIn("0.8899", cm_html)
        plt.close(comp_fig)
        plt.close(cm_fig)


if __name__ == "__main__":
    unittest.main(verbosity=2)
