"""Automated tests for the English Sentiment Analysis FastAPI backend."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from api import sanitize_windows_sslkeylogfile
from api.app import app, create_app
from api.model_manager import ModelManager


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
class SentimentAPITests(unittest.TestCase):
    """End-to-end API tests using FastAPI TestClient against verified local artifacts."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._client_ctx = TestClient(app)
        cls.client = cls._client_ctx.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._client_ctx.__exit__(None, None, None)

    def test_health_endpoint(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("application/json", resp.headers.get("content-type", ""))
        data = resp.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["models_loaded"], 2)
        self.assertEqual(data["available_models"], ["tfidf_logreg", "bert"])

    def test_models_listing_only_verified_models(self) -> None:
        resp = self.client.get("/models")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["count"], 2)
        self.assertEqual(data["default_model"], "tfidf_logreg")

        by_key = {m["key"]: m for m in data["models"]}
        self.assertEqual(set(by_key.keys()), {"tfidf_logreg", "bert"})

        for unverified in ("distilbert", "roberta", "albert", "electra", "deberta"):
            self.assertNotIn(unverified, by_key)

        baseline = by_key["tfidf_logreg"]
        self.assertEqual(baseline["status"], "available")
        self.assertTrue(baseline["evaluated"])
        self.assertFalse(baseline["experimental"])
        self.assertTrue(baseline["fair_comparison"])
        self.assertTrue(baseline["loaded"])
        self.assertIsNotNone(baseline["metrics"])

        bert = by_key["bert"]
        self.assertEqual(bert["status"], "experimental")
        self.assertFalse(bert["evaluated"])
        self.assertTrue(bert["experimental"])
        self.assertFalse(bert["fair_comparison"])
        self.assertTrue(bert["loaded"])
        self.assertIn("Experimental CPU-subset", bert["note"])

    def test_predict_valid_tfidf_logreg(self) -> None:
        pos_resp = self.client.post(
            "/predict",
            json={
                "text": "This movie was absolutely wonderful! The story was engaging and the acting was superb.",
                "model": "tfidf_logreg",
            },
        )
        self.assertEqual(pos_resp.status_code, 200)
        pos_data = pos_resp.json()
        self.assertEqual(pos_data["sentiment"], "Positive")
        self.assertGreater(pos_data["confidence"], 0.5)
        self.assertEqual(pos_data["model"], "tfidf_logreg")
        self.assertFalse(pos_data["experimental"])
        self.assertIsNone(pos_data["warning"])
        self.assertAlmostEqual(
            pos_data["probabilities"]["Positive"] + pos_data["probabilities"]["Negative"],
            1.0,
            places=4,
        )

        neg_resp = self.client.post(
            "/predict",
            json={
                "text": "Worst movie ever. A total waste of time with horrible acting and a boring plot.",
                "model": "tfidf_logreg",
            },
        )
        self.assertEqual(neg_resp.status_code, 200)
        neg_data = neg_resp.json()
        self.assertEqual(neg_data["sentiment"], "Negative")
        self.assertGreater(neg_data["confidence"], 0.5)

    def test_predict_valid_bert_experimental(self) -> None:
        resp = self.client.post(
            "/predict",
            json={
                "text": "A deeply moving masterpiece with unforgettable performances.",
                "model": "bert",
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["sentiment"], "Positive")
        self.assertEqual(data["model"], "bert")
        self.assertTrue(data["experimental"])
        self.assertIsNotNone(data["warning"])
        self.assertIn("Experimental CPU-subset", data["warning"])

        neg_resp = self.client.post(
            "/predict",
            json={
                "text": "Worst movie ever. Boring plot, terrible acting, and total waste of time.",
                "model": "bert",
            },
        )
        self.assertEqual(neg_resp.status_code, 200)
        neg_data = neg_resp.json()
        self.assertEqual(neg_data["sentiment"], "Negative")
        self.assertTrue(neg_data["experimental"])

    def test_predict_invalid_and_unavailable_model_names(self) -> None:
        for bad_model in ("distilbert", "roberta", "albert", "electra", "deberta", "nonexistent"):
            resp = self.client.post(
                "/predict",
                json={"text": "Nice film.", "model": bad_model},
            )
            self.assertEqual(resp.status_code, 400)
            self.assertIn("application/json", resp.headers.get("content-type", ""))
            data = resp.json()
            self.assertEqual(data["error"], "model_not_available")
            self.assertEqual(data["available_models"], ["tfidf_logreg", "bert"])

        empty_model_resp = self.client.post(
            "/predict",
            json={"text": "Nice film.", "model": "   "},
        )
        self.assertEqual(empty_model_resp.status_code, 422)
        self.assertIn("application/json", empty_model_resp.headers.get("content-type", ""))
        self.assertEqual(empty_model_resp.json()["error"], "validation_error")

    def test_predict_empty_whitespace_and_html_only_input(self) -> None:
        for bad_text in ("", "   \n\t  ", "<br /> <br/>"):
            resp = self.client.post(
                "/predict",
                json={"text": bad_text, "model": "tfidf_logreg"},
            )
            self.assertEqual(resp.status_code, 422)
            self.assertIn("application/json", resp.headers.get("content-type", ""))
            data = resp.json()
            self.assertEqual(data["error"], "validation_error")
            self.assertTrue(data["message"])

    def test_errors_always_return_json(self) -> None:
        not_found = self.client.get("/does-not-exist")
        self.assertEqual(not_found.status_code, 404)
        self.assertIn("application/json", not_found.headers.get("content-type", ""))
        self.assertEqual(not_found.json()["error"], "http_error")

        bad_json = self.client.post(
            "/predict",
            content="{not-valid-json",
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(bad_json.status_code, 422)
        self.assertIn("application/json", bad_json.headers.get("content-type", ""))
        self.assertEqual(bad_json.json()["error"], "validation_error")

    def test_sslkeylogfile_sanitization(self) -> None:
        prev = os.environ.get("SSLKEYLOGFILE")
        try:
            os.environ["SSLKEYLOGFILE"] = r"\\.\aswMonFltProxy\0249611ef25b022d"
            if os.name == "nt":
                self.assertTrue(sanitize_windows_sslkeylogfile())
                self.assertNotIn("SSLKEYLOGFILE", os.environ)
        finally:
            if prev is None:
                os.environ.pop("SSLKEYLOGFILE", None)
            else:
                os.environ["SSLKEYLOGFILE"] = prev

    def test_incomplete_model_directory_not_exposed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_models = Path(tmpdir) / "models"
            tmp_results = Path(tmpdir) / "results"
            (tmp_models / "distilbert").mkdir(parents=True)
            (tmp_models / "distilbert" / "config.json").write_text("{}", encoding="utf-8")
            (tmp_models / "roberta").mkdir(parents=True)
            tmp_results.mkdir(parents=True)

            isolated_app = create_app(ModelManager(models_dir=tmp_models, results_dir=tmp_results))
            with TestClient(isolated_app) as isolated_client:
                health = isolated_client.get("/health").json()
                self.assertEqual(health["status"], "degraded")
                self.assertEqual(health["models_loaded"], 0)
                self.assertEqual(health["available_models"], [])
                models = isolated_client.get("/models").json()
                self.assertEqual(models["count"], 0)

    def test_corrupted_model_excluded_safely(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_models = Path(tmpdir) / "models"
            tmp_results = Path(tmpdir) / "results"
            (tmp_models / "roberta").mkdir(parents=True)
            (tmp_models / "roberta" / "config.json").write_text('{"model_type": "roberta"}', encoding="utf-8")
            (tmp_models / "roberta" / "model.safetensors").write_bytes(b"corrupted-not-safetensors")
            (tmp_models / "roberta" / "tokenizer.json").write_text("{}", encoding="utf-8")
            tmp_results.mkdir(parents=True)

            isolated_app = create_app(ModelManager(models_dir=tmp_models, results_dir=tmp_results))
            with TestClient(isolated_app) as isolated_client:
                health = isolated_client.get("/health").json()
                self.assertEqual(health["models_loaded"], 0)
                self.assertEqual(health["available_models"], [])

    def test_all_seven_models_exposed_when_verified(self) -> None:
        import json
        from unittest.mock import patch

        keys = ["tfidf_logreg", "distilbert", "bert", "roberta", "albert", "electra", "deberta"]
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_models = Path(tmpdir) / "models"
            tmp_results = Path(tmpdir) / "results"
            tmp_results.mkdir(parents=True)
            for key in keys:
                mdir = tmp_models / key
                mdir.mkdir(parents=True)
                if key == "tfidf_logreg":
                    (mdir / "tfidf_vectorizer.joblib").write_bytes(b"stub")
                    (mdir / "logreg_model.joblib").write_bytes(b"stub")
                else:
                    (mdir / "config.json").write_text("{}", encoding="utf-8")
                    (mdir / "model.safetensors").write_bytes(b"stub")
                    (mdir / "tokenizer.json").write_text("{}", encoding="utf-8")
                (tmp_results / f"{key}.json").write_text(
                    json.dumps(
                        {
                            "model_key": key,
                            "cpu_fallback_active": False,
                            "evaluation_scope": "Full fair test split",
                            "test_metrics": {"accuracy": 0.91, "precision": 0.91, "recall": 0.91, "f1": 0.91},
                        }
                    ),
                    encoding="utf-8",
                )

            mgr = ModelManager(models_dir=tmp_models, results_dir=tmp_results)
            with patch.object(ModelManager, "_load_handle", return_value={"stub": True}):
                isolated_app = create_app(mgr)
                with TestClient(isolated_app) as isolated_client:
                    models_resp = isolated_client.get("/models").json()
                    self.assertEqual(models_resp["count"], 7)
                    returned_keys = [m["key"] for m in models_resp["models"]]
                    self.assertEqual(returned_keys, keys)
                    for m in models_resp["models"]:
                        self.assertFalse(m["experimental"])
                        self.assertTrue(m["fair_comparison"])
                        self.assertTrue(m["evaluated"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
