"""
test_app.py - Automated Integration Test Suite for Fake News Detection REST API
Tests health, metrics, prediction, genuine Explainable AI (XAI) feature attribution,
security defenses including SSRF protection, and Rotten Tomatoes-style Media Platform Ratings.
"""

import sys
import unittest
from fastapi.testclient import TestClient

# Insert backend directory into path
sys.path.insert(0, 'backend')

from app.main import app

class TestFakeNewsAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_01_health_endpoint(self):
        """Test health check endpoint."""
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "OK")
        self.assertTrue(data["model_loaded"])
        self.assertTrue(data["vectorizer_loaded"])
        self.assertEqual(data["sample_count"], 450)

    def test_02_metrics_endpoint(self):
        """Test model evaluation metrics endpoint returning realistic benchmarks and per-class reports."""
        response = self.client.get("/metrics")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("accuracy", data)
        self.assertIn("f1_score", data)
        self.assertGreaterEqual(data["accuracy"], 0.85)
        self.assertLess(data["accuracy"], 1.0)
        self.assertLess(data["f1_score"], 1.0)
        self.assertEqual(data["total_samples"], 450)
        self.assertEqual(data["train_samples"], 360)
        self.assertEqual(data["test_samples"], 90)
        self.assertIn("per_class_metrics", data)
        self.assertIn("REAL", data["per_class_metrics"])
        self.assertIn("FAKE", data["per_class_metrics"])
        self.assertIn("confusion_matrix_labels", data)

    def test_03_predict_fake_news_text_with_xai(self):
        """Test text prediction with known clickbait fake news sample and verify XAI feature directions."""
        payload = {
            "text": "SHOCKING PROOF: Miracle cure for all illnesses suppressed by big pharma companies!"
        }
        response = self.client.post("/predict-text", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["label"], "FAKE")
        self.assertEqual(data["predicted_class"], "Likely Fake / Deceptive")
        self.assertGreaterEqual(data["fake_probability"], 0.5)
        self.assertIn("xai_highlights", data)
        self.assertIn("top_fake_contributors", data)
        self.assertIn("decision_score", data)
        self.assertIn("ai_disclaimer", data)
        
        # Verify that top fake contributors have positive coefficients / contributions
        for item in data["top_fake_contributors"]:
            self.assertGreater(item["contribution"], 0)
            self.assertEqual(item["direction"], "SUPPORTS_FAKE")

    def test_04_predict_real_news_text_with_xai(self):
        """Test text prediction with known authentic news sample and verify XAI feature directions."""
        payload = {
            "text": "Scientists at NASA's Jet Propulsion Laboratory confirmed data from the James Webb Space Telescope revealing atmospheric signatures on an exoplanet."
        }
        response = self.client.post("/predict-text", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["label"], "REAL")
        self.assertEqual(data["predicted_class"], "Likely Real / Credible")
        self.assertGreaterEqual(data["real_probability"], 0.5)
        self.assertGreaterEqual(data["credibility_score"], 50.0)
        self.assertIn("top_real_contributors", data)
        
        # Verify that top real contributors have negative contributions (reducing fake odds)
        for item in data["top_real_contributors"]:
            self.assertLess(item["contribution"], 0)
            self.assertEqual(item["direction"], "SUPPORTS_REAL")

    def test_05_predict_invalid_short_text(self):
        """Test error handling for empty or short text."""
        payload = {"text": "abc"}
        response = self.client.post("/predict-text", json=payload)
        self.assertEqual(response.status_code, 422)  # Pydantic validation error

    def test_06_ssrf_protection_localhost(self):
        """Test security defense blocking localhost and loopback SSRF attempts."""
        payload = {"url": "http://127.0.0.1:8000/admin"}
        response = self.client.post("/predict-url", json=payload)
        self.assertEqual(response.status_code, 422)
        self.assertIn("security", response.json()["detail"].lower())

    def test_07_ssrf_protection_unsupported_scheme(self):
        """Test security defense blocking unsupported schemes (e.g. file://)."""
        payload = {"url": "file:///etc/passwd"}
        response = self.client.post("/predict-url", json=payload)
        self.assertEqual(response.status_code, 422)
        self.assertIn("unsupported", response.json()["detail"].lower())

    def test_08_get_platforms_registry(self):
        """Test Rotten Tomatoes / IMDb style platform registry endpoints."""
        response = self.client.get("/platforms")
        self.assertEqual(response.status_code, 200)
        platforms = response.json()
        self.assertGreaterEqual(len(platforms), 10)
        
        # Verify Reuters exists with high Tomatometer score
        reuters = next((p for p in platforms if p["id"] == "reuters"), None)
        self.assertIsNotNone(reuters)
        self.assertGreaterEqual(reuters["tomatometer_score"], 90)
        self.assertEqual(reuters["tomatometer_status"], "Certified Credible")
        self.assertIn("aired_on", reuters)
        
        # Verify WhatsApp exists with Rotten score
        whatsapp = next((p for p in platforms if p["id"] == "whatsapp"), None)
        self.assertIsNotNone(whatsapp)
        self.assertLess(whatsapp["tomatometer_score"], 50)
        self.assertIn("Rotten", whatsapp["tomatometer_status"])

    def test_09_detect_platform_from_text_and_url(self):
        """Test automated detection of platform from news text and web domain."""
        # Test text mentioning BBC
        resp1 = self.client.get("/detect-platform?query=Special+report+aired+on+BBC+News+regarding+climate+summit")
        self.assertEqual(resp1.status_code, 200)
        data1 = resp1.json()
        self.assertTrue(data1["detected"])
        self.assertEqual(data1["platform"]["id"], "bbc-news")

        # Test URL with reuters domain
        resp2 = self.client.get("/detect-platform?url=https://www.reuters.com/world/article-12345")
        self.assertEqual(resp2.status_code, 200)
        data2 = resp2.json()
        self.assertTrue(data2["detected"])
        self.assertEqual(data2["platform"]["id"], "reuters")

    def test_10_rate_platform_endpoint(self):
        """Test submitting a community user rating (1-5 stars) to a platform."""
        rate_payload = {"stars": 5, "review_text": "Always factual and reliable news wire!"}
        response = self.client.post("/platforms/reuters/rate", json=rate_payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "success")
        self.assertEqual(data["platform_id"], "reuters")
        self.assertIn("new_audience_score", data)

    def test_11_investigate_speculative_claim(self):
        """Test live news investigation endpoint with a speculative claim."""
        payload = {
            "text": "US To Strike Iran Today? Trump Keeps World On Edge With 'Maybe' Response",
            "ml_label": "REAL",
            "ml_confidence": 50.7
        }
        response = self.client.post("/investigate", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("claim_text", data)
        self.assertIn("verdict", data)
        self.assertIn("confidence_level", data)
        self.assertIn("sources", data)
        self.assertIn("reasoning", data)
        self.assertIn("source_stats", data)
        # Should detect speculative language and not force into hard binary REAL/FAKE
        self.assertIn(data["verdict"], [
            "SPECULATIVE / UNCONFIRMED",
            "UNVERIFIED / INSUFFICIENT EVIDENCE",
            "MISLEADING",
            "PARTIALLY SUPPORTED",
            "VERIFIED / SUPPORTED"
        ])

    def test_12_investigate_empty_text(self):
        """Test error handling for empty / too short text in investigation."""
        payload = {"text": "abc"}
        response = self.client.post("/investigate", json=payload)
        self.assertEqual(response.status_code, 422)

    def test_13_investigate_evidence_sourcing_structure(self):
        """Test that evidence sources contain the required fields (title, url, publisher, relationship)."""
        payload = {
            "text": "Federal Reserve kept benchmark interest rates unchanged following inflation data.",
            "ml_label": "REAL",
            "ml_confidence": 95.0
        }
        response = self.client.post("/investigate", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        for source in data.get("sources", []):
            self.assertIn("title", source)
            self.assertIn("url", source)
            self.assertIn("publisher", source)
            self.assertIn("relationship", source)
            self.assertIn(source["relationship"], ["SUPPORTS", "CONTRADICTS", "CONTEXT", "INCONCLUSIVE"])

if __name__ == "__main__":
    unittest.main()
