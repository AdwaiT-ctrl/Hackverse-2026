"""Exercise the real Streamlit flow without sending reviews to an external service."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from google.genai import types
from streamlit.testing.v1 import AppTest

APP = Path(__file__).with_name("app.py")
CSV = b"review,rating\nWaited an hour,1\nHelpful team,5\nWaited for a call,3\n"


class DashboardTest(unittest.TestCase):
    def setUp(self):
        provider = patch("google.genai.Client", autospec=True)
        self.client = provider.start()
        self.addCleanup(provider.stop)
        self.models = self.client.return_value.models
        self.app = AppTest.from_file(str(APP), default_timeout=60).run()
        self.assertFalse(self.app.exception)
        self.app.file_uploader[0].upload("reviews.csv", CSV, "text/csv").run()

    def test_empty_key_prevents_requests(self):
        self.assertEqual(self.app.text_input[0].value, "")
        self.app.text_input[0].set_value("   ").run()
        self.assertFalse(self.app.button)
        self.assertIn("API key", self.app.info[0].value)
        self.client.assert_not_called()

    def test_errors_do_not_disclose_the_key(self):
        self.client.side_effect = RuntimeError("request contained fictional-test-value")
        self.app.text_input[0].set_value("fictional-test-value").run()
        self.app.button[0].click().run()
        self.assertFalse(self.app.exception)
        self.assertIn("Analysis failed", self.app.error[0].value)
        self.assertNotIn("fictional-test-value", self.app.error[0].value)

    def test_analysis_and_triage(self):
        analysis = {
            "primary_themes": [
                {
                    "theme_name": "Delays",
                    "keywords": ["waited"],
                    "evidence_samples": ["Waited an hour", "Waited for a call"],
                }
            ],
            "improvement_roadmap": [],
            "executive_summary": "Two reviews mention delays.",
        }
        triage = {
            "predicted_rating": 4,
            "identified_themes": ["Service"],
            "department_routing": "Front desk",
            "escalation_flag": False,
            "suggested_response": "Thanks for your feedback.",
        }
        self.models.generate_content.side_effect = [
            SimpleNamespace(text=json.dumps(item)) for item in (analysis, triage)
        ]
        self.models.embed_content.return_value = SimpleNamespace(
            embeddings=[
                types.ContentEmbedding(values=vector)
                for vector in ([1, 0, 1], [0, 1, 0], [0, 0, 1])
            ]
        )
        self.app.text_input[0].set_value("fictional-test-value").run()
        self.client.assert_not_called()
        self.app.button[0].click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(len(self.app.tabs), 5)
        data = self.app.session_state["ai_data"]
        self.assertEqual(data["clinic_summary"]["overall_rating_mean"], 3)
        self.assertEqual(data["theme_analysis"][0]["frequency_percentage"], 66.7)
        points = self.app.session_state["cluster_df"][["PCA_x", "PCA_y"]]
        self.assertEqual(points.shape, (3, 2))
        self.assertFalse(points.isna().any().any())
        self.app.text_area[0].set_value("Helpful team").run()
        self.app.button[1].click().run()
        self.assertFalse(self.app.exception)
        self.assertIn(triage["suggested_response"], [info.value for info in self.app.info])
        self.assertEqual(self.models.generate_content.call_count, 2)
        for call in self.models.generate_content.call_args_list:
            self.assertIsInstance(call.kwargs["config"], types.GenerateContentConfig)
