import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


class WebAdapterSmokeTests(unittest.TestCase):
    def test_service_discovers_selected_datasets_and_cases(self):
        from web_app.services.simulation import simulation_service

        datasets = simulation_service.get_datasets()
        dataset_ids = {item["id"] for item in datasets}

        self.assertEqual({"data/cases"}, dataset_ids)

        dataset = next(item for item in datasets if item["id"] == "data/cases")
        self.assertEqual(20, dataset["case_count"])
        self.assertNotIn("path", dataset)

        cases = simulation_service.get_available_cases(dataset["id"])
        self.assertGreater(len(cases), 0)
        self.assertIn("victims_count", cases[0])
        self.assertIn("steps_count", cases[0])

        detail = simulation_service.get_case_detail(dataset["id"], cases[0]["id"])
        self.assertIsNotNone(detail)
        self.assertGreater(len(detail["victims"]), 0)
        self.assertGreater(len(detail["attack_chain"]), 0)
        self.assertGreater(len(detail["business_chain"]), 0)

    def test_service_exposes_techniques_and_ablation_methods(self):
        from web_app.services.simulation import simulation_service

        techniques = simulation_service.get_techniques()
        self.assertGreaterEqual(len(techniques), 9)
        self.assertTrue(all("value" in item and "label" in item for item in techniques))

        methods = simulation_service.get_ablation_methods()
        method_ids = {item["name"] for item in methods}
        self.assertIn("full", method_ids)
        self.assertIn("no_rag", method_ids)
        self.assertIn("minimal", method_ids)

    def test_app_registers_required_public_routes(self):
        try:
            import fastapi  # noqa: F401
        except ImportError:
            self.skipTest("FastAPI is not installed; install requirements.txt")
        from web_app.main import app

        route_paths = {getattr(route, "path", "") for route in app.routes}
        expected = {
            "/",
            "/attack-chain-demo",
            "/attack-chain-demo/",
            "/api/datasets",
            "/api/cases",
            "/api/cases/{case_id}",
            "/api/techniques",
            "/api/ablation-methods",
            "/api/experiments/{run_id}",
            "/ws/simulation/{client_id}",
        }

        self.assertTrue(expected.issubset(route_paths))

    def test_attack_chain_demo_route_serves_the_shared_shell(self):
        try:
            from fastapi.testclient import TestClient
        except ImportError:
            self.skipTest("FastAPI is not installed; install requirements.txt")
        from web_app.main import app

        client = TestClient(app)
        response = client.get("/attack-chain-demo")

        self.assertEqual(response.status_code, 200)
        self.assertIn("/static/js/app.js", response.text)


if __name__ == "__main__":
    unittest.main()
