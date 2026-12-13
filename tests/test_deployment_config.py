"""Static checks for the deployment configuration.

These tests catch the most common ways the container/host configuration drifts
from the app: a missing Redis wiring, a hard-coded port, or dropped TLS headers.
They do not replace running the compose stack on a real host.
"""

import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


class TestRenderBlueprint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.blueprint = yaml.safe_load((ROOT / "render.yaml").read_text(encoding="utf-8"))

    def test_web_service_uses_docker_and_health_check(self):
        web = next(s for s in self.blueprint["services"] if s["type"] == "web")
        self.assertEqual(web["runtime"], "docker")
        self.assertEqual(web["healthCheckPath"], "/health")

    def test_key_value_is_wired_into_the_app(self):
        env = {
            item["key"]: item
            for item in next(
                s for s in self.blueprint["services"] if s["type"] == "web"
            )["envVars"]
        }
        self.assertEqual(env["HAIRSENSE_FORCE_HTTPS"]["value"], "1")
        redis = env["HAIRSENSE_REDIS_URL"]["fromService"]
        self.assertEqual(redis["type"], "keyvalue")
        self.assertEqual(redis["property"], "connectionString")
        self.assertTrue(
            any(
                service["type"] == "keyvalue" and service["name"] == redis["name"]
                for service in self.blueprint["services"]
            )
        )

    def test_blueprint_has_no_plaintext_secrets(self):
        raw = (ROOT / "render.yaml").read_text(encoding="utf-8").lower()
        self.assertNotIn("api_key=", raw)
        self.assertNotIn("secret=", raw)


class TestComposeAndDockerfile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
        cls.dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    def test_compose_runs_app_redis_and_nginx(self):
        self.assertEqual(set(self.compose["services"]), {"app", "redis", "nginx"})

    def test_app_waits_for_redis_and_uses_it(self):
        app = self.compose["services"]["app"]
        self.assertEqual(app["depends_on"]["redis"]["condition"], "service_healthy")
        self.assertIn("HAIRSENSE_REDIS_URL", app["environment"])

    def test_dockerfile_honors_injected_port(self):
        self.assertIn("ENV PORT=8000", self.dockerfile)
        self.assertIn("${PORT:-8000}", self.dockerfile)
        self.assertIn("HEALTHCHECK", self.dockerfile)


class TestNginxConfig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nginx = (ROOT / "deploy" / "nginx.conf").read_text(encoding="utf-8")

    def test_redirects_http_to_https(self):
        self.assertRegex(self.nginx, r"return 301 https://\$host\$request_uri;")

    def test_sets_transport_and_content_security_headers(self):
        headers = (
            "Strict-Transport-Security",
            "Content-Security-Policy",
            "X-Content-Type-Options",
        )
        for header in headers:
            self.assertIn(header, self.nginx)

    def test_caps_upload_size(self):
        self.assertRegex(self.nginx, r"client_max_body_size\s+12m;")


if __name__ == "__main__":
    unittest.main()
