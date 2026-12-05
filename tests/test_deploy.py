"""The Render blueprint must match the app it deploys and the Python version CI uses."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from uvicorn.importer import import_from_string

from app import app

ROOT = Path(__file__).resolve().parent.parent
BLUEPRINT = (ROOT / "render.yaml").read_text(encoding="utf-8")


class TestRenderBlueprint(unittest.TestCase):
    def test_start_command_serves_the_app_on_the_port_render_provides(self) -> None:
        command = re.search(r"startCommand:\s*(.+)", BLUEPRINT).group(1)
        self.assertIn("--host 0.0.0.0", command)
        self.assertIn("--port $PORT", command)
        target = re.search(r"uvicorn\s+(\S+)", command).group(1)
        self.assertIs(import_from_string(target), app)

    def test_health_check_path_is_a_live_route(self) -> None:
        path = re.search(r"healthCheckPath:\s*(\S+)", BLUEPRINT).group(1)
        self.assertEqual(TestClient(app).get(path).status_code, 200)

    def test_build_installs_the_pinned_requirements_on_the_python_ci_uses(self) -> None:
        self.assertIn("buildCommand: pip install -r requirements.txt", BLUEPRINT)
        version = re.search(r'key:\s*PYTHON_VERSION[^\n]*\n\s*value:\s*"?(\d+\.\d+)\.\d+', BLUEPRINT).group(1)
        workflow = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
        self.assertIn(f'python-version: "{version}"', workflow)


if __name__ == "__main__":
    unittest.main()
