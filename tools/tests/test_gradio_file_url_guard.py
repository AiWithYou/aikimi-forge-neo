import base64
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gradio as gr
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.middleware.gzip import GZipMiddleware

from modules.aikimi_security.auth import install_remote_auth_middleware
from modules.aikimi_security.gradio_file_guard import (
    GradioExternalFileURLGuardMiddleware,
    install_gradio_file_url_guard,
    install_gradio_legacy_file_route,
)
from modules.aikimi_security.remote_access import exposure_reasons


def _app_with_middleware(*, nowebui=False, api=False, **options):
    from modules import initialize_util

    cmd_opts = SimpleNamespace(
        nowebui=nowebui, api=api, cors_allow_origins=None, cors_allow_origins_regex=None, **options
    )
    cmd_opts.webui_is_non_local = bool(exposure_reasons(cmd_opts))
    app = FastAPI()
    with patch.dict(sys.modules, {"modules.shared_cmd_options": SimpleNamespace(cmd_opts=cmd_opts)}):
        initialize_util.setup_middleware(app)
    return app


def _remote_api_options():
    return SimpleNamespace(
        listen=True,
        server_name=None,
        share=False,
        ngrok=None,
        nowebui=True,
        api=True,
        api_auth="api-user:api-pass",
        api_auth_path=None,
    )


def _basic_auth() -> str:
    encoded = base64.b64encode(b"api-user:api-pass").decode("ascii")
    return f"Basic {encoded}"


class GradioFileURLGuardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.asset = Path(self.temp.name) / "asset.js"
        self.asset.write_text("window.guardAsset = true;", encoding="utf-8")

    def build_app(self, *, subpath: str = "/aikimi"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ResourceWarning)
            with gr.Blocks() as blocks:
                gr.Markdown("file guard")
        app = gr.mount_gradio_app(
            FastAPI(),
            blocks,
            path=subpath,
            allowed_paths=[str(self.asset)],
        )
        install_gradio_file_url_guard(app)
        return app

    def test_external_current_and_legacy_routes_are_rejected_without_redirect(self):
        cases = (
            "/aikimi/gradio_api/file=http://redirect.invalid/path",
            "/aikimi/gradio_api/file=https://redirect.invalid/path",
            "/aikimi/gradio_api/file=//redirect.invalid/path",
            "/aikimi/gradio_api/file/https://redirect.invalid/legacy",
            "/aikimi/gradio_api/file=HTTPS://redirect.invalid/mixed-case",
            "/aikimi/gradio_api/file=https://user:private@redirect.invalid/path",
        )
        with TestClient(self.build_app()) as client:
            for method in ("GET", "HEAD"):
                for path in cases:
                    with self.subTest(method=method, path=path):
                        response = client.request(method, path, follow_redirects=False)
                        self.assertEqual(response.status_code, 403)
                        self.assertNotIn("location", response.headers)
                        self.assertNotIn("redirect.invalid", response.text)
                        self.assertNotIn("private", response.text)

    def test_percent_encoded_external_targets_are_rejected(self):
        cases = (
            "/aikimi/gradio_api/file=https%3A%2F%2Fredirect.invalid/path",
            "/aikimi/gradio_api/file=http%253A%252F%252Fredirect.invalid/double",
            "/aikimi/gradio_api/file=%2F%2Fredirect.invalid/protocol-relative",
            "/aikimi/gradio_api/file=https%3A%2F%2Fuser%3Aprivate%40redirect.invalid/path",
            "/aikimi/%67radio_api%2Ffile%3Dhttps%3A%2F%2Fredirect.invalid/encoded-route",
        )
        with TestClient(self.build_app()) as client:
            for path in cases:
                with self.subTest(path=path):
                    response = client.get(path, follow_redirects=False)
                    self.assertEqual(response.status_code, 403)
                    self.assertNotIn("location", response.headers)
                    self.assertNotIn("redirect.invalid", response.text)
                    self.assertNotIn("private", response.text)

    def test_exact_local_asset_is_unchanged_at_root_and_subpath(self):
        for subpath in ("/", "/aikimi"):
            with self.subTest(subpath=subpath), TestClient(self.build_app(subpath=subpath)) as client:
                route = "gradio_api/file=" + self.asset.as_posix()
                request_path = f"/{route}" if subpath == "/" else f"{subpath}/{route}"
                response = client.get(request_path)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertIn("window.guardAsset", response.text)

    def test_legacy_file_route_uses_gradio_allowlist_and_rejects_external_urls(self):
        from gradio.routes import App

        with gr.Blocks() as blocks:
            gr.Markdown("legacy file route")
        blocks.allowed_paths = [str(self.asset)]
        app = App.create_app(blocks)
        self.assertTrue(install_gradio_legacy_file_route(app))
        self.assertFalse(install_gradio_legacy_file_route(app))
        install_gradio_file_url_guard(app)

        with TestClient(app) as client:
            route = "/file=" + self.asset.as_posix()
            redirect = client.get(route, follow_redirects=False)
            self.assertEqual(redirect.status_code, 307)
            self.assertTrue(redirect.headers["location"].startswith("/gradio_api/file="))
            response = client.get(route)
            self.assertEqual(response.status_code, 200)
            self.assertIn("window.guardAsset", response.text)

            private = Path(self.temp.name) / "private.txt"
            private.write_text("private", encoding="utf-8")
            self.assertEqual(client.get("/file=" + private.as_posix()).status_code, 403)
            external = client.get("/file=https://redirect.invalid/path", follow_redirects=False)
            self.assertEqual(external.status_code, 403)
            self.assertNotIn("location", external.headers)

        with TestClient(app, root_path="/aikimi") as client:
            redirect = client.get(route, follow_redirects=False)
            self.assertEqual(redirect.status_code, 307)
            self.assertTrue(redirect.headers["location"].startswith("/aikimi/gradio_api/file="))

    def test_remote_authentication_still_runs_before_the_guard(self):
        app = self.build_app()
        install_remote_auth_middleware(app, _remote_api_options())
        external = "/aikimi/gradio_api/file=https://redirect.invalid/path"
        local = "/aikimi/gradio_api/file=" + self.asset.as_posix()

        with TestClient(app) as client:
            anonymous = client.get(external, follow_redirects=False)
            self.assertEqual(anonymous.status_code, 401)
            self.assertEqual(anonymous.headers.get("www-authenticate"), "Basic")

            authenticated_external = client.get(
                external,
                headers={"Authorization": _basic_auth()},
                follow_redirects=False,
            )
            self.assertEqual(authenticated_external.status_code, 403)
            self.assertNotIn("location", authenticated_external.headers)

            authenticated_local = client.get(
                local,
                headers={"Authorization": _basic_auth()},
            )
            self.assertEqual(authenticated_local.status_code, 200)

    def test_gradio_login_dependency_remains_the_unauthenticated_boundary(self):
        from gradio.routes import App

        credentials = ("web-user", "web-pass")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ResourceWarning)
            with gr.Blocks() as blocks:
                gr.Markdown("authenticated file guard")
        blocks.auth = [credentials]
        blocks.auth_message = None
        blocks.allowed_paths = [str(self.asset)]
        app = App.create_app(blocks)
        install_gradio_file_url_guard(app)
        external = "/gradio_api/file=https://redirect.invalid/path"

        with TestClient(app) as client:
            anonymous = client.get(external, follow_redirects=False)
            self.assertEqual(anonymous.status_code, 401)
            self.assertNotIn("location", anonymous.headers)

            login = client.post(
                "/login",
                data=dict(zip(("username", "password"), credentials, strict=True)),
            )
            self.assertEqual(login.status_code, 200)
            self.assertTrue(login.json()["success"])

            authenticated = client.get(external, follow_redirects=False)
            self.assertEqual(authenticated.status_code, 403)
            self.assertNotIn("location", authenticated.headers)

    def test_installation_is_idempotent_and_setup_middleware_integrates_guard(self):
        app = _app_with_middleware()
        self.assertTrue(any(item.cls is GradioExternalFileURLGuardMiddleware for item in app.user_middleware))
        self.assertFalse(install_gradio_file_url_guard(app))
        self.assertEqual(
            sum(item.cls is GradioExternalFileURLGuardMiddleware for item in app.user_middleware),
            1,
        )

    def test_setup_middleware_uses_faster_gzip_only_for_local_webui(self):
        for options, level in (
            ({}, 6),
            ({"server_name": "127.0.0.1", "api": True}, 6),
            ({"nowebui": True}, 9),
            ({"listen": True, "nowebui": True}, 9),
            ({"listen": True, "api": True}, 9),
            ({"server_name": "webui.example"}, 9),
            ({"share": True}, 9),
            ({"ngrok": "test"}, 9),
        ):
            with self.subTest(options=options):
                middleware = _app_with_middleware(**options).middleware_stack
                while not isinstance(middleware, GZipMiddleware):
                    middleware = middleware.app
                self.assertEqual(middleware.minimum_size, 1000)
                self.assertEqual(middleware.compresslevel, level)


if __name__ == "__main__":
    unittest.main()
