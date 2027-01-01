import ast
import importlib
import importlib.util
import json
import os
import sqlite3
import stat
import sys
import tempfile
import unittest
from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path
from threading import Lock
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security.http import HTTPBase

import modules
import modules_forge
from modules.aikimi_security.api_policy import (
    PUBLIC_CMD_FLAG_ALLOWLIST,
    public_cmd_flags,
    public_options,
)
from modules.aikimi_security.auth import (
    AuthenticationConfigError,
    validate_auth_configuration,
)
from modules.aikimi_security.remote_access import (
    RemoteAccessError,
    exposure_reasons,
    server_bind_name,
    validate_remote_access,
)
from modules.metadata_cache import MetadataCache
from tools.tests.test_runtime_efficiency import load_definitions

ROOT = Path(__file__).resolve().parents[2]
SENTINEL = "unit-test-sensitive-value-7fb4"
PRIVATE_WINDOWS_PATH = "Q:/private/models/secret-model.safetensors"


def fake_module(name: str, **attributes) -> ModuleType:
    module = ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


def load_isolated_options_module():
    """Load the production Options classes without importing GPU/UI modules."""

    module_name = "aikimi_test_options_module"
    spec = importlib.util.spec_from_file_location(module_name, ROOT / "modules" / "options.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load modules/options.py")
    module = importlib.util.module_from_spec(spec)
    command_options = SimpleNamespace(
        freeze_settings=False,
        freeze_settings_in_sections=None,
        freeze_specific_settings=None,
        hide_ui_dir_config=False,
    )
    replacements = {
        module_name: module,
        "gradio": fake_module("gradio", HTML=lambda **_kwargs: None),
        "modules.errors": fake_module("modules.errors", display=lambda *_args, **_kwargs: None),
        "modules.paths_internal": fake_module("modules.paths_internal", script_path=str(ROOT)),
        "modules.shared_cmd_options": fake_module("modules.shared_cmd_options", cmd_opts=command_options),
        "modules.ui_components": fake_module("modules.ui_components", FormRow=object),
    }
    with patch.dict(sys.modules, replacements):
        spec.loader.exec_module(module)
    return module


def load_sysinfo_module():
    previous = os.environ.get("IGNORE_CMD_ARGS_ERRORS")
    os.environ["IGNORE_CMD_ARGS_ERRORS"] = "1"
    try:
        return importlib.import_module("modules.sysinfo")
    finally:
        if previous is None:
            os.environ.pop("IGNORE_CMD_ARGS_ERRORS", None)
        else:
            os.environ["IGNORE_CMD_ARGS_ERRORS"] = previous


def launch_options(**overrides) -> SimpleNamespace:
    values = {
        "aikimi_remote": False,
        "api": False,
        "api_auth": None,
        "api_auth_path": None,
        "gradio_auth": None,
        "gradio_auth_path": None,
        "listen": False,
        "ngrok": None,
        "nowebui": False,
        "server_name": None,
        "share": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def load_public_api_model_surface(shared_value, sd_models_value):
    """Load only the public model helpers/routes without importing the full UI."""

    source_path = ROOT / "modules" / "api" / "api.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    helper_names = {
        "_portable_path_name",
        "_public_module_reference",
        "_public_forge_model_status",
    }
    helpers = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in helper_names]
    api_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Api")
    method_names = {
        "get_upscalers",
        "get_sd_models",
        "get_sd_vaes_and_text_encoders",
        "get_face_restorers",
        "get_forge_model_status",
        "ensure_forge_model_status",
    }
    public_api_class = ast.ClassDef(
        name="PublicApiModelSurface",
        bases=[],
        keywords=[],
        body=[node for node in api_class.body if isinstance(node, ast.FunctionDef) and node.name in method_names],
        decorator_list=[],
    )
    isolated = ast.fix_missing_locations(ast.Module(body=[*helpers, public_api_class], type_ignores=[]))
    namespace = {"os": os, "shared": shared_value, "sd_models": sd_models_value}
    exec(  # noqa: S102 - execute only the extracted local API surface
        compile(isolated, str(source_path), "exec"), namespace
    )
    return namespace


def load_api_processing_helper():
    source_path = ROOT / "modules" / "api" / "api.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    helper = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_run_api_processing"
    )
    namespace = {
        "HTTPException": HTTPException,
        "process_images": MagicMock(),
        "safe_error_message": str,
    }
    exec(  # noqa: S102 - execute only the extracted local helper
        compile(
            ast.fix_missing_locations(ast.Module(body=[helper], type_ignores=[])),
            str(source_path),
            "exec",
        ),
        namespace,
    )
    return namespace


class PublicCommandFlagTests(unittest.TestCase):
    def test_cmd_flags_are_allowlisted_and_future_secrets_and_paths_are_absent(self):
        options = Namespace(
            aikimi_remote=False,
            api=True,
            api_auth=SENTINEL,
            api_auth_path=PRIVATE_WINDOWS_PATH,
            disable_all_extensions=False,
            disable_extra_extensions=False,
            freeze_settings=False,
            gradio_auth=SENTINEL,
            gradio_auth_path=PRIVATE_WINDOWS_PATH,
            gradio_debug=False,
            hide_ui_dir_config=False,
            listen=False,
            lowvram=False,
            medvram=False,
            ngrok=SENTINEL,
            ngrok_options={"basic_auth": SENTINEL},
            no_gradio_queue=False,
            nowebui=False,
            port=7861,
            share=False,
            theme="dark",
            tls_keyfile=PRIVATE_WINDOWS_PATH,
            ui_debug_mode=False,
            ui_settings_file=PRIVATE_WINDOWS_PATH,
            future_secret_token=SENTINEL,
        )

        result = public_cmd_flags(options)
        serialized = json.dumps(result, sort_keys=True)
        computed = {
            "api_auth_enabled",
            "bind_scope",
            "gradio_auth_enabled",
        }

        self.assertLessEqual(set(result), PUBLIC_CMD_FLAG_ALLOWLIST | computed)
        self.assertEqual(result["port"], 7861)
        self.assertEqual(result["bind_scope"], "remote")
        self.assertTrue(result["api_auth_enabled"])
        self.assertTrue(result["gradio_auth_enabled"])
        self.assertNotIn("future_secret_token", result)
        self.assertNotIn(SENTINEL, serialized)
        self.assertNotIn(PRIVATE_WINDOWS_PATH, serialized)


class PublicOptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.options_module = load_isolated_options_module()

    def build_options(self):
        OptionInfo = self.options_module.OptionInfo
        Options = self.options_module.Options
        options = Options(
            {
                "samples_format": OptionInfo("png"),
                "public_count": OptionInfo(1),
                "api_enable_requests": OptionInfo(True, restrict_api=True),
                "outdir_samples": OptionInfo(PRIVATE_WINDOWS_PATH),
                "forge_additional_modules": OptionInfo([PRIVATE_WINDOWS_PATH]),
            },
            restricted_opts={"outdir_samples"},
        )
        options.add_option("future_extension_default", OptionInfo("hidden-by-default"))
        options.add_option("future_api_token", OptionInfo(SENTINEL, api_access="read-write"))
        options.add_option("future_extension_path", OptionInfo(PRIVATE_WINDOWS_PATH, api_access="read-write"))
        options.add_option("reviewed_extension_option", OptionInfo("visible", api_access="read"))
        return options

    def test_options_get_hides_restricted_paths_and_unreviewed_extensions(self):
        options = self.build_options()

        result = public_options(options)
        serialized = json.dumps(result, sort_keys=True)

        self.assertEqual(result["samples_format"], "png")
        self.assertEqual(result["reviewed_extension_option"], "visible")
        self.assertNotIn("api_enable_requests", result)
        self.assertNotIn("outdir_samples", result)
        self.assertNotIn("forge_additional_modules", result)
        self.assertNotIn("future_extension_default", result)
        self.assertNotIn("future_api_token", result)
        self.assertNotIn("future_extension_path", result)
        self.assertNotIn(SENTINEL, serialized)
        self.assertNotIn(PRIVATE_WINDOWS_PATH, serialized)
        self.assertTrue(options.api_accessible("reviewed_extension_option", write=False))
        self.assertFalse(options.api_accessible("reviewed_extension_option", write=True))

    def test_legacy_local_request_toggle_is_forced_safe_during_initialization(self):
        source = (ROOT / "modules" / "shared_init.py").read_text(encoding="utf-8")
        self.assertIn('shared.opts.data["api_forbid_local_requests"] = True', source)


class PublicModelRouteTests(unittest.TestCase):
    def build_surface(self):
        checkpoint = SimpleNamespace(
            title="nested/model.safetensors [0123456789]",
            model_name="nested_model",
            shorthash="0123456789",
            sha256="0" * 64,
            filename=r"C:\Users\private-user\models\model.safetensors",
            config=r"C:\Users\private-user\configs\model.yaml",
        )
        shared_value = SimpleNamespace(
            sd_upscalers=[
                SimpleNamespace(
                    name="Private upscaler",
                    scaler=SimpleNamespace(model_name="upscaler-model"),
                    data_path="/home/private-user/models/upscaler.pth",
                    scale=4,
                )
            ],
            face_restorers=[
                SimpleNamespace(
                    name=lambda: "Private restorer",
                    cmd_dir=r"C:\Users\private-user\extensions\face-restorer",
                )
            ],
        )
        sd_models_value = fake_module(
            "modules.sd_models",
            checkpoints_list={checkpoint.title: checkpoint},
            model_data=SimpleNamespace(
                sd_model=object(),
                forge_loading_parameters={"additional_modules": []},
            ),
            forge_model_reload=MagicMock(return_value=(object(), False)),
        )
        namespace = load_public_api_model_surface(shared_value, sd_models_value)
        return namespace, sd_models_value

    def test_path_helpers_return_selector_or_portable_basename(self):
        namespace, _sd_models = self.build_surface()
        module_path = r"C:\Users\private-user\models\text_encoder\encoder.safetensors"
        selector = "encoder [text_encoder:01234567].safetensors"
        module_list = {selector: module_path}

        self.assertEqual(
            namespace["_portable_path_name"]("/home/private-user/models/checkpoint.safetensors"),
            "checkpoint.safetensors",
        )
        self.assertEqual(
            namespace["_portable_path_name"](r"C:\Users\private-user\models\checkpoint.safetensors"),
            "checkpoint.safetensors",
        )
        self.assertEqual(
            namespace["_public_module_reference"](module_path, module_list),
            selector,
        )
        self.assertEqual(
            namespace["_public_module_reference"](
                "/home/private-user/models/missing-encoder.safetensors",
                module_list,
            ),
            "missing-encoder.safetensors",
        )

        status = namespace["_public_forge_model_status"](
            {
                "loaded": True,
                "checkpoint": r"C:\Users\private-user\models\model.safetensors",
                "additional_modules": [
                    module_path,
                    "/home/private-user/models/missing-encoder.safetensors",
                ],
            },
            module_list,
        )
        self.assertEqual(status["checkpoint"], "model.safetensors")
        self.assertEqual(
            status["additional_modules"],
            [selector, "missing-encoder.safetensors"],
        )
        serialized = json.dumps(status)
        self.assertNotIn("private-user", serialized)
        self.assertNotIn("C:\\\\Users", serialized)
        self.assertNotIn("/home/", serialized)

    def test_forge_model_status_routes_sanitize_runtime_paths(self):
        namespace, sd_models_value = self.build_surface()
        module_path = r"C:\Users\private-user\models\text_encoder\encoder.safetensors"
        module_selector = "encoder [text_encoder:01234567].safetensors"
        main_entry = fake_module(
            "modules_forge.main_entry",
            module_list={module_selector: module_path},
            ensure_module_registry=MagicMock(),
        )
        describe_loaded_model = MagicMock(
            return_value={
                "loaded": True,
                "checkpoint": r"C:\Users\private-user\models\model.safetensors",
                "additional_modules": [module_path],
                "quantization": {},
                "inspection_errors": [],
            }
        )
        status_module = fake_module(
            "modules_forge.model_runtime_status",
            describe_loaded_model=describe_loaded_model,
        )
        api = namespace["PublicApiModelSurface"]()
        api.queue_lock = MagicMock()

        with (
            patch.dict(
                sys.modules,
                {
                    "modules.sd_models": sd_models_value,
                    "modules_forge.main_entry": main_entry,
                    "modules_forge.model_runtime_status": status_module,
                },
            ),
            patch.object(modules, "sd_models", sd_models_value, create=True),
            patch.object(modules_forge, "main_entry", main_entry, create=True),
        ):
            current = api.get_forge_model_status()
            ensured = api.ensure_forge_model_status()

        for response in (current, ensured):
            self.assertEqual(response["checkpoint"], "model.safetensors")
            self.assertEqual(response["additional_modules"], [module_selector])
            serialized = json.dumps(response)
            self.assertNotIn("private-user", serialized)
            self.assertNotIn("C:\\\\Users", serialized)
        self.assertEqual(main_entry.ensure_module_registry.call_count, 2)
        sd_models_value.forge_model_reload.assert_called_once_with()

    def test_model_routes_preserve_public_identity_without_local_paths(self):
        namespace, sd_models_value = self.build_surface()
        module_selector = "encoder [text_encoder:01234567].safetensors"
        module_list = {module_selector: r"C:\Users\private-user\models\text_encoder\encoder.safetensors"}
        main_entry = fake_module(
            "modules_forge.main_entry",
            module_list=module_list,
            ensure_module_registry=MagicMock(),
        )
        api = namespace["PublicApiModelSurface"]()

        with (
            patch.dict(
                sys.modules,
                {
                    "modules.sd_models": sd_models_value,
                    "modules_forge.main_entry": main_entry,
                },
            ),
            patch.object(modules, "sd_models", sd_models_value, create=True),
            patch.object(modules_forge, "main_entry", main_entry, create=True),
        ):
            response = {
                "upscalers": api.get_upscalers(),
                "models": api.get_sd_models(),
                "modules": api.get_sd_vaes_and_text_encoders(),
                "restorers": api.get_face_restorers(),
            }

        model = response["models"][0]
        self.assertEqual(model["title"], "nested/model.safetensors [0123456789]")
        self.assertEqual(model["model_name"], "nested_model")
        self.assertEqual(model["hash"], "0123456789")
        self.assertEqual(model["filename"], "model.safetensors")
        self.assertEqual(model["config"], "model.yaml")
        self.assertEqual(response["modules"], [{"model_name": module_selector, "filename": module_selector}])
        main_entry.ensure_module_registry.assert_called_once_with()
        self.assertEqual(response["upscalers"][0]["model_path"], "upscaler.pth")
        self.assertEqual(response["restorers"][0]["cmd_dir"], "face-restorer")

        serialized = json.dumps(response)
        self.assertNotIn("private-user", serialized)
        self.assertNotIn("C:\\\\Users", serialized)
        self.assertNotIn("/home/", serialized)


class ApiEmbeddingTests(unittest.TestCase):
    ui_module = "modules.ui_extra_networks_textual_inversion"

    def setUp(self):
        import safetensors.torch
        import torch

        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.directory = root / "embeddings"
        self.directory.mkdir()
        safetensors.torch.save_file({"weight": torch.ones(1, 8)}, str(self.directory / "first.safetensors"))
        cache = MetadataCache(root / "hashes")
        reader = load_definitions(
            "backend/utils.py", {"load_torch_file"}, {"torch": torch, "safetensors": safetensors, "DISABLE_MMAP": True}
        )
        self.read_tensor = MagicMock(wraps=reader["load_torch_file"])
        self.sha256 = MagicMock(return_value=None)
        ti = load_definitions(
            "modules/textual_inversion/textual_inversion.py",
            {"Embedding", "EmbeddingDatabase", "DirWithTextualInversionEmbeddings", "create_embedding_from_data"},
            {
                "os": os,
                "stat": stat,
                "nullcontext": nullcontext,
                "torch": torch,
                "devices": SimpleNamespace(device="cpu"),
                "load_torch_file": self.read_tensor,
                "hashes": SimpleNamespace(cache=lambda _: cache, sha256=self.sha256),
                "errors": MagicMock(),
            },
        )
        ti_package = SimpleNamespace(textual_inversion=SimpleNamespace(**ti))
        database = ti["EmbeddingDatabase"]
        self.source = database()
        self.source.add_embedding_dir(self.directory)
        self.source.load_textual_inversion_embeddings(force_reload=True, sync_with_sd_model=False)
        self.source.skipped_embeddings["other"] = ti["Embedding"](None, "other", step=7)
        self.source_dir = self.source.embedding_dirs[self.directory]
        self.read_tensor.reset_mock()
        self.sha256.reset_mock()

        # Exercise the actual constructor with routes and script setup isolated from the UI.
        self.options = SimpleNamespace(embeddings_dir=os.path.join(str(root), ".", "embeddings"), api_server_stop=False)
        replacements = {
            self.ui_module: fake_module(self.ui_module, embedding_db=self.source),
            "modules.aikimi_workspace_api": MagicMock(),
        }
        self.enterContext(patch.dict(sys.modules, replacements))
        self.api_class = load_definitions(
            "modules/api/api.py",
            {"Api", "_init_embedding_db"},
            {
                "os": os,
                "sys": sys,
                "modules": SimpleNamespace(textual_inversion=ti_package),
                "cmd_opts": self.options,
                "shared": SimpleNamespace(cmd_opts=self.options),
                "APIRouter": APIRouter,
                "Depends": Depends,
                "HTTPBase": HTTPBase,
                "Lock": Lock,
                "credentials_from_options": MagicMock(return_value={}),
                "models": MagicMock(),
                "scripts": MagicMock(),
                "gr": MagicMock(),
            },
        )["Api"]
        self.load = self.enterContext(
            patch.object(
                database,
                "load_textual_inversion_embeddings",
                autospec=True,
                side_effect=database.load_textual_inversion_embeddings,
            )
        )
        self.connect = self.enterContext(patch.object(sqlite3, "connect", wraps=sqlite3.connect))

    def test_unchanged_ui_embeddings_skip_all_loading_and_preserve_public_results(self):
        expected = self.api_class.get_embeddings(SimpleNamespace(embedding_db=self.source))
        with patch.object(os, "walk", wraps=os.walk) as walk:
            api = self.api_class(MagicMock(), Lock())
        walk.assert_called_once()
        self.load.assert_not_called()
        self.read_tensor.assert_not_called()
        self.connect.assert_not_called()
        self.assertEqual(api.get_embeddings(), expected)
        self.assertEqual(list(expected["loaded"]), ["first"])
        self.assertEqual(list(expected["skipped"]), ["other"])
        db = api.embedding_db
        self.assertIsNot(db, self.source)
        self.assertIs(db.word_embeddings["first"], self.source.word_embeddings["first"])
        self.assertEqual(db.ids_lookup, self.source.ids_lookup)
        self.assertIsNot(db.ids_lookup[0], self.source.ids_lookup[0])
        self.assertIsNot(db.embedding_dirs[self.options.embeddings_dir], self.source_dir)
        self.assertEqual(db.embedding_dirs[self.options.embeddings_dir].mtime, self.source_dir.mtime)

    def test_api_edits_and_refresh_leave_ui_unchanged(self):
        api = self.api_class(MagicMock(), Lock())
        api.embedding_db.word_embeddings.clear()
        api.embedding_db.skipped_embeddings.clear()
        api.embedding_db.ids_lookup[0].clear()
        (self.directory / "second.safetensors").write_bytes((self.directory / "first.safetensors").read_bytes())
        with patch.object(os, "walk", wraps=os.walk) as walk:
            api.refresh_embeddings()
        walk.assert_called_once()
        self.assertIsNone(api.embedding_db.loaded_snapshot)
        self.assertIsNotNone(self.source.loaded_snapshot)
        self.load.assert_called_once_with(api.embedding_db, force_reload=True, sync_with_sd_model=False)
        self.assertEqual(list(api.get_embeddings()["loaded"]), ["first", "second"])
        self.assertEqual(list(self.source.word_embeddings), ["first"])
        self.assertEqual(list(self.source.skipped_embeddings), ["other"])
        self.assertEqual(len(self.source.ids_lookup[0]), 1)

    def assert_reloaded(self):
        api = self.api_class(MagicMock(), Lock())
        self.load.assert_called_once_with(api.embedding_db, force_reload=True, sync_with_sd_model=False)
        self.read_tensor.assert_called_once()
        self.connect.assert_called_once()
        self.assertEqual(list(api.get_embeddings()["loaded"]), ["first"])
        self.assertEqual(api.get_embeddings()["skipped"], {})

    def test_ui_not_imported(self):
        del sys.modules[self.ui_module]
        with patch.object(os, "walk", wraps=os.walk) as walk:
            self.assert_reloaded()
        walk.assert_called_once()
        self.assertNotIn(self.ui_module, sys.modules)

    def test_refresh_recovers_from_transient_root_and_walk_failures(self):
        api = self.api_class(MagicMock(), Lock())
        original_walk = os.walk

        def flaky_walk(top, **kwargs):
            if walk.call_count == 1:
                kwargs["onerror"](PermissionError("busy"))
                return iter(())
            return original_walk(top, **kwargs)

        with patch.object(os.path, "isdir") as isdir:
            isdir.side_effect = lambda _path: isdir.call_count > 1
            api.refresh_embeddings()
        self.assertEqual(list(api.get_embeddings()["loaded"]), ["first"])
        with patch.object(os, "walk", side_effect=flaky_walk) as walk:
            api.refresh_embeddings()
        self.assertEqual(walk.call_count, 2)
        self.assertEqual(list(api.get_embeddings()["loaded"]), ["first"])
        self.assertEqual(self.read_tensor.call_count, 2)

    def test_api_retries_when_walk_mistakes_a_directory_for_a_file(self):
        self._reload_source_with_nested("second.safetensors")
        del sys.modules[self.ui_module].embedding_db
        original_walk = os.walk

        def flaky_walk(top, **kwargs):
            # A transient DirEntry.is_dir() error can put a directory in filenames without calling onerror.
            if walk.call_count == 1:
                return iter([(top, [], ["first.safetensors", "nested"])])
            return original_walk(top, **kwargs)

        for operation in ("init", "refresh"):
            self.read_tensor.reset_mock()
            with self.subTest(operation=operation), patch.object(os, "walk", side_effect=flaky_walk) as walk:
                if operation == "init":
                    api = self.api_class(MagicMock(), Lock())
                else:
                    api.refresh_embeddings()
                self.assertEqual(list(api.get_embeddings()["loaded"]), ["first", "second"])
                self.assertEqual(walk.call_count, 2)
                self.assertEqual(self.read_tensor.call_count, 2)

    def test_refresh_retries_partial_scan_once_before_loading_any_files(self):
        self._reload_source_with_nested("second.safetensors")
        api = self.api_class(MagicMock(), Lock())
        original_stat = os.stat

        def flaky_stat(path, *args, **kwargs):
            if os.path.basename(path) == "second.safetensors" and (persistent or walk.call_count == 1):
                raise PermissionError("busy")
            return original_stat(path, *args, **kwargs)

        for persistent, expected in [(False, ["first", "second"]), (True, ["first"])]:
            self.read_tensor.reset_mock()
            self.connect.reset_mock()
            with self.subTest(persistent=persistent), patch.object(os, "walk", wraps=os.walk) as walk:
                with patch.object(os, "stat", side_effect=flaky_stat):
                    api.refresh_embeddings()
                self.assertEqual(walk.call_count, 2)
                self.assertEqual(list(api.get_embeddings()["loaded"]), expected)
                self.assertEqual(self.read_tensor.call_count, len(expected))
                self.connect.assert_called_once()

    def test_refresh_does_not_retry_tensor_or_hash_failures(self):
        api = self.api_class(MagicMock(), Lock())
        for operation in (self.read_tensor, self.sha256):
            with self.subTest(operation=operation), patch.object(os, "walk", wraps=os.walk) as walk:
                operation.side_effect = PermissionError("busy")
                api.refresh_embeddings()
                operation.side_effect = None
                operation.assert_called_once()
                walk.assert_called_once()
                self.assertEqual(api.get_embeddings()["loaded"], {})

    def test_ui_database_not_created_yet(self):
        del sys.modules[self.ui_module].embedding_db
        self.assert_reloaded()

    def test_different_directory(self):
        self.source.clear_embedding_dirs()
        self.source.add_embedding_dir(self.directory.parent)
        self.source.embedding_dirs[self.directory.parent].update()
        self.assert_reloaded()

    def test_multiple_directories(self):
        self.source.add_embedding_dir(self.directory.parent)
        self.assert_reloaded()

    def test_changed_directory(self):
        updated = self.source_dir.mtime + 10
        os.utime(self.directory, (updated, updated))
        self.assertTrue(self.source_dir.has_changed())
        self.assert_reloaded()

    def test_unloaded_directory(self):
        self.source_dir.mtime = None
        self.assert_reloaded()

    def test_different_expected_shape(self):
        self.source.expected_shape = 768
        self.assert_reloaded()

    def _reload_source_with_nested(self, *filenames):
        import safetensors.torch
        import torch

        nested = self.directory / "nested"
        nested.mkdir(exist_ok=True)
        for name in filenames:
            safetensors.torch.save_file({"weight": torch.ones(1, 8)}, str(nested / name))
        self.source.load_textual_inversion_embeddings(force_reload=True, sync_with_sd_model=False)
        self.source.skipped_embeddings["other"] = self.source.skipped_embeddings.get("other") or SimpleNamespace(
            name="other", step=7, sd_checkpoint=None, sd_checkpoint_name=None, shape=None, vectors=0
        )
        self.read_tensor.reset_mock()
        self.load.reset_mock()
        self.connect.reset_mock()
        return nested

    def test_nested_file_added_forces_reload(self):
        import safetensors.torch
        import torch

        nested = self._reload_source_with_nested()
        safetensors.torch.save_file({"weight": torch.ones(1, 8)}, str(nested / "added.safetensors"))
        self.assertFalse(self.source_dir.has_changed())
        api = self.api_class(MagicMock(), Lock())
        self.load.assert_called_once_with(api.embedding_db, force_reload=True, sync_with_sd_model=False)
        self.assertEqual(sorted(api.get_embeddings()["loaded"]), ["added", "first"])

    def test_nested_file_removed_forces_reload(self):
        nested = self._reload_source_with_nested("removed.safetensors")
        (nested / "removed.safetensors").unlink()
        self.assertFalse(self.source_dir.has_changed())
        api = self.api_class(MagicMock(), Lock())
        self.load.assert_called_once_with(api.embedding_db, force_reload=True, sync_with_sd_model=False)
        self.assertEqual(list(api.get_embeddings()["loaded"]), ["first"])

    def test_inplace_overwrite_with_restored_mtime_forces_reload(self):
        import safetensors.torch
        import torch

        target = self.directory / "first.safetensors"
        original_stat = target.stat()
        replacement = self.directory.parent / "replacement.safetensors"
        safetensors.torch.save_file({"weight": torch.full((1, 8), 2.0)}, str(replacement))
        payload = replacement.read_bytes()
        self.assertEqual(len(payload), original_stat.st_size)
        with target.open("r+b") as handle:
            handle.write(payload)
            handle.truncate(len(payload))
        os.utime(target, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
        self.assertFalse(self.source_dir.has_changed())
        api = self.api_class(MagicMock(), Lock())
        self.load.assert_called_once_with(api.embedding_db, force_reload=True, sync_with_sd_model=False)
        self.assertTrue(torch.equal(api.embedding_db.word_embeddings["first"].vec, torch.full((1, 8), 2.0)))

    def test_unreliable_change_time_or_missing_snapshot_forces_reload(self):
        from modules import file_identity

        self.source.loaded_snapshot = None
        self.assert_reloaded()
        self.load.reset_mock()
        self.read_tensor.reset_mock()
        self.connect.reset_mock()
        self.source.load_textual_inversion_embeddings(force_reload=True, sync_with_sd_model=False)
        self.load.reset_mock()
        self.read_tensor.reset_mock()
        self.connect.reset_mock()
        original = file_identity.cache_file_identity

        def drop_change_time(filename):
            return (*original(filename)[:6], None)

        with patch.object(file_identity, "cache_file_identity", side_effect=drop_change_time):
            self.assert_reloaded()

    def test_non_embedding_nested_file_keeps_reuse(self):
        nested = self._reload_source_with_nested()
        (nested / "preview.png").write_bytes(b"png-bytes")
        self.assertFalse(self.source_dir.has_changed())
        api = self.api_class(MagicMock(), Lock())
        self.load.assert_not_called()
        self.read_tensor.assert_not_called()
        self.connect.assert_not_called()
        self.assertEqual(list(api.get_embeddings()["loaded"]), ["first"])

    def test_file_changed_during_ui_load_leaves_snapshot_unset(self):
        import safetensors.torch
        import torch

        target = self.directory / "first.safetensors"
        original_read = self.read_tensor._mock_wraps
        changed = False

        def read_then_mutate(path):
            nonlocal changed
            data = original_read(path)
            if not changed:
                changed = True
                replacement = self.directory.parent / "mutated.safetensors"
                safetensors.torch.save_file({"weight": torch.full((1, 8), 3.0)}, str(replacement))
                target.write_bytes(replacement.read_bytes())
            return data

        self.read_tensor.side_effect = read_then_mutate
        self.source.load_textual_inversion_embeddings(force_reload=True, sync_with_sd_model=False)
        self.assertIsNone(self.source.loaded_snapshot)
        self.read_tensor.side_effect = None
        self.read_tensor.reset_mock()
        self.load.reset_mock()
        self.connect.reset_mock()
        api = self.api_class(MagicMock(), Lock())
        self.load.assert_called_once_with(api.embedding_db, force_reload=True, sync_with_sd_model=False)
        self.assertTrue(torch.equal(api.embedding_db.word_embeddings["first"].vec, torch.full((1, 8), 3.0)))

    def test_transient_read_failure_leaves_snapshot_unset(self):
        self.read_tensor.side_effect = PermissionError("locked")
        self.source.load_textual_inversion_embeddings(force_reload=True, sync_with_sd_model=False)
        self.assertEqual(self.source.word_embeddings, {})
        self.assertIsNone(self.source.loaded_snapshot)
        self.read_tensor.side_effect = None
        self.read_tensor.reset_mock()
        self.load.reset_mock()
        self.connect.reset_mock()
        api = self.api_class(MagicMock(), Lock())
        self.load.assert_called_once_with(api.embedding_db, force_reload=True, sync_with_sd_model=False)
        self.assertEqual(list(api.get_embeddings()["loaded"]), ["first"])

    def test_transient_stat_failure_during_enumeration_leaves_snapshot_unset(self):
        target = self.directory / "first.safetensors"
        original_stat = os.stat
        stat_calls = 0

        def flaky_stat(path, *args, **kwargs):
            nonlocal stat_calls
            if os.path.normcase(os.path.abspath(str(path))) == os.path.normcase(os.path.abspath(str(target))):
                stat_calls += 1
                if stat_calls == 2:
                    raise OSError("busy")
            return original_stat(path, *args, **kwargs)

        with patch.object(os, "stat", side_effect=flaky_stat):
            self.source.load_textual_inversion_embeddings(force_reload=True, sync_with_sd_model=False)
        self.assertEqual(self.source.word_embeddings, {})
        self.assertIsNone(self.source.loaded_snapshot)
        self.read_tensor.reset_mock()
        self.load.reset_mock()
        self.connect.reset_mock()
        api = self.api_class(MagicMock(), Lock())
        self.load.assert_called_once_with(api.embedding_db, force_reload=True, sync_with_sd_model=False)
        self.assertEqual(list(api.get_embeddings()["loaded"]), ["first"])

    def test_transient_walk_error_during_enumeration_leaves_snapshot_unset(self):
        original_walk = os.walk
        walk_calls = 0

        def flaky_walk(top, *args, **kwargs):
            nonlocal walk_calls
            walk_calls += 1
            if walk_calls == 2:
                onerror = kwargs.get("onerror")
                if onerror is not None:
                    onerror(PermissionError("denied"))
                return iter(())
            return original_walk(top, *args, **kwargs)

        with patch.object(os, "walk", side_effect=flaky_walk):
            self.source.load_textual_inversion_embeddings(force_reload=True, sync_with_sd_model=False)
        self.assertEqual(self.source.word_embeddings, {})
        self.assertIsNone(self.source.loaded_snapshot)
        self.read_tensor.reset_mock()
        self.load.reset_mock()
        self.connect.reset_mock()
        api = self.api_class(MagicMock(), Lock())
        self.load.assert_called_once_with(api.embedding_db, force_reload=True, sync_with_sd_model=False)
        self.assertEqual(list(api.get_embeddings()["loaded"]), ["first"])

    def test_none_tensor_load_leaves_snapshot_unset(self):
        import io
        from contextlib import redirect_stdout

        self.read_tensor.side_effect = lambda _path: None
        with redirect_stdout(io.StringIO()):
            self.source.load_textual_inversion_embeddings(force_reload=True, sync_with_sd_model=False)
        self.assertEqual(self.source.word_embeddings, {})
        self.assertIsNone(self.source.loaded_snapshot)
        self.read_tensor.side_effect = None
        self.read_tensor.reset_mock()
        self.load.reset_mock()
        self.connect.reset_mock()
        api = self.api_class(MagicMock(), Lock())
        self.load.assert_called_once_with(api.embedding_db, force_reload=True, sync_with_sd_model=False)
        self.assertEqual(list(api.get_embeddings()["loaded"]), ["first"])


class OptionUpdateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.options_module = load_isolated_options_module()
        cls.sysinfo = load_sysinfo_module()

    def setUp(self):
        OptionInfo = self.options_module.OptionInfo
        Options = self.options_module.Options
        self.options = Options(
            {
                "public_count": OptionInfo(1),
                "public_toggle": OptionInfo(False),
                "api_enable_requests": OptionInfo(True, restrict_api=True),
                "outdir_samples": OptionInfo(PRIVATE_WINDOWS_PATH),
                "forge_additional_modules": OptionInfo([]),
                "forge_additional_modules_krea": OptionInfo([]),
            },
            restricted_opts={"outdir_samples"},
        )
        self.options.save = MagicMock()
        self.fake_shared = fake_module(
            "modules.shared",
            opts=self.options,
            config_filename="config.json",
        )
        self.fake_sd_models = fake_module(
            "modules.sd_models",
            checkpoint_aliases={},
        )
        self.fake_main_entry = fake_module(
            "modules_forge.main_entry",
            ModuleResolutionError=ValueError,
            checkpoint_change=MagicMock(return_value=False),
            modules_change=MagicMock(return_value=False),
            refresh_model_loading_parameters=MagicMock(),
            resolve_generation_module_values=MagicMock(return_value=[PRIVATE_WINDOWS_PATH]),
        )

    def runtime_patches(self):
        return (
            patch.dict(
                sys.modules,
                {
                    "modules.shared": self.fake_shared,
                    "modules.sd_models": self.fake_sd_models,
                    "modules_forge.main_entry": self.fake_main_entry,
                },
            ),
            patch.object(modules, "shared", self.fake_shared, create=True),
            patch.object(modules, "sd_models", self.fake_sd_models, create=True),
            patch.object(modules_forge, "main_entry", self.fake_main_entry, create=True),
        )

    def call_set_config(self, request, **kwargs):
        patches = self.runtime_patches()
        with patches[0], patches[1], patches[2], patches[3]:
            return self.sysinfo.set_config(request, is_api=True, **kwargs)

    def test_valid_api_update_changes_and_saves_reviewed_option(self):
        changed = self.call_set_config({"public_count": 2})

        self.assertEqual(changed, ["public_count"])
        self.assertEqual(self.options.data["public_count"], 2)
        self.options.save.assert_called_once_with("config.json")

    def test_restricted_option_is_rejected_without_change_or_save(self):
        with self.assertRaises(self.sysinfo.RestrictedOptionError):
            self.call_set_config({"api_enable_requests": False})

        self.assertTrue(self.options.data["api_enable_requests"])
        self.options.save.assert_not_called()

    def test_direct_settings_api_cannot_write_additional_modules(self):
        request = {"forge_additional_modules": ["safe-selector.safetensors"]}

        with self.assertRaises(self.sysinfo.RestrictedOptionError):
            self.call_set_config(request)

        self.assertEqual(request, {"forge_additional_modules": ["safe-selector.safetensors"]})
        self.fake_main_entry.resolve_generation_module_values.assert_not_called()
        self.fake_main_entry.modules_change.assert_not_called()
        self.options.save.assert_not_called()

    def test_generation_boundary_resolves_module_selectors_without_mutating_request(self):
        request = {"forge_additional_modules": ["safe-selector.safetensors"]}
        self.fake_main_entry.modules_change.return_value = True

        changed = self.call_set_config(
            request,
            allow_generation_module_override=True,
            save_config=False,
        )

        self.assertEqual(changed, ["forge_additional_modules"])
        self.assertEqual(request, {"forge_additional_modules": ["safe-selector.safetensors"]})
        self.fake_main_entry.resolve_generation_module_values.assert_called_once_with(["safe-selector.safetensors"])
        self.fake_main_entry.modules_change.assert_called_once_with(
            [PRIVATE_WINDOWS_PATH],
            preset=None,
            save=False,
            refresh=False,
        )
        self.fake_main_entry.refresh_model_loading_parameters.assert_called_once_with()
        self.options.save.assert_not_called()

    def test_generation_restores_captured_module_paths_without_importing_them_again(self):
        request = {"forge_additional_modules": [PRIVATE_WINDOWS_PATH]}
        self.options.data["forge_additional_modules"] = ["one-shot.safetensors"]
        patches = self.runtime_patches()
        with patches[0], patches[1], patches[2], patches[3]:
            changed = self.sysinfo.set_config(request, save_config=False)
        self.assertEqual(changed, ["forge_additional_modules"])
        self.assertEqual(self.options.data["forge_additional_modules"], [PRIVATE_WINDOWS_PATH])
        self.fake_main_entry.modules_change.assert_not_called()
        self.fake_main_entry.refresh_model_loading_parameters.assert_called_once_with()
        self.options.save.assert_not_called()

    def test_generation_boundary_validates_later_keys_before_module_change(self):
        request = {
            "forge_additional_modules": ["safe-selector.safetensors"],
            "public_count": "invalid",
        }

        with self.assertRaises(self.sysinfo.InvalidOptionTypeError):
            self.call_set_config(
                request,
                allow_generation_module_override=True,
                save_config=False,
            )

        self.assertEqual(
            request,
            {
                "forge_additional_modules": ["safe-selector.safetensors"],
                "public_count": "invalid",
            },
        )
        self.fake_main_entry.resolve_generation_module_values.assert_called_once()
        self.fake_main_entry.modules_change.assert_not_called()
        self.fake_main_entry.refresh_model_loading_parameters.assert_not_called()
        self.options.save.assert_not_called()

    def test_generation_boundary_does_not_open_preset_module_settings(self):
        with self.assertRaises(self.sysinfo.RestrictedOptionError):
            self.call_set_config(
                {"forge_additional_modules_krea": ["safe-selector.safetensors"]},
                allow_generation_module_override=True,
                save_config=False,
            )

        self.fake_main_entry.resolve_generation_module_values.assert_not_called()
        self.fake_main_entry.modules_change.assert_not_called()

    def test_unknown_option_is_422_class_for_null_and_non_null_values(self):
        for value in (None, "unknown"):
            with self.subTest(value=value):
                with self.assertRaises(self.sysinfo.UnknownOptionError):
                    self.call_set_config({"future_unknown": value})
        self.options.save.assert_not_called()

    def test_wrong_type_is_rejected_without_change(self):
        for value in ("two", None):
            with self.subTest(value=value):
                with self.assertRaises(self.sysinfo.InvalidOptionTypeError):
                    self.call_set_config({"public_count": value})

        self.assertEqual(self.options.data["public_count"], 1)
        self.options.save.assert_not_called()

    def test_invalid_later_key_does_not_partially_apply_valid_earlier_key(self):
        with self.assertRaises(self.sysinfo.RestrictedOptionError):
            self.call_set_config(
                {
                    "public_count": 2,
                    "api_enable_requests": False,
                }
            )

        self.assertEqual(self.options.data["public_count"], 1)
        self.assertTrue(self.options.data["api_enable_requests"])
        self.options.save.assert_not_called()

    def test_api_handler_maps_restricted_to_403_and_validation_to_422(self):
        tree = ast.parse((ROOT / "modules" / "api" / "api.py").read_text(encoding="utf-8"))
        api_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Api")
        handler = next(
            node for node in api_class.body if isinstance(node, ast.FunctionDef) and node.name == "set_config"
        )
        status_codes = {
            keyword.value.value
            for node in ast.walk(handler)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "HTTPException"
            for keyword in node.keywords
            if keyword.arg == "status_code" and isinstance(keyword.value, ast.Constant)
        }
        api_calls = [
            node
            for node in ast.walk(handler)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "set_config"
        ]

        self.assertEqual(status_codes, {403, 422})
        self.assertTrue(
            any(
                keyword.arg == "is_api" and isinstance(keyword.value, ast.Constant) and keyword.value.value is True
                for call in api_calls
                for keyword in call.keywords
            )
        )

    def test_generation_handlers_map_invalid_overrides_to_client_errors(self):
        namespace = load_api_processing_helper()
        helper = namespace["_run_api_processing"]

        namespace["process_images"].side_effect = self.sysinfo.InvalidOptionTypeError("invalid module selector")
        with self.assertRaises(HTTPException) as invalid:
            helper(SimpleNamespace(), MagicMock(), None, [])
        self.assertEqual(invalid.exception.status_code, 422)

        runner = MagicMock()
        runner.run.side_effect = self.sysinfo.RestrictedOptionError("restricted generation option")
        with self.assertRaises(HTTPException) as restricted:
            helper(SimpleNamespace(), runner, object(), [])
        self.assertEqual(restricted.exception.status_code, 403)


class LaunchPolicyTests(unittest.TestCase):
    def test_default_and_explicit_loopback_bind_are_local(self):
        defaults = launch_options()
        loopback = launch_options(server_name="127.0.0.1")

        self.assertEqual(server_bind_name(defaults), "127.0.0.1")
        self.assertEqual(exposure_reasons(defaults), ())
        self.assertEqual(exposure_reasons(loopback), ())
        self.assertEqual(validate_remote_access(defaults), ())

    def test_each_remote_surface_requires_explicit_opt_in(self):
        cases = (
            launch_options(listen=True),
            launch_options(server_name="0.0.0.0"),  # noqa: S104 - rejection case
            launch_options(share=True),
            launch_options(ngrok="from-environment"),
        )

        for options in cases:
            with self.subTest(options=options):
                with self.assertRaises(RemoteAccessError):
                    validate_remote_access(options)

    def test_remote_webui_and_api_require_both_auth_sources(self):
        base = {
            "aikimi_remote": True,
            "api": True,
            "listen": True,
        }

        with self.assertRaisesRegex(RemoteAccessError, "Remote WebUI requires"):
            validate_remote_access(launch_options(**base, api_auth="api-user:api-pass"))
        with self.assertRaisesRegex(RemoteAccessError, "Remote API requires"):
            validate_remote_access(launch_options(**base, gradio_auth="web-user:web-pass"))

        valid = launch_options(
            **base,
            api_auth="api-user:api-pass",
            gradio_auth="web-user:web-pass",
        )
        self.assertEqual(validate_remote_access(valid), ("--listen",))
        validate_auth_configuration(valid)
        self.assertEqual(server_bind_name(valid), "0.0.0.0")  # noqa: S104 - explicit remote mode

    def test_remote_api_only_accepts_valid_auth_path_and_rejects_missing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            auth_file = Path(directory) / "api-auth.txt"
            auth_file.write_text("api-user:api-pass\n", encoding="utf-8")
            valid = launch_options(
                aikimi_remote=True,
                api=True,
                api_auth_path=str(auth_file),
                listen=True,
                nowebui=True,
            )

            self.assertEqual(validate_remote_access(valid), ("--listen",))
            validate_auth_configuration(valid)

            missing = launch_options(
                aikimi_remote=True,
                api=True,
                api_auth_path=str(Path(directory) / "missing.txt"),
                listen=True,
                nowebui=True,
            )
            with self.assertRaises(AuthenticationConfigError):
                validate_auth_configuration(missing)


if __name__ == "__main__":
    unittest.main()
