"""API progress uses live task IDs and stable CPU state counters."""

import base64
import datetime
import io
import threading
import unittest
import weakref
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType, SimpleNamespace
from typing import Any, Optional
from unittest.mock import Mock, patch

import piexif.helper
import torch
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.security.http import HTTPBase
from PIL import Image, PngImagePlugin
from pydantic import BaseModel, Field

from tools.tests.test_api_extras_boundaries import load_classes
from tools.tests.test_gpu_ownership import load_function


class ChangingCounters:
    """Advance selected counters between reads without scheduling a thread."""

    def __init__(self, **sequences):
        self.values = {
            "job_count": 1,
            "job_no": 0,
            "sampling_steps": 4,
            "sampling_step": 2,
            "time_start": 100.0,
            "current_image": None,
            "textinfo": "Sampling",
        }
        self.sequences = sequences
        self.reads = Counter()
        self.set_current_image = Mock()

    def __getattr__(self, name):
        if name not in self.values:
            raise AttributeError(name)
        index = self.reads[name]
        self.reads[name] += 1
        sequence = self.sequences.get(name, [self.values[name]])
        return sequence[min(index, len(sequence) - 1)]

    def dict(self):
        return self.values.copy()


class ApiProgressTests(unittest.TestCase):
    def setUp(self):
        self.models = load_classes(
            "modules/api/models.py", {"ProgressRequest", "ProgressResponse"}, {"BaseModel": BaseModel, "Field": Field}
        )
        self.opts = SimpleNamespace(live_previews_enable=False, samples_format="png", jpeg_quality=85, webp_lossless=False)
        self.shared = SimpleNamespace(opts=self.opts, cmd_opts=SimpleNamespace())
        state_models = load_classes(
            "modules/shared_state.py",
            {"State"},
            {
                "datetime": datetime,
                "threading": threading,
                "time": SimpleNamespace(time=lambda: 100.0),
                "Optional": Optional,
                "torch": torch,
                "Image": Image,
                "stream": SimpleNamespace(should_use_stream=lambda: False),
                "devices": Mock(),
                "log": Mock(),
                "shared": self.shared,
            },
        )
        self.state = state_models.State()
        self.state.begin("CPU fixture")
        self.state.job_count = 2
        self.state.job_no = 1
        self.state.sampling_steps = 4
        self.state.sampling_step = 2
        self.state.textinfo = "Sampling"
        self.shared.state = self.state

        # Execute the production task lifecycle with isolated globals.
        self.progress = ModuleType("_api_progress_fixture")
        self.progress.current_task = None
        self.progress.pending_tasks = OrderedDict()
        self.progress.finished_tasks = []
        for name in ("start_task", "finish_task"):
            load_function("modules/progress.py", name, vars(self.progress))

        self.namespace = {
            "models": Mock(**vars(self.models)),
            "Any": Any,
            "APIRouter": APIRouter,
            "Depends": Depends,
            "FastAPI": FastAPI,
            "HTTPBase": HTTPBase,
            "HTTPException": HTTPException,
            "Lock": threading.Lock,
            "Request": Request,
            "credentials_from_options": Mock(return_value={}),
            "base64": base64,
            "io": io,
            "piexif": piexif,
            "PngImagePlugin": PngImagePlugin,
            "opts": self.opts,
            "shared": self.shared,
            "time": SimpleNamespace(time=lambda: 120.0),
            "progress_module": self.progress,
            # Match the old import-time value so this fixture catches rebinding.
            "current_task": self.progress.current_task,
        }
        self.encode = load_function("modules/api/api.py", "encode_pil_to_base64", self.namespace)
        api = load_classes("modules/api/api.py", {"Api"}, self.namespace).Api
        with patch.dict("sys.modules", {"modules.aikimi_workspace_api": Mock()}):
            self.api = api(None, None, workspace_only=True)

    def request(self, *, skip=True):
        return self.api.progressapi(self.models.ProgressRequest(skip_current_image=skip))

    def test_skip_does_not_prepare_or_encode_a_preview(self):
        image = self.state.current_image = Image.new("RGB", (16, 16))
        with patch.object(self.state, "set_current_image") as prepare, patch.object(image, "save") as save:
            for _ in range(10):
                self.assertIsNone(self.request().current_image)
            prepare.assert_not_called()
            save.assert_not_called()

    def test_skip_can_poll_while_another_client_prepares_a_preview(self):
        started, release = threading.Event(), threading.Event()

        def prepare():
            started.set()
            release.wait(timeout=5)

        with patch.object(self.state, "set_current_image", side_effect=prepare), ThreadPoolExecutor(max_workers=2) as pool:
            full = pool.submit(self.request, skip=False)
            try:
                self.assertTrue(started.wait(timeout=2))
                self.assertIsNone(pool.submit(self.request).result(timeout=2).current_image)
            finally:
                release.set()
            full.result(timeout=2)

    def test_task_switch_during_preparation_does_not_mix_task_and_image(self):
        self.progress.start_task("task(old)")

        def switch():
            self.progress.start_task("task(new)")
            self.state.current_image = Image.new("RGB", (16, 16), "red")

        with patch.object(self.state, "set_current_image", side_effect=switch):
            response = self.request(skip=False)
        self.assertEqual(response.current_task, "task(old)")
        self.assertIsNone(response.current_image)
        self.assertEqual(self.request(skip=False).current_image, self.encode(self.state.current_image).decode("ascii"))

    def test_ten_polls_share_one_encoding_and_keep_polling_for_new_images(self):
        image = self.state.current_image = Image.new("RGB", (32, 32), "navy")
        image.info["parameters"] = "青い空\nSteps: 20"
        expected = self.encode(image).decode("ascii")
        with (
            patch.object(self.state, "set_current_image") as prepare,
            patch.object(image, "save", wraps=image.save) as save,
        ):
            for _ in range(10):
                self.assertEqual(self.request(skip=False).current_image, expected)
            self.assertEqual(prepare.call_count, 10)
            save.assert_called_once()

    def test_concurrent_clients_share_one_encoding(self):
        image = self.state.current_image = Image.new("RGB", (32, 32))
        expected = self.encode(image).decode("ascii")
        with patch.object(image, "save", wraps=image.save) as save, ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: self.request(skip=False).current_image, range(4)))
            self.assertEqual(results, [expected] * 4)
            save.assert_called_once()

    def test_preview_tracks_image_revision_task_metadata_and_encoder_options(self):
        self.state.current_image = Image.linear_gradient("L").resize((32, 32)).convert("RGB")
        self.state.current_image.info["parameters"] = "first"
        encode = Mock(wraps=self.encode)

        def check_preview():
            expected = self.encode(self.state.current_image).decode("ascii")
            encode.reset_mock()
            for _ in range(2):
                self.assertEqual(self.request(skip=False).current_image, expected)
            encode.assert_called_once()

        with patch.dict(self.namespace, encode_pil_to_base64=encode):
            check_preview()
            self.state.current_image = self.state.current_image.copy()
            check_preview()
            self.state.id_live_preview += 1
            check_preview()
            self.progress.start_task("task(new)")
            check_preview()
            self.state.current_image.info["parameters"] = "更新後"
            check_preview()
            self.state.current_image.info["title"] = PngImagePlugin.iTXt("空", lang="ja")
            check_preview()
            self.state.current_image.info["title"].tkey = "題名"
            check_preview()
            self.state.current_image.info["dpi"] = (96.0, 96.0)
            check_preview()
            self.opts.samples_format = "jpeg"
            check_preview()
            self.opts.jpeg_quality = 35
            check_preview()
            self.opts.samples_format = "webp"
            check_preview()
            self.opts.webp_lossless = True
            check_preview()

    def test_idle_or_task_switch_releases_image_even_when_skipping(self):
        for boundary in ("idle", "switch"):
            with self.subTest(boundary=boundary):
                self.state.job_count = 1
                self.progress.start_task("task(old)")
                self.state.current_image = Image.new("RGB", (32, 32))
                previous = weakref.ref(self.state.current_image)
                self.request(skip=False)
                self.state.current_image = None
                self.assertIsNotNone(previous())
                if boundary == "idle":
                    self.state.end()
                else:
                    self.progress.start_task("task(new)")
                self.assertIsNone(self.request().current_image)
                self.assertIsNone(previous())

    def test_real_task_start_and_switch_are_visible_in_response_model(self):
        for task in ("task(first)", "task(second)"):
            self.progress.start_task(task)
            response = self.request()
            self.assertEqual(response.model_dump().get("current_task"), task)
            self.assertIsInstance(response, self.models.ProgressResponse)

    def test_finished_idle_task_is_explicitly_none(self):
        self.progress.start_task("task(finished)")
        self.progress.finish_task("task(finished)")
        self.state.end()
        response = self.request()
        self.assertIn("current_task", response.model_dump())
        self.assertIsNone(response.current_task)
        self.assertEqual(response.progress, 0)
        self.assertEqual(response.eta_relative, 0)

    def test_job_finishing_between_counter_reads_does_not_divide_by_zero(self):
        self.shared.state = ChangingCounters(job_count=[1, 0])
        response = self.request()
        self.assertAlmostEqual(response.progress, 0.51)
        self.assertGreaterEqual(response.eta_relative, 0)
        self.assertEqual(self.shared.state.reads["job_count"], 1)

    def test_sampling_restart_between_counter_reads_does_not_divide_by_zero(self):
        self.shared.state = ChangingCounters(sampling_steps=[4, 0])
        response = self.request()
        self.assertAlmostEqual(response.progress, 0.51)
        for field in ("job_count", "job_no", "sampling_steps", "sampling_step", "time_start"):
            self.assertEqual(self.shared.state.reads[field], 1, field)

    def test_unknown_job_count_does_not_subtract_sampling_progress(self):
        # begin() leaves the count unknown; a later sampling step can be read
        # during the same polling request after the next job starts.
        self.state.begin("Preparing")
        self.assertEqual(self.state.job_count, -1)
        self.shared.state = ChangingCounters(job_count=[self.state.job_count], sampling_step=[2])
        response = self.request()
        self.assertEqual(response.progress, 0.01)
        self.assertGreaterEqual(response.eta_relative, 0)

    def test_complete_progress_has_zero_eta(self):
        self.state.job_no = self.state.job_count
        self.state.sampling_step = 0
        response = self.request()
        self.assertEqual(response.progress, 1)
        self.assertEqual(response.eta_relative, 0)

    def test_stable_running_state_keeps_existing_progress_and_eta(self):
        response = self.request()
        self.assertAlmostEqual(response.progress, 0.76)
        self.assertAlmostEqual(response.eta_relative, 20 / 0.76 - 20)
        self.assertEqual(response.textinfo, "Sampling")
        self.assertEqual(response.state["job_count"], 2)


if __name__ == "__main__":
    unittest.main()
