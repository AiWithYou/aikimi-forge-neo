"""GPU-free tests of the real worker boundary; no model downloads are allowed."""

import gc
import importlib.util
import inspect
import io
import json
import os
import struct
import sys
import tempfile
import types
import unittest
from collections import Counter
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("qwen_image21_worker", ROOT / "tools" / "qwen_image21_worker.py")
worker = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(worker)

OFFICIAL_ID = "Qwen/Qwen-Image-2.1-Turbo"
OFFICIAL_REVISION = "d65dbc9a7e8f6b5479e33dee6030eaab2a906509"
OFFICIAL_SIGMAS = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568]


@contextmanager
def patched_modules(values):
    """Restore only the mocked modules; NumPy C extensions cannot be reloaded."""
    missing = object()
    previous = {name: sys.modules.get(name, missing) for name in values}
    sys.modules.update(values)
    try:
        yield
    finally:
        for name, module in previous.items():
            if module is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


class FakeGenerator:
    def __init__(self, device):
        self.device = device
        self.seed = None

    def manual_seed(self, seed):
        self.seed = seed
        return self


def fake_torch():
    return types.SimpleNamespace(
        bfloat16="bfloat16",
        Generator=FakeGenerator,
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            is_bf16_supported=lambda: True,
            is_initialized=lambda: False,
            get_device_properties=lambda _: types.SimpleNamespace(total_memory=24 * 2**30),
            empty_cache=mock.Mock(),
        ),
    )


class FakePipe:
    def __init__(self):
        self.calls = []
        self.before_callback = None
        self.timesteps = None
        self.fail = False
        self.scheduler = types.SimpleNamespace(config={})
        self.vae = mock.Mock(use_tiling=False)
        self.vae.enable_tiling.side_effect = lambda **_: setattr(self.vae, "use_tiling", True)
        self.vae.disable_tiling.side_effect = lambda: setattr(self.vae, "use_tiling", False)

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail:
            raise RuntimeError("test inference failure")
        if self.before_callback:
            self.before_callback()
        callback_kwargs = {"sentinel": object()}
        timesteps = self.timesteps
        if timesteps is None:
            timesteps = [1000 * sigma for sigma in kwargs["sigmas"]] if "sigmas" in kwargs else [None]
        for step, timestep in enumerate(timesteps):
            returned = kwargs["callback_on_step_end"](self, step, timestep, callback_kwargs)
            if returned is not callback_kwargs:
                raise AssertionError("callback must preserve pipeline state")
        return types.SimpleNamespace(images=[Image.new("RGBA", (kwargs["width"], kwargs["height"]), (1, 2, 3, 47))])


class WorkerCacheKeyTests(unittest.TestCase):
    MANIFESTS = ("runtime.json", "model-files.json", "turbo-files.json", "regular-gguf-files.json")

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.model = self.root / "model"
        self.model.mkdir()

    def rglob_key(self, *, patch=None, adapter=None, outpaint=None):
        def entries(root, base):
            return tuple(
                (str(path.relative_to(base)), path.stat().st_size, path.stat().st_mtime_ns)
                for path in sorted(root.rglob("*"))
                if path.is_file() and ".cache" not in path.relative_to(base).parts
            )

        manifests = tuple(
            (name, path.stat().st_size, path.stat().st_mtime_ns)
            for name in self.MANIFESTS
            if (path := self.root / name).is_file()
        )
        return (
            str(self.model),
            "int8",
            "offload",
            entries(self.model, self.model),
            manifests,
            entries(self.root / "turbo", self.root),
            entries(self.root / "regular-gguf", self.root),
            patch,
            adapter,
            outpaint,
        )

    def test_cache_key_preserves_path_order_and_stats_each_asset_once(self):
        from modules_forge.qwen_image21 import fun_acc_lora, fun_controlnet, outpaint_lora

        patch = fun_controlnet.checkpoint_path(self.root)
        adapter = fun_acc_lora.weights_path(self.root)
        config = fun_acc_lora.adapter_dir(self.root) / fun_acc_lora.CONFIG
        outpaint = outpaint_lora.adapter_path(self.root, "v2")
        files = [patch, adapter, config, outpaint, *(self.root / name for name in self.MANIFESTS)]
        for tree in (self.model, self.root / "turbo", self.root / "regular-gguf"):
            files.extend(tree / name for name in ("a/b.json", "a-c/d.json", "Z.json", "beta/Mixed.JSON"))
        for index, path in enumerate(files, 1):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x" * index)

        def metadata(path):
            info = path.stat()
            return info.st_size, info.st_mtime_ns

        expected = self.rglob_key(
            patch=(str(patch), *metadata(patch)),
            adapter=(str(adapter), *metadata(adapter), *metadata(config)),
            outpaint=("v2", "digest", *metadata(outpaint)),
        )
        outpaint_info = {"version": "v2", "sha256": "digest", "path": str(outpaint)}
        with (
            mock.patch.object(fun_acc_lora, "installed", return_value={"path": str(adapter)}),
            mock.patch.object(outpaint_lora, "installed", return_value=outpaint_info),
            mock.patch.object(Path, "stat", autospec=True, side_effect=Path.stat) as stats,
        ):
            actual = worker._cache_key(self.model, "int8", "offload", control=True, fun_acc=True, outpaint_version="v2")
        self.assertEqual(actual, expected)
        calls = Counter(call.args[0] for call in stats.call_args_list)
        for path in files:
            self.assertEqual(calls[path], 1, path)

    def test_cache_key_skips_cache_files_without_scanning_cache_directories(self):
        for tree in (self.model, self.root / "turbo", self.root / "regular-gguf"):
            cache = tree / "nested/.cache/deep"
            cache.mkdir(parents=True)
            (cache / "ignored").touch()
            (tree / ".cache").touch()
            (tree / "nested/kept").touch()
        for index in range(100):
            (self.model / "nested/.cache" / str(index)).touch()
        expected = self.rglob_key()
        with (
            mock.patch.object(os, "scandir", wraps=os.scandir) as scans,
            mock.patch.object(Path, "stat", autospec=True, side_effect=Path.stat) as stats,
        ):
            self.assertEqual(worker._cache_key(self.model, "int8", "offload"), expected)
        for name, operation in (("scandir", scans), ("stat", stats)):
            with self.subTest(operation=name):
                self.assertTrue(operation.called)
                for call in operation.call_args_list:
                    self.assertNotIn(".cache", Path(call.args[0]).relative_to(self.root).parts)

    def test_cache_key_skips_missing_trees_and_non_file_manifests(self):
        (self.root / "runtime.json").mkdir()
        (self.model / "config.json").touch()
        self.assertEqual(worker._cache_key(self.model, "int8", "offload"), self.rglob_key())
        with self.assertRaises(FileNotFoundError):
            worker._cache_key(self.model, "int8", "offload", control=True)

    def test_cache_key_follows_only_links_to_regular_files(self):
        target = self.root / "external"
        target.mkdir()
        (target / "weights").write_bytes(b"weights")
        try:
            (self.model / "valid").symlink_to(target / "weights")
            (self.model / "broken").symlink_to(target / "missing")
            (self.model / "directory").symlink_to(target, target_is_directory=True)
        except OSError as exc:
            self.skipTest(f"Symbolic links unavailable: {exc}")
        self.assertEqual(worker._cache_key(self.model, "int8", "offload"), self.rglob_key())


class WorkerJobTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = self.root / "model"
        self.model.mkdir()
        (self.model / "model_index.json").write_text(
            json.dumps({"_class_name": "QwenImage21Pipeline"}), encoding="utf-8"
        )
        self.job = self.root / "job"
        self.job.mkdir()
        self.payload = {
            "model_path": str(self.model),
            "job_dir": str(self.job),
            "precision": "int8",
            "memory_mode": "offload",
        }
        self.request = {
            "prompt": "a glass bird",
            "width": 256,
            "height": 320,
            "steps": 40,
            "seed": 123,
            "transparent": True,
            "input_images": [],
        }
        self.write_request()
        self.pipe = FakePipe()
        self.runtime = {
            "pipe": self.pipe,
            "int8_layers": {"transformer": 224, "text_encoder": 140},
            "versions": {"diffusers": "0.39.0.dev0"},
            "load_seconds": 1.2,
        }
        self.fake_torch = fake_torch()
        self.torch_patch = patched_modules({"torch": self.fake_torch})
        self.torch_patch.__enter__()
        self.addCleanup(self.torch_patch.__exit__, None, None, None)
        self.output = redirect_stdout(io.StringIO())
        self.output.__enter__()
        self.addCleanup(self.output.__exit__, None, None, None)
        worker.clear_runtime()
        self.addCleanup(worker.clear_runtime)

    def write_request(self):
        (self.job / "request.json").write_text(json.dumps(self.request), encoding="utf-8")

    def write_weight_index(self, index, size):
        index.parent.mkdir(parents=True, exist_ok=True)
        shard = index.with_name(index.name.removesuffix(".index.json"))
        header = json.dumps({"weight": {"dtype": "BF16", "shape": [size // 2], "data_offsets": [0, size]}}).encode()
        shard.write_bytes(len(header).to_bytes(8, "little") + header)
        index.write_text(
            json.dumps({"metadata": {"total_size": size}, "weight_map": {"weight": shard.name}}), encoding="utf-8"
        )

    def run_job(self):
        with mock.patch.object(worker, "_load_runtime", return_value=self.runtime) as loader:
            result = worker.resident_run(self.payload)
        return result, loader

    def test_progress_only_fsyncs_on_completion(self):
        with mock.patch.object(os, "fsync") as fsync:
            worker._progress(self.job, "loading", "loading model", 0.05)
            worker._progress(self.job, "sampling", "sampling", 0.5)
            fsync.assert_not_called()
            worker._progress(self.job, "complete", "done", 1.0)
            fsync.assert_called_once()

    def test_resident_progress_is_file_only_unless_debug_and_cli_still_emits_events(self):
        self.request["steps"] = 50
        self.pipe.timesteps = list(range(50))
        self.write_request()
        payload = self.root / "payload.json"
        payload.write_text(json.dumps(self.payload), encoding="utf-8")
        for mode in ("debug", "resident", "cli"):
            worker.clear_runtime()
            with (
                self.subTest(mode=mode),
                mock.patch.object(worker, "_load_runtime", return_value=self.runtime),
                mock.patch.object(worker, "_atomic_json", wraps=worker._atomic_json) as write,
                mock.patch.object(os, "fsync", wraps=os.fsync) as fsync,
                redirect_stdout(io.StringIO()) as output,
                mock.patch.object(output, "flush", wraps=output.flush) as flush,
            ):
                if mode == "cli":
                    with mock.patch.object(sys, "argv", ["worker", "--request", str(payload)]):
                        self.assertEqual(worker.main(), 0)
                else:
                    worker.resident_run({**self.payload, "verbose_progress": mode == "debug"})
                self.assertEqual(fsync.call_count, 3)  # metadata.json, result.json and complete progress
                events = [event for (path, event), _ in write.call_args_list if path.name == "progress.json"]
                self.assertEqual(sum(e["stage"] == "sampling" for e in events), 50)
                self.assertEqual(events[-1]["stage"], "complete")
                self.assertEqual(json.loads((self.job / "progress.json").read_text(encoding="utf-8")), events[-1])
                expected = "".join("QWEN_IMAGE21_EVENT " + json.dumps(e, ensure_ascii=False) + "\n" for e in events)
                self.assertEqual(output.getvalue(), "" if mode == "resident" else expected)
                self.assertEqual(flush.call_count, 0 if mode == "resident" else len(events))

    def test_lora_snapshot_is_checked_after_load_inference_and_during_save(self):
        from modules_forge.local_assets import file_identity

        folder = self.root / "loras"
        folder.mkdir()
        path = folder / "style.safetensors"
        header = json.dumps(
            {
                "transformer_blocks.0.attn.to_q.lora_A.weight": {
                    "dtype": "F32",
                    "shape": [1, 3],
                    "data_offsets": [0, 12],
                },
                "transformer_blocks.0.attn.to_q.lora_B.weight": {
                    "dtype": "F32",
                    "shape": [4, 1],
                    "data_offsets": [12, 28],
                },
            }
        ).encode()
        original = len(header).to_bytes(8, "little") + header + bytes(28)
        self.request["style_loras"] = [{"name": path.name, "strength": 0.5}]
        original_save = Image.Image.save

        def mutate():
            path.write_bytes(original[:-1] + b"\x01")

        for stage in ("load", "inference", "save"):
            with self.subTest(stage=stage):
                worker.clear_runtime()
                path.write_bytes(original)
                identity = file_identity(path)
                self.request["lora_sources"] = [identity]
                self.write_request()
                self.runtime["style_loras"] = [{**identity, "name": path.name, "strength": 0.5}]
                self.pipe.before_callback = mutate if stage == "inference" else None

                def load(*args, stage=stage, **kwargs):
                    if stage == "load":
                        mutate()
                    return self.runtime

                def save(image, *args, stage=stage, **kwargs):
                    original_save(image, *args, **kwargs)
                    if stage == "save":
                        mutate()

                with (
                    mock.patch.object(worker, "_load_runtime", side_effect=load),
                    mock.patch("PIL.Image.Image.save", side_effect=save, autospec=True),
                ):
                    with self.assertRaisesRegex(ValueError, "LoRA.*changed"):
                        worker.resident_run(self.payload)
                self.assertFalse((self.job / "result.json").exists())
                self.assertFalse((self.job / "output.png").exists())

    def test_pipeline_arguments_and_saved_png_retain_native_alpha(self):
        reference1, reference2 = self.root / "one.png", self.root / "two.png"
        Image.new("RGBA", (20, 30), (10, 20, 30, 37)).save(reference1)
        Image.new("RGB", (40, 50), (40, 50, 60)).save(reference2)
        self.request["input_images"] = [str(reference1), str(reference2)]
        self.write_request()
        result, _ = self.run_job()
        actual = self.pipe.calls[0]
        self.assertEqual(actual["width"], 256)
        self.assertEqual(actual["height"], 320)
        self.assertEqual(actual["num_inference_steps"], 40)
        self.assertNotIn("sigmas", actual)
        self.assertEqual(actual["true_cfg_scale"], 1.0)
        self.assertIs(actual["use_kv_cache"], True)
        self.assertEqual(actual["output_resolution"], 1024)
        self.assertEqual(actual["generator"].seed, 123)
        self.assertEqual(actual["generator"].device, "cpu")
        self.assertEqual(actual["callback_on_step_end_tensor_inputs"], [])
        self.assertEqual([image.size for image in actual["image"]], [(20, 30), (40, 50)])
        self.assertEqual(actual["image"][0].getpixel((0, 0)), (10, 20, 30, 37))
        self.assertEqual(
            actual["prompt"],
            "This is an RGBA image with transparency. a glass bird. The image has alpha channel and the background is transparent.",
        )
        with Image.open(result["output_path"]) as output:
            self.assertEqual(output.mode, "RGBA")
            self.assertEqual(output.getpixel((0, 0)), (1, 2, 3, 47))
        self.assertEqual(json.loads((self.job / "result.json").read_text(encoding="utf-8")), result)
        self.assertEqual(result["metadata"]["int8_layers"], self.runtime["int8_layers"])
        self.assertEqual(result["metadata"]["versions"], self.runtime["versions"])
        self.assertNotIn("sampling_timesteps", result["metadata"])
        self.assertNotIn("actual_steps", result["metadata"])
        self.assertEqual(json.loads((self.job / "progress.json").read_text(encoding="utf-8"))["stage"], "complete")

    def test_opaque_request_keeps_original_prompt_and_t2i_uses_no_image(self):
        self.request["transparent"] = False
        self.write_request()
        result, _ = self.run_job()
        self.assertEqual(self.pipe.calls[0]["prompt"], "a glass bird")
        self.assertIsNone(self.pipe.calls[0]["image"])
        self.assertEqual(result["metadata"]["output_mode"], "RGBA")

    def test_consistency_single_reference_keeps_source_area_in_sampling_and_metadata(self):
        source = self.root / "native.png"
        Image.new("RGBA", (256, 320), (12, 37, 91, 255)).save(source)
        self.request["input_images"] = [str(source)]
        self.runtime["style_loras"] = [{"consistency_version": "1500", "strength": 1.0}]
        self.write_request()
        result, _ = self.run_job()
        self.assertAlmostEqual(self.pipe.calls[0]["output_resolution"] ** 2, 256 * 320)
        self.assertAlmostEqual(result["metadata"]["input_resolution"] ** 2, 256 * 320)

    def test_consistency_unselected_multiple_or_different_size_keep_existing_reference_recipe(self):
        source = self.root / "native.png"
        Image.new("RGBA", (256, 320), (12, 37, 91, 255)).save(source)
        for adapters, references, width in (
            ([], [str(source)], 256),
            ([{"consistency_version": "1500", "strength": 1.0}], [str(source), str(source)], 256),
            ([{"consistency_version": "1500", "strength": 1.0}], [str(source)], 320),
        ):
            with self.subTest(adapters=adapters, references=len(references), width=width):
                self.runtime["style_loras"] = adapters
                self.request.update(input_images=references, width=width)
                self.write_request()
                result, _ = self.run_job()
                self.assertEqual(self.pipe.calls[-1]["output_resolution"], 1024)
                self.assertEqual(result["metadata"]["input_resolution"], 1024)

    def test_outpaint_keeps_reference_geometry_and_saves_stitched_canonical_png(self):
        from modules_forge.qwen_image21.outpaint_native import snapshot

        source = self.job / "reference-01.png"
        Image.new("RGBA", (256, 256), (12, 37, 91, 17)).save(source)
        self.request.update(
            transparent=False,
            width=320,
            height=256,
            input_images=[str(source)],
            clean_input_images=[str(source)],
            outpaint_version="v2",
            outpaint_margins=[32, 0, 32, 0],
            outpaint_feather=0,
        )
        snapshot(self.request, self.job)
        self.write_request()
        fake_info = {"version": "v2", "sha256": "verified", "path": str(source)}
        with mock.patch("modules_forge.qwen_image21.outpaint_lora.installed", return_value=fake_info):
            result, _ = self.run_job()
        call = self.pipe.calls[0]
        self.assertAlmostEqual(call["output_resolution"] ** 2, 320 * 256)
        self.assertEqual(call["image"][0].size, (320, 256))
        with Image.open(result["output_path"]) as output:
            self.assertEqual(output.getpixel((32, 0)), (12, 37, 91, 17))
            self.assertEqual(output.getpixel((0, 0)), (1, 2, 3, 47))
        with Image.open(self.job / "output-generated.png") as raw:
            self.assertEqual(raw.getpixel((32, 0)), (1, 2, 3, 47))
        self.assertEqual(result["metadata"]["outpaint"]["feather"], 0)
        with mock.patch("modules_forge.qwen_image21.outpaint_lora.installed", return_value=fake_info):
            self.assertNotEqual(
                worker._cache_key(self.model, "int8", "offload"),
                worker._cache_key(self.model, "int8", "offload", outpaint_version="v2"),
            )

    def test_outpaint_mismatch_fails_before_model_load(self):
        self.request.update(transparent=False, outpaint_version="v2")
        self.write_request()
        with mock.patch.object(worker, "_load_runtime") as loader, self.assertRaises(ValueError):
            worker.resident_run(self.payload)
        loader.assert_not_called()

    def test_no_lora_outpaint_keeps_geometry_and_stitch_without_adapter(self):
        from modules_forge.qwen_image21.outpaint_native import snapshot

        source = self.job / "reference-01.png"
        Image.new("RGBA", (256, 256), (12, 37, 91, 17)).save(source)
        self.request.update(
            transparent=False,
            width=320,
            height=256,
            input_images=[str(source)],
            clean_input_images=[str(source)],
            outpaint_version="none",
            outpaint_margins=[32, 0, 32, 0],
            outpaint_feather=0,
        )
        snapshot(self.request, self.job)
        self.write_request()
        with mock.patch("modules_forge.qwen_image21.outpaint_lora.installed", side_effect=AssertionError("No adapter")):
            result, _ = self.run_job()
            self.assertEqual(
                worker._cache_key(self.model, "int8", "offload"),
                worker._cache_key(self.model, "int8", "offload", outpaint_version="none"),
            )
        self.assertAlmostEqual(self.pipe.calls[0]["output_resolution"] ** 2, 320 * 256)
        self.assertEqual(self.pipe.calls[0]["image"][0].size, (320, 256))
        self.assertIsNone(result["metadata"]["outpaint"]["adapter"])
        with Image.open(result["output_path"]) as image:
            self.assertEqual(image.getpixel((32, 0)), (12, 37, 91, 17))
        self.assertTrue((self.job / "output-generated.png").is_file())

    def test_large_output_tiles_vae_and_reuse_restores_small_output(self):
        self.request.update(width=2048, height=2048)
        self.write_request()
        large, _ = self.run_job()
        self.assertTrue(large["metadata"]["vae_tiling"])
        self.pipe.vae.enable_tiling.assert_called_once_with(
            tile_sample_min_height=512,
            tile_sample_min_width=512,
            tile_sample_stride_height=256,
            tile_sample_stride_width=256,
        )
        self.assertEqual(large["metadata"]["vae_tiling_config"], {"tile_size": 512, "stride": 256})
        self.assertTrue(self.pipe.vae.use_tiling)

        self.request.update(width=1024, height=1024)
        self.write_request()
        small, _ = self.run_job()
        self.assertFalse(small["metadata"]["vae_tiling"])
        self.assertIsNone(small["metadata"]["vae_tiling_config"])
        self.pipe.vae.disable_tiling.assert_called_once_with()
        self.assertFalse(self.pipe.vae.use_tiling)

    def test_bf16_residency_over_capacity_is_rejected_before_loading(self):
        for folder, name, size in (
            ("transformer", "diffusion_pytorch_model.safetensors.index.json", 14_230_249_472),
            ("text_encoder", "model.safetensors.index.json", 17_534_247_392),
        ):
            target = self.model / folder / name
            self.write_weight_index(target, size)
        self.fake_torch.cuda.get_device_properties = lambda _: types.SimpleNamespace(total_memory=24 * 2**30)
        self.payload.update(precision="bf16", memory_mode="gpu")
        with mock.patch.object(worker, "_load_runtime") as loader:
            with self.assertRaisesRegex(RuntimeError, "29.6 GiB"):
                worker.run_request(self.payload)
            loader.assert_not_called()
        # Model-level offload only needs one component resident at a time.
        self.payload["memory_mode"] = "offload"
        self.run_job()
        # A larger device must not be rejected by this weights-only check.
        self.fake_torch.cuda.get_device_properties = lambda _: types.SimpleNamespace(total_memory=48 * 2**30)
        self.payload["memory_mode"] = "gpu"
        self.run_job()

    def test_turbo_single_file_bf16_is_rejected_before_loading(self):
        encoder = self.model / "text_encoder" / "model.safetensors.index.json"
        self.write_weight_index(encoder, 17_534_247_392)
        transformer = self.model.parent / "turbo" / "bf16" / "transformer" / "diffusion_pytorch_model.safetensors"
        transformer.parent.mkdir(parents=True)
        # Header-only fixture: preflight must never read the multi-GB payload.
        header = json.dumps(
            {"weight": {"dtype": "BF16", "shape": [7_115_124_736], "data_offsets": [0, 14_230_249_472]}}
        ).encode()
        transformer.write_bytes(len(header).to_bytes(8, "little") + header)
        self.payload.update(precision="turbo_bf16", memory_mode="gpu")
        self.request["steps"] = 4
        self.write_request()
        with (
            mock.patch("modules_forge.qwen_image21.turbo.turbo_manifest"),
            mock.patch.object(worker, "_load_runtime") as loader,
        ):
            with self.assertRaisesRegex(RuntimeError, "29.6 GiB"):
                worker.run_request(self.payload)
            loader.assert_not_called()

    def test_official_turbo_generates_with_explicit_sigmas_and_records_the_source(self):
        official = self.model.parent / "turbo" / "official"
        official.mkdir(parents=True)
        (official / "model_index.json").write_text(json.dumps({"sample_sigmas": OFFICIAL_SIGMAS}), encoding="utf-8")
        self.request["steps"] = 8
        self.write_request()
        for precision in ("turbo_official_int8", "turbo_official_w4a8", "turbo_official_bf16"):
            with (
                self.subTest(precision=precision),
                mock.patch("modules_forge.qwen_image21.turbo.turbo_manifest"),
                mock.patch.object(worker, "sampling_sigmas", return_value=OFFICIAL_SIGMAS),
            ):
                self.payload["precision"] = precision
                result, _ = self.run_job()
                self.assertEqual(self.pipe.calls[-1]["sigmas"], OFFICIAL_SIGMAS)
                self.assertEqual(self.pipe.calls[-1]["num_inference_steps"], 8)
                self.assertEqual(self.pipe.calls[-1]["true_cfg_scale"], 1.0)
                self.assertEqual(result["metadata"]["sampling_sigmas"], OFFICIAL_SIGMAS)
                self.assertEqual(result["metadata"]["sampling_timesteps"], [1000 * sigma for sigma in OFFICIAL_SIGMAS])
                self.assertEqual(result["metadata"]["actual_steps"], 8)
                self.assertEqual(result["metadata"]["model"], OFFICIAL_ID)
                self.assertEqual(result["metadata"]["model_revision"], OFFICIAL_REVISION)

    def test_official_turbo_rejects_missing_extra_or_shifted_timesteps_before_saving_output(self):
        expected = [1000 * sigma for sigma in OFFICIAL_SIGMAS]
        self.payload["precision"] = "turbo_official_int8"
        self.request["steps"] = 8
        self.write_request()
        for trace in (
            expected[:4],
            expected + [0.0],
            [expected[0] - 1.0, *expected[1:]],
            list(reversed(expected)),
            [float("nan"), *expected[1:]],
        ):
            with (
                self.subTest(trace=trace),
                mock.patch("modules_forge.qwen_image21.turbo.turbo_manifest"),
                mock.patch.object(worker, "sampling_sigmas", return_value=OFFICIAL_SIGMAS),
                mock.patch.object(worker, "_load_runtime", return_value=self.runtime),
            ):
                self.pipe.timesteps = trace
                with self.assertRaisesRegex(RuntimeError, "Official Turbo.*(timestep|steps)"):
                    worker.run_request(self.payload)
                self.assertFalse((self.job / "output.png").exists())
                self.assertFalse((self.job / "output-generated.png").exists())
                self.assertFalse((self.job / "metadata.json").exists())
                self.assertFalse((self.job / "result.json").exists())

    def test_official_default_steps_are_eight_when_omitted(self):
        self.payload["precision"] = "turbo_official_int8"
        self.request.pop("steps")
        self.write_request()
        with (
            mock.patch("modules_forge.qwen_image21.turbo.turbo_manifest"),
            mock.patch.object(worker, "sampling_sigmas", return_value=OFFICIAL_SIGMAS),
        ):
            result, _ = self.run_job()
        self.assertEqual(self.pipe.calls[-1]["num_inference_steps"], 8)
        self.assertEqual(self.pipe.calls[-1]["sigmas"], OFFICIAL_SIGMAS)
        self.assertEqual(result["metadata"]["actual_steps"], 8)

    def test_official_custom_steps_use_native_euler_grid_and_requested_trace(self):
        self.payload["precision"] = "turbo_official_int8"
        for steps in (1, 3, 12, 101):
            with (
                self.subTest(steps=steps),
                mock.patch("modules_forge.qwen_image21.turbo.turbo_manifest"),
                mock.patch.object(worker, "sampling_sigmas", return_value=OFFICIAL_SIGMAS) as source,
            ):
                self.request["steps"] = steps
                self.write_request()
                result, _ = self.run_job()
                grid = self.pipe.calls[-1]["sigmas"]
                self.assertEqual(len(grid), steps)
                for actual, expected in zip(grid, (1 - index / steps for index in range(steps)), strict=True):
                    self.assertAlmostEqual(actual, expected)
                self.assertEqual(grid[-1], 1 / steps)
                self.assertEqual(result["metadata"]["sampling_sigmas"], grid)
                self.assertEqual(result["metadata"]["sampling_timesteps"], [1000 * sigma for sigma in grid])
                self.assertEqual(result["metadata"]["actual_steps"], steps)
                source.assert_called_once()

    def test_custom_official_trace_rejects_missing_extra_or_shifted_timesteps(self):
        self.payload["precision"] = "turbo_official_int8"
        self.request["steps"] = 3
        self.write_request()
        expected = [1000, 2000 / 3, 1000 / 3]
        for trace in (expected[:2], expected + [0.0], [999, *expected[1:]]):
            with (
                self.subTest(trace=trace),
                mock.patch("modules_forge.qwen_image21.turbo.turbo_manifest"),
                mock.patch.object(worker, "sampling_sigmas", return_value=OFFICIAL_SIGMAS),
                mock.patch.object(worker, "_load_runtime", return_value=self.runtime),
            ):
                self.pipe.timesteps = trace
                with self.assertRaisesRegex(RuntimeError, "Official Turbo.*(timestep|steps)"):
                    worker.run_request(self.payload)
                self.assertFalse((self.job / "output.png").exists())

    def test_official_fun_acc_uses_native_pdd_grid_and_preserves_callback(self):
        from modules_forge.qwen_image21.fun_acc_lora import CONFIG, adapter_dir

        self.payload["precision"] = "turbo_official_int8"
        self.request.update(steps=4, fun_acc=True)
        self.write_request()
        grid = [1.0, 0.75, 0.45, 0.15, 0.0]
        self.runtime["fun_acc_config"] = {"pdd_sigmas": grid, "pdd_block_size": 1}
        self.pipe.timesteps = [1000 * sigma for sigma in grid[:-1]]
        self.pipe.transformer = object()
        adapter = self.root / "fun-acc.safetensors"
        adapter.write_bytes(b"fixture")
        config_path = adapter_dir(self.root) / CONFIG
        config_path.parent.mkdir(parents=True)
        config_path.write_text(json.dumps(self.runtime["fun_acc_config"]), encoding="utf-8")
        callback = mock.Mock()
        self.fake_torch.float32 = "float32"
        self.fake_torch.tensor = lambda values, **_: values
        with (
            mock.patch("modules_forge.qwen_image21.turbo.turbo_manifest"),
            mock.patch("modules_forge.qwen_image21.fun_acc_lora.installed", return_value={"path": str(adapter)}),
            mock.patch.object(worker, "sampling_sigmas", return_value=OFFICIAL_SIGMAS),
            patched_modules(
                {
                    "modules_forge.qwen_image21.pdd_vendor.qwenimage21_pdd": types.SimpleNamespace(
                        pdd_step_callback=mock.Mock(return_value=callback)
                    )
                }
            ),
        ):
            result, _ = self.run_job()
        self.assertNotIn("sigmas", self.pipe.calls[-1])
        self.assertEqual(callback.call_count, 4)
        self.assertEqual(result["metadata"]["sampling_sigmas"], grid[:-1])
        self.assertEqual(result["metadata"]["sampling_timesteps"], self.pipe.timesteps)
        self.assertEqual(result["metadata"]["actual_steps"], 4)

    def test_positive_steps_above_100_and_unbounded_finite_strength_are_accepted(self):
        for steps, strength in ((40, -0.5), (40, 3.5), (101, 1.0), (1001, 1.0)):
            with self.subTest(steps=steps, strength=strength):
                self.request.update(steps=steps, control_strength=strength)
                self.write_request()
                _, _, request = worker._read_request(self.payload)
                self.assertEqual(request["steps"], steps)
                self.assertEqual(request["control_strength"], strength)

    def test_viggle_turbo_accepts_steps_beyond_its_recommendation(self):
        self.payload["precision"] = "turbo_bf16"
        self.request["steps"] = 7
        self.write_request()
        with mock.patch("modules_forge.qwen_image21.turbo.turbo_manifest"):
            result, _ = self.run_job()
        self.assertEqual(self.pipe.calls[-1]["num_inference_steps"], 7)
        self.assertNotIn("sigmas", self.pipe.calls[-1])
        self.assertEqual(result["metadata"]["steps"], 7)

    def test_custom_official_steps_still_require_valid_source_sigmas(self):
        self.payload["precision"] = "turbo_official_int8"
        self.request["steps"] = 3
        self.write_request()
        with (
            mock.patch("modules_forge.qwen_image21.turbo.turbo_manifest"),
            mock.patch.object(worker, "sampling_sigmas", return_value=None),
            self.assertRaisesRegex(ValueError, "sigmas"),
        ):
            self.run_job()

    def test_controlnet_and_sparse_can_share_reference_images(self):
        reference = self.root / "reference.png"
        Image.new("RGB", (256, 320)).save(reference)
        self.request.update(control_image=str(reference), input_images=[str(reference)])
        self.write_request()
        _, _, request = worker._read_request(self.payload)
        self.assertEqual(request["input_images"], [str(reference)])
        self.assertEqual(request["control_image"], str(reference))

    def test_sampling_rejects_real_invalid_steps_and_nonfinite_strength(self):
        for steps in (0, -1, True, 1.5, "8"):
            with self.subTest(steps=steps):
                self.request["steps"] = steps
                self.write_request()
                with self.assertRaisesRegex(ValueError, "steps"):
                    worker._read_request(self.payload)
        self.request["steps"] = 40
        for strength in (True, "1", float("inf"), float("nan"), 10**1000):
            with self.subTest(strength=strength):
                self.request["control_strength"] = strength
                self.write_request()
                with self.assertRaisesRegex(ValueError, "control_strength"):
                    worker._read_request(self.payload)

    def test_fun_acc_rejects_steps_that_its_native_scheduler_cannot_execute(self):
        self.request.update(fun_acc=True, steps=5)
        self.write_request()
        with self.assertRaisesRegex(ValueError, "4"):
            worker._read_request(self.payload)

    def test_official_turbo_accepts_fp32_timestep_roundoff_and_records_actual_values(self):
        self.payload["precision"] = "turbo_official_int8"
        self.request["steps"] = 8
        self.write_request()
        self.pipe.timesteps = [struct.unpack("f", struct.pack("f", 1000 * sigma))[0] for sigma in OFFICIAL_SIGMAS]
        with (
            mock.patch("modules_forge.qwen_image21.turbo.turbo_manifest"),
            mock.patch.object(worker, "sampling_sigmas", return_value=OFFICIAL_SIGMAS),
        ):
            result, _ = self.run_job()
        self.assertEqual(result["metadata"]["sampling_timesteps"], self.pipe.timesteps)
        self.assertEqual(result["metadata"]["actual_steps"], 8)

    def test_official_turbo_prepare_accepts_quantized_profiles_and_uses_the_same_precision(self):
        official = self.model.parent / "turbo" / "official"
        official.mkdir(parents=True)
        (official / "model_index.json").write_text(json.dumps({"sample_sigmas": OFFICIAL_SIGMAS}), encoding="utf-8")
        self.request.update(operation="prepare", steps=8)
        self.write_request()
        for precision in ("turbo_official_int8", "turbo_official_w4a8"):
            with (
                self.subTest(precision=precision),
                mock.patch("modules_forge.qwen_image21.turbo.turbo_manifest"),
                mock.patch.object(worker, "sampling_sigmas", return_value=OFFICIAL_SIGMAS),
                mock.patch("modules_forge.qwen_image21.quantized_cache.saved_components", return_value={}) as saved,
                mock.patch.object(worker, "_load_runtime") as loader,
            ):
                self.payload["precision"] = precision
                result = worker.run_request(self.payload)
                self.assertEqual(result["precision"], precision)
                self.assertEqual(saved.call_args.args, (self.model.resolve(), precision))
                loader.assert_not_called()

    def test_official_bf16_capacity_uses_official_shards_before_loading(self):
        for folder, name, size in (
            (
                self.model.parent / "turbo" / "official" / "transformer",
                "diffusion_pytorch_model.safetensors.index.json",
                14_230_249_472,
            ),
            (self.model / "text_encoder", "model.safetensors.index.json", 17_534_247_392),
        ):
            self.write_weight_index(folder / name, size)
        (self.model.parent / "turbo" / "official" / "model_index.json").write_text(
            json.dumps({"sample_sigmas": OFFICIAL_SIGMAS}), encoding="utf-8"
        )
        self.payload.update(precision="turbo_official_bf16", memory_mode="gpu")
        self.request["steps"] = 8
        self.write_request()
        with (
            mock.patch("modules_forge.qwen_image21.turbo.turbo_manifest"),
            mock.patch.object(worker, "sampling_sigmas", return_value=OFFICIAL_SIGMAS),
            mock.patch.object(worker, "_load_runtime") as loader,
            self.assertRaisesRegex(RuntimeError, "29.6 GiB"),
        ):
            worker.run_request(self.payload)
        loader.assert_not_called()

    def test_single_file_size_accounts_for_bf16_conversion(self):
        checkpoint = self.root / "weights.safetensors"
        header = json.dumps(
            {
                "__metadata__": {"format": "pt"},
                "weight": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]},
                "counter": {"dtype": "I64", "shape": [1], "data_offsets": [24, 32]},
            }
        ).encode()
        checkpoint.write_bytes(len(header).to_bytes(8, "little") + header + bytes(32))
        self.assertEqual(worker._bf16_safetensors_bytes(checkpoint), 20)
        checkpoint.write_bytes((2**40).to_bytes(8, "little"))
        with self.assertRaisesRegex(ValueError, "header size"):
            worker._bf16_safetensors_bytes(checkpoint)

    def test_sharded_fp32_capacity_reads_unique_headers_at_the_load_dtype(self):
        folder = self.root / "local-transformer"
        folder.mkdir()
        for name, dtype, shape, offsets in (
            ("one.safetensors", "F32", [6], [0, 24]),
            ("two.safetensors", "I64", [1], [0, 8]),
        ):
            header = json.dumps({"weight": {"dtype": dtype, "shape": shape, "data_offsets": offsets}}).encode()
            (folder / name).write_bytes(len(header).to_bytes(8, "little") + header + bytes(offsets[1]))
        (folder / "diffusion_pytorch_model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {"total_size": 10**12},
                    "weight_map": {"a": "one.safetensors", "b": "one.safetensors", "c": "two.safetensors"},
                }
            ),
            encoding="utf-8",
        )
        request = {"precision": "bf16", "memory_mode": "gpu", "local_source": {"transformer": str(folder)}}
        self.fake_torch.cuda.get_device_properties = lambda _: types.SimpleNamespace(total_memory=20)
        worker._check_bf16_gpu_capacity(self.model, request, self.fake_torch)
        self.fake_torch.cuda.get_device_properties = lambda _: types.SimpleNamespace(total_memory=19)
        with self.assertRaisesRegex(RuntimeError, "GPU容量"):
            worker._check_bf16_gpu_capacity(self.model, request, self.fake_torch)

    def test_style_strength_changes_zero_and_resume_reuse_pipeline_and_refresh_metadata(self):
        from modules_forge.qwen_image21.style_lora import cache_key

        folder = self.root / "loras"
        folder.mkdir()
        path = folder / "style.safetensors"
        header = json.dumps(
            {
                "transformer_blocks.0.attn.to_q.lora_A.weight": {
                    "dtype": "F32",
                    "shape": [1, 3],
                    "data_offsets": [0, 12],
                },
                "transformer_blocks.0.attn.to_q.lora_B.weight": {
                    "dtype": "F32",
                    "shape": [4, 1],
                    "data_offsets": [12, 28],
                },
            }
        ).encode()
        path.write_bytes(len(header).to_bytes(8, "little") + header + bytes(28))
        self.request["style_loras"] = [{"name": path.name, "strength": 1}]
        self.write_request()
        self.pipe.transformer = object()
        self.runtime["style_loras"] = [
            {"name": path.name, "path": str(path), "sha256": cache_key(self.root, self.request)[0][0][1], "strength": 1}
        ]
        loaded_metadata = self.runtime["style_loras"]

        def updated(_transformer, loaded, _root, request):
            self.assertIs(loaded, loaded_metadata)
            return [
                {**loaded[0], "strength": item["strength"]} for item in request["style_loras"] if item["strength"] != 0
            ]

        update = mock.Mock(side_effect=updated)
        with patched_modules(
            {"modules_forge.qwen_image21.style_lora_runtime": types.SimpleNamespace(update_strengths=update)}
        ):
            self.run_job()
            for strength in (-0.5, 0, 0.75):
                with self.subTest(strength=strength):
                    self.request["style_loras"][0]["strength"] = strength
                    self.write_request()
                    result, loader = self.run_job()
                    loader.assert_not_called()
                    self.assertTrue(result["metadata"]["reused_model"])
                    self.assertEqual(
                        [item["strength"] for item in result["metadata"]["style_loras"]],
                        [] if strength == 0 else [strength],
                    )
            path.write_bytes(path.read_bytes() + b"changed")
            _, loader = self.run_job()
            loader.assert_called_once()
        self.assertEqual(update.call_count, 3)

    def test_zero_control_skips_preprocessing_and_uses_kv_cache(self):
        control_image = self.root / "control.png"
        Image.new("RGB", (256, 320)).save(control_image)
        checkpoint = self.root / "control.safetensors"
        checkpoint.write_bytes(b"checkpoint")
        self.request.update(control_image=str(control_image), control_strength=0)
        self.write_request()
        controlnet = mock.Mock()
        self.runtime["controlnet"] = controlnet
        with (
            mock.patch("modules_forge.qwen_image21.fun_controlnet.checkpoint_path", return_value=checkpoint),
            mock.patch("modules_forge.qwen_image21.fun_controlnet.installed", return_value={"path": str(checkpoint)}),
            mock.patch("PIL.ImageOps.fit", side_effect=AssertionError("zero control must not preprocess")),
        ):
            result, _ = self.run_job()
        controlnet.set_control.assert_not_called()
        controlnet.clear_control.assert_called()
        self.assertTrue(self.pipe.calls[-1]["use_kv_cache"])
        self.assertTrue(result["metadata"]["use_kv_cache"])
        self.assertEqual(result["metadata"]["fun_controlnet"]["strength"], 0)
        self.assertFalse(result["metadata"]["fun_controlnet"]["applied"])
        self.assertFalse((self.job / "control.png").exists())
        self.runtime["fun_acc_config"] = {"pdd_sigmas": [1, 0], "pdd_block_size": 1}
        self.pipe.transformer = object()
        self.fake_torch.float32 = "float32"
        self.fake_torch.tensor = lambda values, **_: values
        callback = mock.Mock()
        with (
            mock.patch("modules_forge.qwen_image21.fun_controlnet.checkpoint_path", return_value=checkpoint),
            mock.patch("modules_forge.qwen_image21.fun_controlnet.installed", return_value={"path": str(checkpoint)}),
            patched_modules(
                {
                    "modules_forge.qwen_image21.pdd_vendor.qwenimage21_pdd": types.SimpleNamespace(
                        pdd_step_callback=lambda *_: callback
                    )
                }
            ),
        ):
            result, _ = self.run_job()
        self.assertFalse(self.pipe.calls[-1]["use_kv_cache"])
        self.assertFalse(result["metadata"]["use_kv_cache"])
        callback.assert_called()

    def test_initially_zero_style_requires_loading_before_its_first_nonzero_use(self):
        path = self.root / "loras" / "style.safetensors"
        path.parent.mkdir()
        header = json.dumps(
            {
                "transformer_blocks.0.attn.to_q.lora_A.weight": {
                    "dtype": "F32",
                    "shape": [1, 3],
                    "data_offsets": [0, 12],
                },
                "transformer_blocks.0.attn.to_q.lora_B.weight": {
                    "dtype": "F32",
                    "shape": [4, 1],
                    "data_offsets": [12, 28],
                },
            }
        ).encode()
        path.write_bytes(len(header).to_bytes(8, "little") + header + bytes(28))
        self.request["style_loras"] = [{"name": path.name, "strength": 0}]
        self.write_request()
        self.run_job()
        self.request["style_loras"][0]["strength"] = 1
        self.write_request()
        result, loader = self.run_job()
        loader.assert_called_once()
        self.assertFalse(result["metadata"]["reused_model"])

    def test_rewrite_off_does_not_load_optional_model(self):
        with mock.patch("modules_forge.qwen_image21.prompt_rewriter.rewrite_prompt") as rewrite:
            result, _ = self.run_job()
        rewrite.assert_not_called()
        self.assertEqual(
            result["metadata"]["prompt_rewrite"], {"enabled": False, "applied": False, "reason": "disabled"}
        )

    def test_rewrite_on_feeds_expansion_to_pipeline_then_adds_transparency(self):
        self.request["rewrite_prompt"] = True
        self.write_request()
        rewritten = {"enabled": True, "applied": True, "rewritten_prompt": "Expanded glass bird", "wh_ratio": "1:1"}
        with mock.patch("modules_forge.qwen_image21.prompt_rewriter.rewrite_prompt", return_value=rewritten) as rewrite:
            result, _ = self.run_job()
        self.assertEqual(rewrite.call_args.args[:5], (self.model.parent.resolve(), "a glass bird", 256, 320, 123))
        self.assertIn("Expanded glass bird", self.pipe.calls[0]["prompt"])
        self.assertIn("background is transparent", self.pipe.calls[0]["prompt"])
        self.assertEqual(result["metadata"]["prompt"], "a glass bird")
        self.assertEqual(result["metadata"]["prompt_rewrite"], rewritten)
        self.assertEqual((result["metadata"]["width"], result["metadata"]["height"]), (256, 320))

    def test_reference_edit_skips_t2i_rewriter_even_when_enabled(self):
        path = self.root / "reference.png"
        Image.new("RGB", (8, 8)).save(path)
        self.request.update(rewrite_prompt=True, input_images=[str(path)])
        self.write_request()
        with mock.patch("modules_forge.qwen_image21.prompt_rewriter.rewrite_prompt") as rewrite:
            result, _ = self.run_job()
        rewrite.assert_not_called()
        self.assertEqual(result["metadata"]["prompt_rewrite"]["reason"], "image_edit")

    def test_turning_rewrite_off_keeps_cached_image_model_but_uses_the_new_original_prompt(self):
        self.request.update(rewrite_prompt=True, transparent=False)
        self.write_request()
        expanded = {"enabled": True, "applied": True, "rewritten_prompt": "Expanded first prompt"}
        with mock.patch("modules_forge.qwen_image21.prompt_rewriter.rewrite_prompt", return_value=expanded):
            self.run_job()
        self.request.update(rewrite_prompt=False, prompt="Unmodified second prompt")
        self.write_request()
        with mock.patch("modules_forge.qwen_image21.prompt_rewriter.rewrite_prompt") as rewrite:
            result, loader = self.run_job()
        rewrite.assert_not_called()
        loader.assert_not_called()
        self.assertEqual(self.pipe.calls[-1]["prompt"], "Unmodified second prompt")
        self.assertEqual(result["metadata"]["prompt_rewrite"]["reason"], "disabled")

    def test_edit_rewriter_receives_ordered_images_only_when_explicitly_enabled(self):
        path = self.job / "reference.png"
        Image.new("RGBA", (256, 320), (10, 20, 30, 47)).save(path)
        self.request.update(rewrite_edit_prompt=True, input_images=[str(path)], transparent=False)
        self.write_request()
        rewritten = {"enabled": True, "applied": True, "rewritten_prompt": "Change the cup to blue."}
        with mock.patch("modules_forge.qwen_image21.prompt_rewriter.rewrite_prompt", return_value=rewritten) as rewrite:
            result, _ = self.run_job()
        self.assertEqual(len(rewrite.call_args.kwargs["images"]), 1)
        self.assertEqual(rewrite.call_args.kwargs["images"][0].getpixel((0, 0)), (10, 20, 30, 47))
        self.assertEqual(self.pipe.calls[0]["prompt"], rewritten["rewritten_prompt"])
        self.assertTrue(result["metadata"]["prompt_rewrite"]["applied"])

    def test_preserved_and_raw_rgba_outputs_survive_worker_boundary(self):
        path = self.job / "reference.png"
        mask_path = self.job / "edit-mask.png"
        Image.new("RGBA", (256, 320), (10, 20, 30, 17)).save(path)
        mask = Image.new("L", (256, 320))
        mask.paste(255, (100, 100, 140, 140))
        mask.save(mask_path)
        self.request.update(
            input_images=[str(path)],
            preserve_unmasked=True,
            edit_mask={"original_path": str(path), "mask_path": str(mask_path), "feather": 2},
        )
        self.write_request()
        result, _ = self.run_job()
        with Image.open(result["preserved_output_path"]) as fixed, Image.open(result["output_path"]) as raw:
            self.assertEqual(fixed.getpixel((0, 0)), (10, 20, 30, 17))
            self.assertEqual(raw.getpixel((0, 0)), (1, 2, 3, 47))
            self.assertEqual(fixed.getpixel((120, 120)), raw.getpixel((120, 120)))
        self.assertTrue(result["metadata"]["preservation"]["applied"])

    def test_rewrite_failure_or_cancel_never_runs_diffusion(self):
        self.request["rewrite_prompt"] = True
        self.write_request()
        for error in (ValueError("invalid JSON"), worker.GenerationCancelled("cancelled while rewriting")):
            with (
                self.subTest(error=error),
                mock.patch("modules_forge.qwen_image21.prompt_rewriter.rewrite_prompt", side_effect=error),
                mock.patch.object(worker, "_load_runtime") as loader,
            ):
                with self.assertRaises(type(error)):
                    worker.resident_run(self.payload)
            loader.assert_not_called()
            self.assertFalse((self.job / "result.json").exists())
            self.assertIsNone(worker._RESIDENT_RUNTIME)

    def test_resident_image_model_is_offloaded_then_reused_after_rewrite(self):
        self.pipe.maybe_free_model_hooks = mock.Mock()
        self.run_job()
        self.request["rewrite_prompt"] = True
        self.write_request()
        rewritten = {"enabled": True, "applied": True, "rewritten_prompt": "Expanded", "wh_ratio": "1:1"}

        def rewrite(*args):
            self.pipe.maybe_free_model_hooks.assert_called_once()
            return rewritten

        with mock.patch("modules_forge.qwen_image21.prompt_rewriter.rewrite_prompt", side_effect=rewrite):
            result, loader = self.run_job()
        loader.assert_not_called()
        self.assertTrue(result["metadata"]["reused_model"])

    def test_gpu_resident_image_model_is_parked_before_rewrite_and_restored_afterward(self):
        self.payload["memory_mode"] = "gpu"
        self.pipe.to = mock.Mock()
        self.run_job()
        self.request["rewrite_prompt"] = True
        self.write_request()

        def rewrite(*args):
            self.pipe.to.assert_called_once_with("cpu")
            return {"enabled": True, "applied": True, "rewritten_prompt": "Expanded"}

        with mock.patch("modules_forge.qwen_image21.prompt_rewriter.rewrite_prompt", side_effect=rewrite):
            result, loader = self.run_job()
        self.assertEqual(self.pipe.to.call_args_list, [mock.call("cpu"), mock.call("cuda:0")])
        loader.assert_not_called()
        self.assertTrue(result["metadata"]["reused_model"])

    def test_rewrite_discards_changed_gpu_pipeline_without_restoring_it(self):
        self.payload["memory_mode"] = "gpu"
        self.pipe.to = mock.Mock()
        self.run_job()
        self.request["rewrite_prompt"] = True
        self.payload["precision"] = "bf16"
        self.write_request()

        def rewrite(*args):
            self.assertIsNone(worker._RESIDENT_RUNTIME)
            self.pipe.to.assert_not_called()
            return {"enabled": True, "applied": True, "rewritten_prompt": "Expanded"}

        with mock.patch("modules_forge.qwen_image21.prompt_rewriter.rewrite_prompt", side_effect=rewrite):
            result, loader = self.run_job()
        loader.assert_called_once()
        self.pipe.to.assert_not_called()
        self.assertFalse(result["metadata"]["reused_model"])

    def test_offload_releases_unused_cache_without_touching_model_or_saved_pixels(self):
        self.fake_torch.cuda.is_initialized = lambda: True
        self.fake_torch.cuda.synchronize = mock.Mock()
        self.fake_torch.cuda.reset_peak_memory_stats = mock.Mock()
        self.fake_torch.cuda.memory_reserved = mock.Mock(side_effect=[8000 * 2**20, 300 * 2**20])
        self.fake_torch.cuda.memory_allocated = lambda: 200 * 2**20
        self.fake_torch.cuda.max_memory_allocated = lambda: 7000 * 2**20
        self.fake_torch.cuda.max_memory_reserved = lambda: 8000 * 2**20
        self.pipe.before_callback = self.fake_torch.cuda.empty_cache.reset_mock
        result, _ = self.run_job()
        self.fake_torch.cuda.empty_cache.assert_called_once()
        self.assertEqual(result["metadata"]["memory"]["released_cache_mib"], 7700.0)
        self.assertIs(worker._RESIDENT_RUNTIME["pipe"], self.pipe)
        with Image.open(result["output_path"]) as saved:
            self.assertEqual(saved.getpixel((0, 0)), (1, 2, 3, 47))

    def test_gpu_residency_does_not_trim_allocator_cache(self):
        cuda = types.SimpleNamespace(
            is_initialized=lambda: True,
            synchronize=mock.Mock(),
            memory_reserved=lambda: 8000 * 2**20,
            memory_allocated=lambda: 7000 * 2**20,
            max_memory_allocated=lambda: 7500 * 2**20,
            max_memory_reserved=lambda: 8000 * 2**20,
            empty_cache=mock.Mock(),
        )
        report = worker._idle_cuda_memory(types.SimpleNamespace(cuda=cuda), "gpu")
        cuda.empty_cache.assert_not_called()
        self.assertEqual(report["released_cache_mib"], 0)

    def test_model_reused_until_file_metadata_or_precision_or_memory_mode_changes(self):
        _, first = self.run_job()
        second_result, second = self.run_job()
        first.assert_called_once()
        second.assert_not_called()
        self.assertTrue(second_result["metadata"]["reused_model"])
        self.assertEqual(second_result["metadata"]["timings"]["load_seconds"], 0)
        (self.model / "model.safetensors").write_bytes(b"new shard")
        _, changed_file = self.run_job()
        changed_file.assert_called_once()
        self.payload["precision"] = "bf16"
        _, changed_precision = self.run_job()
        changed_precision.assert_called_once()
        self.payload["memory_mode"] = "gpu"
        _, changed_memory_mode = self.run_job()
        changed_memory_mode.assert_called_once()

    def test_overwritten_config_and_revision_marker_invalidate_cache(self):
        marker = self.model / ".revision"
        marker.write_text("first", encoding="utf-8")
        self.run_job()
        marker.write_text("second revision", encoding="utf-8")
        _, loader = self.run_job()
        loader.assert_called_once()
        path = self.model / "model_index.json"
        old = path.stat()
        os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns + 1_000_000))
        _, loader = self.run_job()
        loader.assert_called_once()

    def test_external_setup_manifest_changes_invalidate_cache_and_record_revision(self):
        manifest = self.model.parent / "model-files.json"
        manifest.write_text(json.dumps({"revision": "first"}), encoding="utf-8")
        result, _ = self.run_job()
        self.assertEqual(result["metadata"]["model_revision"], "first")
        manifest.write_text(json.dumps({"revision": "second_revision"}), encoding="utf-8")
        result, loader = self.run_job()
        loader.assert_called_once()
        self.assertEqual(result["metadata"]["model_revision"], "second_revision")

    def test_official_asset_changes_invalidate_resident_cache(self):
        previous = worker._cache_key(self.model, "turbo_official_int8", "offload")
        for name in ("model_index.json", "scheduler/scheduler_config.json", "transformer/weights.safetensors"):
            with self.subTest(asset=name):
                path = self.model.parent / "turbo" / "official" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"changed official asset")
                current = worker._cache_key(self.model, "turbo_official_int8", "offload")
                self.assertNotEqual(previous, current)
                previous = current

    def test_cancel_before_loading_discards_previous_cache_and_success_marker(self):
        self.run_job()
        (self.job / "cancel").touch()
        with mock.patch.object(worker, "_load_runtime") as loader:
            with self.assertRaises(worker.GenerationCancelled):
                worker.resident_run(self.payload)
        loader.assert_not_called()
        self.assertIsNone(worker._RESIDENT_RUNTIME)
        self.assertFalse((self.job / "result.json").exists())

    def test_cancel_after_loading_never_starts_inference(self):
        def load(*_args):
            (self.job / "cancel").touch()
            return self.runtime

        with mock.patch.object(worker, "_load_runtime", side_effect=load):
            with self.assertRaises(worker.GenerationCancelled):
                worker.resident_run(self.payload)
        self.assertEqual(self.pipe.calls, [])
        self.assertIsNone(worker._RESIDENT_RUNTIME)

    def test_cancel_callback_invalidates_cache_and_next_request_loads_fresh(self):
        self.pipe.before_callback = lambda: (self.job / "cancel").touch()
        with self.assertRaises(worker.GenerationCancelled):
            self.run_job()
        self.assertIsNone(worker._RESIDENT_RUNTIME)
        self.assertFalse((self.job / "result.json").exists())
        self.assertFalse((self.job / "output.png").exists())
        self.pipe.before_callback = None
        (self.job / "cancel").unlink()
        _, loader = self.run_job()
        loader.assert_called_once()

    def test_failure_during_inference_invalidates_cache(self):
        self.pipe.fail = True
        with self.assertRaisesRegex(RuntimeError, "test inference failure"):
            self.run_job()
        self.assertIsNone(worker._RESIDENT_RUNTIME)
        self.assertIsNone(worker._RESIDENT_KEY)
        self.assertFalse((self.job / "result.json").exists())

    def test_non_grid_size_is_rejected_instead_of_silently_rounded(self):
        self.request["width"] = 257
        self.write_request()
        with mock.patch.object(worker, "_load_runtime") as loader:
            with self.assertRaisesRegex(ValueError, "multiple of 32"):
                worker.resident_run(self.payload)
        loader.assert_not_called()

    def test_ten_references_are_accepted_but_urls_and_conflicting_modes_rejected(self):
        reference = self.root / "one.png"
        Image.new("RGBA", (2, 2)).save(reference)
        self.request["input_images"] = [str(reference)] * 10
        self.write_request()
        worker._read_request(self.payload)
        self.request["input_images"] = ["https://example.com/reference.png"]
        self.write_request()
        with self.assertRaisesRegex(ValueError, "absolute local"):
            worker._read_request(self.payload)
        self.request["input_images"] = []
        self.request["precision"] = "bf16"
        self.write_request()
        with self.assertRaisesRegex(ValueError, "disagree"):
            worker._read_request(self.payload)


class WorkerLoaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.job = Path(self.temp.name)
        self.events = []
        self.components = {}
        self.torch = fake_torch()
        events, components = self.events, self.components

        class Linear8bitLt:
            pass

        class Config:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        class Component:
            is_loaded_in_8bit = True

            def __init__(self, name):
                self.name = name
                self.quantized_modules = [Linear8bitLt(), Linear8bitLt()]

            def modules(self):
                return iter([self, *self.quantized_modules])

            def to(self, device):
                events.append((self.name, "to", device))
                return self

            @classmethod
            def from_pretrained(cls, path, **kwargs):
                name = kwargs.get("subfolder", Path(path).name)
                events.append((name, "load", path, kwargs))
                component = cls(name)
                components[name] = component
                return component

        class Pipe:
            @classmethod
            def from_pretrained(cls, path, **kwargs):
                events.append(("pipeline", "load", path, kwargs))
                return cls()

            def enable_model_cpu_offload(self, **kwargs):
                events.append(("pipeline", "offload", kwargs))

            def to(self, device):
                events.append(("pipeline", "to", device))

            def set_progress_bar_config(self, **kwargs):
                pass

        class Scheduler:
            @classmethod
            def from_pretrained(cls, path, **kwargs):
                events.append(("scheduler", "load", path, kwargs))
                return types.SimpleNamespace(config=types.SimpleNamespace(shift_terminal=None))

        self.Component = Component
        self.validator = mock.Mock()
        self.modules = {
            "torch": self.torch,
            "diffusers": types.SimpleNamespace(
                BitsAndBytesConfig=Config,
                QwenImage21Pipeline=Pipe,
                QwenImage21Transformer2DModel=Component,
                FlowMatchEulerDiscreteScheduler=Scheduler,
            ),
            "transformers": types.SimpleNamespace(BitsAndBytesConfig=Config, Qwen3VLForConditionalGeneration=Component),
            "bitsandbytes.nn": types.SimpleNamespace(Linear8bitLt=Linear8bitLt),
            "modules_forge.qwen_image21_environment": types.SimpleNamespace(validate_running_versions=self.validator),
        }
        patcher = patched_modules(self.modules)
        patcher.__enter__()
        self.addCleanup(patcher.__exit__, None, None, None)
        environment = mock.patch.dict(os.environ, {})
        environment.start()
        self.addCleanup(environment.stop)
        versions = mock.patch.object(worker, "_versions", return_value={"diffusers": "pinned"})
        versions.start()
        self.addCleanup(versions.stop)
        cache = mock.patch(
            "modules_forge.qwen_image21.quantized_cache.load_or_create",
            side_effect=lambda _model, _identity, _load, create, _save, **_kwargs: (create(), {"status": "created"}),
        )
        cache.start()
        self.addCleanup(cache.stop)
        # These tests exercise mocked loader ordering, not installed GPU
        # distributions. Cache identity/serialization have their own tests.
        identity = mock.patch(
            "modules_forge.qwen_image21.quantized_cache.component_identity",
            side_effect=lambda _path, name, precision, **_kwargs: {"component": name, "precision": precision},
        )
        identity.start()
        self.addCleanup(identity.stop)
        output = redirect_stdout(io.StringIO())
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)

    def load(self, precision="int8", memory_mode="offload"):
        return worker._load_runtime(self.job, {"precision": precision, "memory_mode": memory_mode}, self.job)

    def test_both_components_quantize_on_gpu_then_park_on_cpu_before_pipeline_offload(self):
        runtime = self.load()
        self.validator.assert_called_once()
        self.assertEqual(
            [(event[0], event[1]) for event in self.events],
            [
                ("transformer", "load"),
                ("transformer", "to"),
                ("text_encoder", "load"),
                ("text_encoder", "to"),
                ("pipeline", "load"),
                ("pipeline", "offload"),
            ],
        )
        for event in (self.events[0], self.events[2]):
            kwargs = event[3]
            self.assertEqual(kwargs["device_map"], {"": "cuda:0"})
            self.assertEqual(kwargs["torch_dtype"], "bfloat16")
            self.assertTrue(kwargs["local_files_only"])
            self.assertTrue(kwargs["use_safetensors"])
            self.assertTrue(kwargs["quantization_config"].kwargs["load_in_8bit"])
        self.assertEqual(self.events[1][2], "cpu")
        self.assertEqual(self.events[3][2], "cpu")
        self.assertIs(self.events[4][3]["transformer"], self.components["transformer"])
        self.assertIs(self.events[4][3]["text_encoder"], self.components["text_encoder"])
        self.assertTrue(self.events[4][3]["local_files_only"])
        self.assertEqual(runtime["int8_layers"], {"transformer": 2, "text_encoder": 2})
        self.assertEqual(
            self.events[0][3]["quantization_config"].kwargs["llm_int8_skip_modules"], list(worker.INT8_SKIP_MODULES)
        )
        self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")

    def test_bf16_does_not_construct_quantized_components_and_respects_gpu_mode(self):
        runtime = self.load(precision="bf16", memory_mode="gpu")
        self.assertEqual([(event[0], event[1]) for event in self.events], [("pipeline", "load"), ("pipeline", "to")])
        self.assertEqual(self.events[1][2], "cuda:0")
        self.assertEqual(runtime["int8_layers"], {})
        self.assertEqual(self.events[0][3]["torch_dtype"], "bfloat16")

    def test_turbo_bf16_replaces_transformer_and_scheduler(self):
        runtime = self.load(precision="turbo_bf16")
        self.assertEqual(
            [event[:2] for event in self.events],
            [("transformer", "load"), ("pipeline", "load"), ("scheduler", "load"), ("pipeline", "offload")],
        )
        self.assertEqual(self.events[0][3]["subfolder"], "transformer")
        self.assertIs(self.events[1][3]["transformer"], self.components["transformer"])
        self.assertIsNone(runtime["pipe"].scheduler.config.shift_terminal)

    def test_official_fun_acc_keeps_the_adapter_stack_pdd_scheduler(self):
        scheduler = object()
        config = {"pdd_sigmas": [1, 0.75, 0.45, 0.15, 0], "pdd_block_size": 1}

        def load_stack(pipe, *_args):
            pipe.scheduler = scheduler
            return [], {"name": "Fun Acc"}, config, None

        with (
            mock.patch("modules_forge.qwen_image21.turbo.turbo_manifest", return_value={}),
            mock.patch("modules_forge.qwen_image21.adapter_stack.load_stack", side_effect=load_stack),
        ):
            runtime = worker._load_runtime(
                self.job, {"precision": "turbo_official_int8", "memory_mode": "offload", "fun_acc": True}, self.job
            )
        self.assertIs(runtime["pipe"].scheduler, scheduler)
        self.assertIs(runtime["fun_acc_config"], config)
        self.assertFalse(any(event[:2] == ("scheduler", "load") for event in self.events))

    def test_official_int8_uses_official_transformer_and_shared_encoder(self):
        official = self.job.parent / "turbo" / "official"
        record = {"model": OFFICIAL_ID, "revision": OFFICIAL_REVISION, "files": {}}
        with (
            mock.patch("modules_forge.qwen_image21.turbo.turbo_manifest", return_value=record),
            mock.patch(
                "modules_forge.qwen_image21.quantized_cache.component_identity",
                side_effect=lambda _p, n, p, **_k: {"component": n, "precision": p},
            ) as identities,
        ):
            runtime = self.load(precision="turbo_official_int8")
        self.assertEqual(runtime["int8_layers"], {"transformer": 2, "text_encoder": 2})
        self.assertEqual(Path(self.events[0][2]).resolve(), (official / "transformer").resolve())
        self.assertEqual(Path(self.events[2][2]).resolve(), self.job.resolve())
        self.assertEqual(self.events[2][3]["subfolder"], "text_encoder")
        self.assertEqual(
            Path(identities.call_args_list[0].kwargs["source_path"]).resolve(), (official / "transformer").resolve()
        )
        self.assertEqual(identities.call_args_list[0].kwargs["source_record"], record)
        self.assertEqual(identities.call_args_list[1].kwargs, {"skip_modules": ()})
        scheduler = next(event for event in self.events if event[:2] == ("scheduler", "load"))
        self.assertEqual(
            (Path(scheduler[2]) / scheduler[3].get("subfolder", "")).resolve(), (official / "scheduler").resolve()
        )

    def test_official_bf16_uses_official_transformer_with_shared_pipeline(self):
        runtime = self.load(precision="turbo_official_bf16")
        self.assertEqual(
            [event[:2] for event in self.events],
            [("transformer", "load"), ("pipeline", "load"), ("scheduler", "load"), ("pipeline", "offload")],
        )
        transformer = self.events[0]
        self.assertEqual(
            (Path(transformer[2]) / transformer[3].get("subfolder", "")).resolve(),
            (self.job.parent / "turbo" / "official" / "transformer").resolve(),
        )
        self.assertEqual(Path(self.events[1][2]).resolve(), self.job.resolve())
        self.assertIs(self.events[1][3]["transformer"], self.components["transformer"])
        self.assertEqual(runtime["int8_layers"], {})

    def test_official_w4a8_packs_official_transformer_and_shared_encoder(self):
        converter = types.SimpleNamespace(
            validate_dependency=mock.Mock(),
            load_model=mock.Mock(
                side_effect=lambda _folder, name, _factory, **_k: (self.Component(name), {"layers": 2})
            ),
            load_saved_model=mock.Mock(),
            save_model=mock.Mock(),
        )
        record = {"model": OFFICIAL_ID, "revision": OFFICIAL_REVISION, "files": {}}
        with (
            patched_modules({"modules_forge.qwen_image21.w4a8": converter}),
            mock.patch.object(self.Component, "load_config", create=True, return_value={}),
            mock.patch.object(self.Component, "from_config", create=True),
            mock.patch.object(
                self.Component,
                "config_class",
                create=True,
                new=types.SimpleNamespace(from_pretrained=lambda *_a, **_k: {}),
            ),
            mock.patch("modules_forge.qwen_image21.turbo.turbo_manifest", return_value=record),
        ):
            runtime = self.load(precision="turbo_official_w4a8")
        self.assertEqual(runtime["w4a8"], {"transformer": {"layers": 2}, "text_encoder": {"layers": 2}})
        calls = converter.load_model.call_args_list
        self.assertEqual(
            Path(calls[0].args[0]).resolve(), (self.job.parent / "turbo" / "official" / "transformer").resolve()
        )
        self.assertEqual(Path(calls[1].args[0]).resolve(), (self.job / "text_encoder").resolve())

    def test_local_single_float_int8_uses_staged_folder_but_identity_uses_original(self):
        from contextlib import nullcontext

        source = self.job / "custom.safetensors"
        source.write_bytes(b"source")
        staged = self.job / "transformer"
        staged.mkdir()
        request = {"precision": "int8", "memory_mode": "offload", "local_model": str(source),
                   "local_source": {"transformer": str(source), "format": "float", "identity": {"sha256": "source"}}}
        with (mock.patch("modules_forge.qwen_image21.single_file.source_guard", return_value=(lambda: None, lambda: None)),
              mock.patch("modules_forge.qwen_image21.single_file._plan"),
              mock.patch("modules_forge.qwen_image21.single_file.staged_transformer", return_value=nullcontext(staged)) as convert,
              mock.patch("modules_forge.qwen_image21.quantized_cache.component_identity",
                         side_effect=lambda _p, n, p, **_k: {"component": n, "precision": p}) as identities):
            worker._load_runtime(self.job, request, self.job)
        convert.assert_called_once()
        self.assertEqual(Path(self.events[0][2]), staged)
        self.assertEqual(identities.call_args_list[0].kwargs["source_path"], source)
        self.assertIn("source_transform", identities.call_args_list[0].kwargs)

    def test_local_single_float_w4a8_uses_staged_folder_but_identity_uses_original(self):
        from contextlib import nullcontext

        source = self.job / "custom.safetensors"
        source.write_bytes(b"source")
        staged = self.job / "transformer"
        staged.mkdir()
        request = {"precision": "w4a8", "memory_mode": "offload", "local_model": str(source),
                   "local_source": {"transformer": str(source), "format": "float", "identity": {"sha256": "source"}}}
        converter = types.SimpleNamespace(validate_dependency=mock.Mock(),
            load_model=mock.Mock(side_effect=lambda _folder, name, _factory, **_k: (self.Component(name), {"layers": 2})),
            load_saved_model=mock.Mock(), save_model=mock.Mock())
        with (patched_modules({"modules_forge.qwen_image21.w4a8": converter}),
              mock.patch.object(self.Component, "from_config", create=True),
              mock.patch.object(self.Component, "config_class", create=True,
                                new=types.SimpleNamespace(from_pretrained=lambda *_a, **_k: {})),
              mock.patch("modules_forge.qwen_image21.single_file.source_guard", return_value=(lambda: None, lambda: None)),
              mock.patch("modules_forge.qwen_image21.single_file._plan"),
              mock.patch("modules_forge.qwen_image21.single_file.staged_transformer", return_value=nullcontext(staged)) as convert,
              mock.patch("modules_forge.qwen_image21.quantized_cache.component_identity",
                         side_effect=lambda _p, n, p, **_k: {"component": n, "precision": p}) as identities):
            worker._load_runtime(self.job, request, self.job)
        convert.assert_called_once()
        self.assertEqual(converter.load_model.call_args_list[0].args[0], staged)
        self.assertEqual(identities.call_args_list[0].kwargs["source_path"], source)
        self.assertIn("source_transform", identities.call_args_list[0].kwargs)

    def test_turbo_q4_loads_gguf_transformer_and_int8_encoder(self):
        gguf = object()
        with (
            mock.patch("modules_forge.qwen_image21.turbo.load_gguf_transformer", return_value=gguf) as load_gguf,
            mock.patch.object(worker.importlib.metadata, "version", return_value="0.19.0"),
        ):
            runtime = self.load(precision="turbo_q4_k_m")
        load_gguf.assert_called_once_with(self.job)
        self.assertEqual(
            [event[:2] for event in self.events],
            [
                ("text_encoder", "load"),
                ("text_encoder", "to"),
                ("pipeline", "load"),
                ("scheduler", "load"),
                ("pipeline", "offload"),
            ],
        )
        self.assertIs(self.events[2][3]["transformer"], gguf)
        self.assertEqual(runtime["int8_layers"], {"text_encoder": 2})
        self.assertEqual(runtime["versions"]["gguf"], "0.19.0")

    def test_regular_q4_loads_gguf_transformer_with_base_scheduler(self):
        gguf = object()
        with (
            mock.patch("modules_forge.qwen_image21.regular_gguf.load_gguf_transformer", return_value=gguf) as load_gguf,
            mock.patch.object(worker.importlib.metadata, "version", return_value="0.19.0"),
        ):
            runtime = self.load(precision="base_q4_k_m")
        load_gguf.assert_called_once_with(self.job)
        self.assertEqual(
            [event[:2] for event in self.events],
            [
                ("text_encoder", "load"),
                ("text_encoder", "to"),
                ("pipeline", "load"),
                ("pipeline", "offload"),
            ],
        )
        self.assertIs(self.events[2][3]["transformer"], gguf)
        self.assertEqual(runtime["int8_layers"], {"text_encoder": 2})
        self.assertEqual(runtime["versions"]["gguf"], "0.19.0")

    def test_int8_gpu_mode_still_stages_loading_and_only_moves_pipeline_at_end(self):
        self.load(memory_mode="gpu")
        self.assertEqual(self.events[1][2], "cpu")
        self.assertEqual(self.events[3][2], "cpu")
        self.assertEqual(self.events[-1], ("pipeline", "to", "cuda:0"))

    def test_quantization_flag_without_actual_int8_layers_is_rejected(self):
        with mock.patch.object(self.Component, "modules", return_value=iter([])):
            with self.assertRaisesRegex(RuntimeError, "not loaded as bitsandbytes INT8"):
                self.load()
        self.assertEqual(len(self.events), 1)

    def test_cancellation_between_component_loads_skips_encoder_and_pipeline(self):
        original = self.Component.to

        def cancel_after_parking(component, device):
            result = original(component, device)
            (self.job / "cancel").touch()
            return result

        with mock.patch.object(self.Component, "to", cancel_after_parking):
            with self.assertRaises(worker.GenerationCancelled):
                self.load()
        self.assertEqual(
            [(event[0], event[1]) for event in self.events], [("transformer", "load"), ("transformer", "to")]
        )


class Int8OffloadMetadataTests(unittest.TestCase):
    def test_parent_apply_preserves_metadata_phase_and_aliases_without_copying_weight(self):
        import torch

        class TinyInt8Linear(torch.nn.Module):
            def __init__(self, initialized):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones((4, 4), dtype=torch.int8), requires_grad=False)
                scales = torch.arange(4, dtype=torch.float32)
                self.weight.CB = None if initialized else self.weight.data
                self.weight.SCB = None if initialized else scales
                self.state = types.SimpleNamespace(
                    CB=self.weight.data if initialized else None,
                    SCB=scales if initialized else None,
                    idx=torch.tensor([1, 2], dtype=torch.int64),
                )

        for initialized in (False, True):
            with self.subTest(initialized=initialized):
                layer = TinyInt8Linear(initialized)
                model = torch.nn.Sequential(layer)
                with mock.patch.dict(
                    sys.modules, {"bitsandbytes.nn": types.SimpleNamespace(Linear8bitLt=TinyInt8Linear)}
                ):
                    worker._install_int8_offload_fix(model)
                old_weight = layer.weight.data
                model._apply(lambda tensor: tensor.clone())
                self.assertNotEqual(layer.weight.data_ptr(), old_weight.data_ptr())
                active, inactive = (layer.state, layer.weight) if initialized else (layer.weight, layer.state)
                self.assertEqual(active.CB.data_ptr(), layer.weight.data_ptr())
                self.assertIsNone(inactive.CB)
                self.assertIsNone(inactive.SCB)
                self.assertEqual(active.SCB.dtype, torch.float32)
                torch.testing.assert_close(active.SCB, torch.arange(4, dtype=torch.float32))
                self.assertEqual(layer.state.idx.dtype, torch.int64)
                self.assertEqual(layer.state.idx.tolist(), [1, 2])


@unittest.skipUnless(
    os.environ.get("QWEN_IMAGE21_CPU_RUNTIME_TEST") == "1", "requires the pinned Qwen dedicated environment"
)
class QwenImage21RuntimeCpuTests(unittest.TestCase):
    """Opt-in checks of actual upstream modules with tiny random CPU weights.

    Run with QWEN_IMAGE21_CPU_RUNTIME_TEST=1 in the isolated worker environment.
    This exercises architecture/KV-cache/RGBA compatibility, not model quality
    or the CUDA-only Diffusers bitsandbytes loader.
    """

    @classmethod
    def setUpClass(cls):
        from modules_forge.qwen_image21_environment import validate_running_versions

        validate_running_versions()

    def test_real_transformer_cpu_cache_matches_uncached_target(self):
        import torch
        from diffusers import QwenImage21Transformer2DModel
        from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache

        generator = torch.Generator(device="cpu").manual_seed(0)
        model = (
            QwenImage21Transformer2DModel(
                patch_size=1,
                in_channels=4,
                out_channels=4,
                num_layers=2,
                attention_head_dim=16,
                num_attention_heads=2,
                context_in_dim=8,
                mlp_ratio=2,
                axes_dims_rope=(4, 6, 6),
            )
            .to("cpu")
            .eval()
        )
        inputs = {
            "hidden_states": torch.randn((1, 4, 4), generator=generator),
            "encoder_hidden_states": torch.randn((1, 4, 8), generator=generator),
            "encoder_hidden_states_mask": torch.ones((1, 4), dtype=torch.long),
            "img_shapes": [[(1, 2, 2)]],
            "img_mask": torch.tensor([[False, False, False, False, True]]),
        }
        cache = QwenImage21KVCache(2)
        with torch.no_grad():
            model(**inputs, timestep=torch.tensor([0.9]), kv_cache=cache, kv_cache_mode="extract", return_dict=False)
            actual = model(
                **inputs, timestep=torch.tensor([0.4]), kv_cache=cache, kv_cache_mode="cached", return_dict=False
            )[0]
            reference = model(**inputs, timestep=torch.tensor([0.4]), return_dict=False)[0][:, -4:]
        self.assertEqual(tuple(actual.shape), (1, 4, 4))
        torch.testing.assert_close(actual, reference, atol=2e-5, rtol=2e-5)

    def test_real_vae_cpu_decodes_four_channels_and_processor_returns_rgba(self):
        import torch
        from diffusers import AutoencoderKLQwenImage21
        from diffusers.image_processor import VaeImageProcessor

        model = (
            AutoencoderKLQwenImage21(
                base_dim=4,
                decoder_base_dim=4,
                z_dim=4,
                dim_mult=[1, 1, 1, 1, 1],
                num_res_blocks=1,
                attn_scales=[],
                temperal_downsample=[False, True, True, True],
                latents_mean=[0.0] * 4,
                latents_std=[1.0] * 4,
            )
            .to("cpu")
            .eval()
        )
        with torch.no_grad():
            latent = model.encode(torch.zeros((1, 4, 1, 96, 96))).latent_dist.mode()
            decoded = model.decode(latent, return_dict=False)[0][:, :, 0]
        self.assertEqual(tuple(latent.shape[-2:]), (6, 6))
        self.assertEqual(tuple(decoded.shape), (1, 4, 96, 96))
        image = VaeImageProcessor(vae_scale_factor=16, vae_latent_channels=4).postprocess(decoded, output_type="pil")[0]
        self.assertEqual(image.mode, "RGBA")

    def test_real_pipeline_accepts_every_worker_sampling_argument(self):
        from diffusers import QwenImage21Pipeline

        parameters = inspect.signature(QwenImage21Pipeline.__call__).parameters
        arguments = {
            "prompt",
            "image",
            "width",
            "height",
            "num_inference_steps",
            "true_cfg_scale",
            "use_kv_cache",
            "output_resolution",
            "generator",
            "num_images_per_prompt",
            "output_type",
            "return_dict",
            "callback_on_step_end",
            "callback_on_step_end_tensor_inputs",
        }
        self.assertTrue(arguments.issubset(parameters))
        self.assertEqual(QwenImage21Pipeline.model_cpu_offload_seq, "text_encoder->transformer->vae")


@unittest.skipUnless(
    os.environ.get("QWEN_IMAGE21_GPU_RUNTIME_TEST") == "1", "requires explicit tiny-model CUDA validation"
)
class QwenImage21RuntimeGpuTests(unittest.TestCase):
    """Actual production INT8 component loaders on tiny random local weights."""

    @classmethod
    def setUpClass(cls):
        from modules_forge.qwen_image21_environment import validate_running_versions

        validate_running_versions()

    def test_real_int8_components_survive_gpu_cpu_and_pipeline_offload(self):
        import torch
        from bitsandbytes.nn import Linear8bitLt
        from diffusers import (
            AutoencoderKLQwenImage21,
            FlowMatchEulerDiscreteScheduler,
            QwenImage21Pipeline,
            QwenImage21Transformer2DModel,
        )
        from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

        self.assertTrue(torch.cuda.is_available(), "CUDA is required by this explicitly enabled test")
        self.assertTrue(torch.cuda.is_bf16_supported())
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            transformer = QwenImage21Transformer2DModel(
                patch_size=1,
                in_channels=4,
                out_channels=4,
                num_layers=2,
                attention_head_dim=16,
                num_attention_heads=2,
                context_in_dim=32,
                mlp_ratio=2,
                axes_dims_rope=(4, 6, 6),
            )
            transformer.save_pretrained(directory / "transformer")
            text_encoder = Qwen3VLForConditionalGeneration(
                Qwen3VLConfig(
                    text_config={
                        "vocab_size": 64,
                        "hidden_size": 32,
                        "intermediate_size": 64,
                        "num_hidden_layers": 2,
                        "num_attention_heads": 2,
                        "num_key_value_heads": 2,
                        "head_dim": 16,
                        "max_position_embeddings": 64,
                        "rope_parameters": {"rope_type": "default", "mrope_section": [2, 3, 3]},
                    },
                    vision_config={
                        "depth": 1,
                        "hidden_size": 32,
                        "intermediate_size": 64,
                        "num_heads": 2,
                        "out_hidden_size": 32,
                        "patch_size": 2,
                        "temporal_patch_size": 1,
                        "num_position_embeddings": 16,
                        "deepstack_visual_indexes": [],
                    },
                    image_token_id=60,
                    video_token_id=61,
                    vision_start_token_id=62,
                    vision_end_token_id=63,
                )
            )
            text_encoder.save_pretrained(directory / "text_encoder")
            del transformer, text_encoder

            def assemble_pipeline(_path, **kwargs):
                # Only tokenization and non-quantized asset loading are replaced.
                # Both INT8 loaders, all actual model classes, and the real
                # Diffusers device/offload implementation remain in use.
                assert_int8(kwargs["transformer"], "cpu")
                assert_int8(kwargs["text_encoder"], "cpu")
                vae = AutoencoderKLQwenImage21(
                    base_dim=4,
                    decoder_base_dim=4,
                    z_dim=4,
                    dim_mult=[1, 1, 1, 1, 1],
                    num_res_blocks=1,
                    attn_scales=[],
                    temperal_downsample=[False, True, True, True],
                    latents_mean=[0.0] * 4,
                    latents_std=[1.0] * 4,
                ).to(dtype=torch.bfloat16)

                class TinyProcessor:
                    tokenizer = types.SimpleNamespace(encode=lambda _text: [60])

                    def apply_chat_template(self, *_args, **_kwargs):
                        return [[1]]

                processor = TinyProcessor()
                return QwenImage21Pipeline(
                    scheduler=FlowMatchEulerDiscreteScheduler(),
                    vae=vae,
                    processor=processor,
                    transformer=kwargs["transformer"],
                    text_encoder=kwargs["text_encoder"],
                )

            def assert_int8(model, device):
                layers = [module for module in model.modules() if isinstance(module, Linear8bitLt)]
                self.assertGreater(len(layers), 0)
                self.assertTrue(all(layer.weight.dtype == torch.int8 for layer in layers))
                self.assertTrue(all(layer.weight.device.type == device for layer in layers))
                for index, layer in enumerate(layers):
                    for owner_name, owner in (("weight", layer.weight), ("state", layer.state)):
                        for name, value in vars(owner).items():
                            if isinstance(value, torch.Tensor):
                                self.assertEqual(value.device.type, device, f"INT8 layer {index}: {owner_name}.{name}")
                                if name == "SCB":
                                    self.assertEqual(value.dtype, torch.float32)
                                if name == "CB":
                                    self.assertEqual(value.data_ptr(), layer.weight.data_ptr())
                return len(layers)

            def allocated():
                torch.cuda.synchronize()
                return torch.cuda.memory_allocated()

            def int8_bytes(model):
                return sum(module.weight.numel() for module in model.modules() if isinstance(module, Linear8bitLt))

            def forward_components(pipe):
                with torch.inference_mode():
                    encoded = pipe.text_encoder(
                        input_ids=torch.tensor([[1, 2, 3, 4]], device="cuda:0"),
                        attention_mask=torch.ones((1, 4), dtype=torch.long, device="cuda:0"),
                        output_hidden_states=True,
                    ).hidden_states[-1]
                    result = pipe.transformer(
                        hidden_states=torch.randn((1, 4, 4), device="cuda:0", dtype=torch.bfloat16),
                        encoder_hidden_states=encoded,
                        encoder_hidden_states_mask=torch.ones((1, 4), dtype=torch.long, device="cuda:0"),
                        timestep=torch.tensor([0.4], device="cuda:0", dtype=torch.bfloat16),
                        img_shapes=[[(1, 2, 2)]],
                        img_mask=torch.tensor([[False, False, False, False, True]], device="cuda:0"),
                        return_dict=False,
                    )[0]
                self.assertEqual(tuple(encoded.shape), (1, 4, 32))
                self.assertEqual(tuple(result.shape), (1, 8, 4))
                self.assertTrue(torch.isfinite(result).all().item())

            with mock.patch.object(QwenImage21Pipeline, "from_pretrained", side_effect=assemble_pipeline):
                runtime = worker._load_runtime(directory, {"precision": "int8", "memory_mode": "gpu"}, directory)
            pipe = runtime["pipe"]
            self.assertEqual(assert_int8(pipe.transformer, "cuda"), runtime["int8_layers"]["transformer"])
            self.assertEqual(assert_int8(pipe.text_encoder, "cuda"), runtime["int8_layers"]["text_encoder"])
            trace = {"int8_layers": runtime["int8_layers"], "cycles": []}
            trace["loaded_gpu_bytes"] = allocated()
            pipe.to("cpu")
            assert_int8(pipe.transformer, "cpu")
            assert_int8(pipe.text_encoder, "cpu")
            gc.collect()
            trace["parked_cpu_bytes"] = allocated()
            self.assertGreaterEqual(
                trace["loaded_gpu_bytes"] - trace["parked_cpu_bytes"],
                int8_bytes(pipe.transformer) + int8_bytes(pipe.text_encoder),
            )
            pipe.to("cuda:0")
            forward_components(pipe)
            pipe.to("cpu")
            assert_int8(pipe.transformer, "cpu")
            assert_int8(pipe.text_encoder, "cpu")
            pipe.enable_model_cpu_offload(gpu_id=0, device="cuda")
            self.assertEqual(len(pipe._all_hooks), 3)
            for _ in range(2):
                forward_components(pipe)
                assert_int8(pipe.text_encoder, "cpu")
                assert_int8(pipe.transformer, "cuda")
                before_offload = allocated()
                pipe.maybe_free_model_hooks()
                assert_int8(pipe.transformer, "cpu")
                assert_int8(pipe.text_encoder, "cpu")
                gc.collect()
                after_offload = allocated()
                self.assertGreaterEqual(before_offload - after_offload, int8_bytes(pipe.transformer))
                trace["cycles"].append({"before_bytes": before_offload, "after_bytes": after_offload})
            sys.stdout.write("INT8 offload regression: " + json.dumps(trace) + "\n")
            torch.cuda.synchronize()
            del pipe, runtime
            worker.clear_runtime()


if __name__ == "__main__":
    unittest.main()
