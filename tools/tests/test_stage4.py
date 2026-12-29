"""Regression contracts for Studio output, generation controls and shared workspace state."""

import io
import multiprocessing
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tools.tests.test_stage2_integration import ROOT, load


def concurrent_update(root, key, barrier):
    from modules_forge import aikimi_gallery, prompt_library

    for module, update in (
        (prompt_library, lambda: prompt_library.PromptLibrary(root).save({"id": key, "title": key})),
        (aikimi_gallery, lambda: aikimi_gallery.Gallery(root).favorite("outputs/" + key + ".wav", True)),
    ):
        original = module.write_json

        def slow_write(path, value, original=original):
            time.sleep(0.25)
            original(path, value)

        with patch.object(module, "write_json", slow_write):
            barrier.wait(timeout=30)
            update()


class WorkspaceRegressionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        (self.root / "outputs").mkdir()

    def test_initialized_app_contracts(self):
        import subprocess

        result = subprocess.run(  # noqa: S603 - isolated CPU Forge initialization
            [sys.executable, "-m", "tools.tests.stage4_app_probe"],
            cwd=ROOT,
            capture_output=True,
            encoding="utf8",
            errors="replace",
            timeout=240,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_two_processes_preserve_updates(self):
        from modules_forge.aikimi_gallery import Gallery
        from modules_forge.prompt_library import PromptLibrary

        library = PromptLibrary(self.root)
        library.entries()
        ctx = multiprocessing.get_context("spawn")
        barrier = ctx.Barrier(2)
        children = []
        for key in ("sky", "sea"):
            (self.root / f"outputs/{key}.wav").touch()
            child = ctx.Process(target=concurrent_update, args=(self.root, key, barrier))
            child.start()
            children.append(child)
        for child in children:
            child.join(45)
            if child.is_alive():
                child.terminate()
                child.join()
            self.assertEqual(child.exitcode, 0)
        with self.subTest(store="templates"):
            self.assertEqual({"sky", "sea"}, {v["id"] for v in library.entries()} - {"landscape"})
        with self.subTest(store="favorites"):
            items = Gallery(self.root).list_items(favorites=True)["items"]
            self.assertEqual({item["id"] for item in items}, {"outputs/sky.wav", "outputs/sea.wav"})

    def test_workspace_state_outside_backup_list(self):
        from modules import config_states
        from modules_forge.aikimi_gallery import Gallery
        from modules_forge.prompt_library import PromptLibrary

        gallery = Gallery(self.root)
        (self.root / "outputs/test.wav").touch()
        gallery.favorite("outputs/test.wav", True)
        library = PromptLibrary(self.root)
        library.entries()
        output = io.StringIO()
        with (
            patch.object(config_states, "config_states_dir", self.root / "config_states"),
            patch.object(config_states, "all_config_states", {}),
            redirect_stdout(output),
        ):
            self.assertFalse(config_states.list_config_states())
        self.assertEqual(output.getvalue(), "")
        for path in (gallery.favorites_path, library.path):
            self.assertEqual(path.parent, self.root / "config_states/aikimi_workspace")

    def _create_gallery_files(self, paths):
        for path in paths:
            file = self.root / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.touch()

    def _gallery_with_favorites(self, identifiers):
        from modules_forge.aikimi_gallery import Gallery
        from modules_forge.workspace_store import write_json

        gallery = Gallery(self.root)
        write_json(gallery.favorites_path, identifiers)
        return gallery

    def test_gallery_resolves_root_once_when_validating_saved_favorites(self):
        from modules_forge import aikimi_gallery

        keys = [f"outputs/clip-{i}.wav" for i in range(500)]
        self._create_gallery_files(keys)
        gallery = aikimi_gallery.Gallery(self.root)
        with (
            patch.object(gallery, "_read_favorites", return_value=keys),
            patch.object(aikimi_gallery, "managed_path", wraps=aikimi_gallery.managed_path) as validate,
            patch.object(Path, "resolve", autospec=True, side_effect=Path.resolve) as resolve,
        ):
            self.assertEqual(gallery._favorites(), set(keys))
        self.assertCountEqual([call.args for call in validate.call_args_list], [(self.root, key) for key in keys])
        self.assertCountEqual(
            [call.args[0] for call in resolve.call_args_list], [self.root, *(self.root / key for key in keys)]
        )

    def test_gallery_empty_favorites_skip_all_output_directories(self):
        from modules_forge import aikimi_gallery

        self._create_gallery_files(f"outputs/{i}.wav" for i in range(101))
        gallery = aikimi_gallery.Gallery(self.root)
        with (
            patch.object(aikimi_gallery.os, "scandir", wraps=aikimi_gallery.os.scandir) as scan,
            patch.object(aikimi_gallery, "managed_path", wraps=aikimi_gallery.managed_path) as validate,
        ):
            result = gallery.list_items(favorites=True)
        self.assertEqual(result, {"items": [], "total": 0, "truncated": False})
        scan.assert_not_called()
        validate.assert_called_once_with(self.root, gallery.favorites_path.relative_to(self.root).as_posix())

    def test_gallery_favorites_ignore_unrelated_jobs_and_siblings(self):
        from modules_forge import aikimi_gallery

        self._create_gallery_files(f"outputs/moss-image/job-{i}/output.png" for i in range(501))
        self._create_gallery_files(f"output/album/{i}.wav" for i in range(101))
        key = "output/album/selected.wav"
        self._create_gallery_files([key])
        (self.root / key).with_suffix(".json").write_text('{"prompt":"ocean"}')
        gallery = self._gallery_with_favorites([key])
        with (
            patch.object(aikimi_gallery, "MAX_SCAN_ENTRIES", 1),
            patch.object(aikimi_gallery.os, "scandir", wraps=aikimi_gallery.os.scandir) as scan,
        ):
            result = gallery.list_items(favorites=True, query="ocean")
        self.assertEqual([item["id"] for item in result["items"]], [key])
        self.assertEqual(result["total"], 1)
        self.assertFalse(result["truncated"])
        scan.assert_not_called()

    def test_gallery_favorites_match_filtered_full_listing(self):
        favorites = [
            "output/moss-image/job/output.png",
            "outputs/album/sea.wav",
            "outputs/album/wind.wav",
            "outputs/album/Strasse.wav",
            "outputs/album/Straße.mp3",
            "outputs/minimax_h3/p_h3_images/job/image.png",
            "outputs/minimax_h3/imported_clip.mp4",
            "outputs/yue2/audio.flac",
        ]
        self._create_gallery_files([*favorites, "outputs/album/other.wav"])
        (self.root / "outputs/album/project.json").write_text('{"prompt":"Ocean"}')
        (self.root / "outputs/album/wind.json").write_text('{"prompt":"breeze"}')
        (self.root / "outputs/album/Straße.json").write_text('{"prompt":"harbor"}')
        gallery = self._gallery_with_favorites(favorites)
        for filters in (
            {},
            {"query": "OCEAN"},
            {"query": "wind.wav breeze"},
            {"query": "harbor"},
            {"studio": "forge"},
            {"studio": "minimax_h3_image", "media": "image"},
            {"studio": "minimax_h3", "media": "video"},
            {"media": "audio", "order": "oldest"},
            {"order": "oldest", "offset": 2, "limit": 2},
            {"order": "newest", "offset": 1, "limit": 3},
        ):
            with self.subTest(filters=filters):
                offset, limit = filters.get("offset", 0), filters.get("limit", 40)
                full = gallery.list_items(**{k: v for k, v in filters.items() if k not in {"offset", "limit"}})
                items = [item for item in full["items"] if item["favorite"]]
                self.assertTrue(items)
                expected = {"items": items[offset : offset + limit], "total": len(items), "truncated": False}
                self.assertEqual(gallery.list_items(favorites=True, **filters), expected)

    def test_gallery_favorites_skip_links_missing_files_and_case_aliases(self):
        from tools.tests.test_stage3 import WorkspaceTests

        good = "outputs/Album/Song.wav"
        deleted = "outputs/Album/deleted.wav"
        self._create_gallery_files([good, deleted, "private/track.wav"])
        WorkspaceTests._link_directory(self.root / "private", self.root / "outputs/linked")
        (self.root / "outputs/Album/directory.wav").mkdir()
        gallery = self._gallery_with_favorites(
            [
                good,
                deleted,
                "outputs/Album/directory.wav",
                "outputs/linked/track.wav",
                "outputs/album/Song.wav",
                "outputs/Album/song.wav",
            ]
        )
        (self.root / deleted).unlink()
        result = gallery.list_items(favorites=True)
        self.assertEqual(result["total"], 1)
        self.assertEqual([item["id"] for item in result["items"]], [good])
        with self.assertRaisesRegex(ValueError, "リンク"):
            gallery.favorite(good, False)
        with self.assertRaisesRegex(ValueError, "リンク"):
            gallery.quarantine(good)
        self.assertTrue((self.root / good).is_file())

    def test_gallery_favorites_filter_before_validation_and_scan_budget(self):
        from modules_forge import aikimi_gallery

        excluded = ["output/album/a.wav", "output/moss-image/job/output.png"]
        images = ["outputs/a.png", "outputs/album/b.png", "outputs/z.png"]
        self._create_gallery_files(excluded + images)
        gallery = self._gallery_with_favorites(excluded + images[::-1])
        with (
            patch.object(aikimi_gallery, "MAX_SCAN_ENTRIES", 2),
            patch.object(aikimi_gallery, "managed_path", wraps=aikimi_gallery.managed_path) as validate,
        ):
            result = gallery.list_items(favorites=True, studio="forge", media="image")
        self.assertTrue(result["truncated"])
        self.assertEqual(result["total"], 2)
        self.assertCountEqual([item["id"] for item in result["items"]], images[:2])
        self.assertCountEqual(
            [call.args[1] for call in validate.call_args_list],
            [gallery.favorites_path.relative_to(self.root).as_posix(), "outputs", "outputs/album", *images[:2]],
        )

    def test_gallery_favorites_probe_shared_sidecars_once_per_parent(self):
        from modules_forge import aikimi_gallery
        from modules_forge.workspace_store import write_json

        keys = [f"outputs/{album}/{i}.wav" for album in ("east", "west") for i in range(3)]
        self._create_gallery_files(keys)
        gallery = self._gallery_with_favorites(keys)
        for album in ("east", "west"):
            write_json(self.root / "outputs" / album / "project.json", {"prompt": album})
        with patch.object(Path, "is_file", autospec=True, side_effect=Path.is_file) as probe:
            result = gallery.list_items(favorites=True, query="east")
        self.assertEqual(result["total"], 3)
        checked = [call.args[0] for call in probe.call_args_list if call.kwargs.get("follow_symlinks") is False]
        for album in ("east", "west"):
            for name in aikimi_gallery._SHARED_SIDECARS:
                self.assertEqual(checked.count(self.root / "outputs" / album / name), 1)

    def test_gallery_favorites_revalidate_media_and_metadata_after_search(self):
        keys = ["outputs/first.wav", "outputs/second.wav"]
        self._create_gallery_files(keys)
        gallery = self._gallery_with_favorites(keys)
        project = self.root / "outputs/project.json"
        project.write_text('{"prompt":"old"}')
        scan = gallery._scan_favorites

        def replace_after_scan(*args):
            yield from scan(*args)
            (self.root / keys[0]).unlink()
            project.write_text('{"prompt":"updated"}')

        with patch.object(gallery, "_scan_favorites", replace_after_scan):
            result = gallery.list_items(favorites=True, query="old")
        self.assertEqual(result["total"], 2)
        (item,) = result["items"]
        self.assertEqual(item["id"], keys[1])
        self.assertEqual(item["metadata"]["prompt"], "updated")

    def test_gallery_scan_budget_is_scoped_to_the_selected_studio(self):
        from modules_forge import aikimi_gallery

        self._create_gallery_files(f"outputs/moss-image/{index}.json" for index in range(13))
        expected = {
            "flux3": ["output/flux3-klein/job/output.png"],
            "minimax_h3": ["output/minimax_h3/minimax_h3_clip.mp4"],
            "minimax_h3_image": ["output/minimax_h3/images/image.png"],
            "forge": ["outputs/file.png", "output/file.png", "output/custom/flux3-klein/output.png"],
        }
        for paths in expected.values():
            self._create_gallery_files(paths)
        gallery = aikimi_gallery.Gallery(self.root)
        with patch.object(aikimi_gallery, "MAX_SCAN_ENTRIES", 12):
            self.assertTrue(gallery.list_items()["truncated"])
            self.assertTrue(gallery.list_items(studio="moss_image")["truncated"])
            for studio, paths in expected.items():
                with self.subTest(studio=studio):
                    result = gallery.list_items(studio=studio)
                    self.assertFalse(result["truncated"])
                    self.assertCountEqual([item["id"] for item in result["items"]], paths)

    def test_h3_image_studio_filter(self):
        from modules_forge import aikimi_gallery

        folders = (
            "p-h3-image",
            "minimax-h3-image",
            "minimax_h3/images",
            "minimax_h3/p_h3_images",
            "minimax_h3/official_h3_images",
        )
        bases = ("output", "outputs")
        images = [f"{base}/{folder}/image.png" for base in bases for folder in folders]
        videos = [f"{base}/minimax_h3/minimax_h3_clip.mp4" for base in bases]
        self._create_gallery_files(images + videos)
        gallery = aikimi_gallery.Gallery(self.root)
        for studio, paths in (("minimax_h3_image", images), ("minimax_h3", videos)):
            with self.subTest(studio=studio):
                with patch.object(aikimi_gallery.os, "scandir", wraps=aikimi_gallery.os.scandir) as scan:
                    result = gallery.list_items(studio=studio)
                self.assertCountEqual([item["id"] for item in result["items"]], paths)
                scanned = [call.args[0] for call in scan.call_args_list]
                self.assertCountEqual(scanned, [(self.root / path).parent for path in paths])

    def test_gallery_rejects_linked_studio_scan_roots(self):
        from modules_forge.aikimi_gallery import Gallery
        from tools.tests.test_stage3 import WorkspaceTests

        other = self.root / "other"
        other.mkdir()
        (other / "image.png").touch()
        (self.root / "outputs/minimax_h3").mkdir()
        for folder in ("outputs/p-h3-image", "outputs/minimax_h3/images"):
            WorkspaceTests._link_directory(other, self.root / folder)
        (self.root / "outputs/minimax-h3-image").touch()
        self.assertEqual(Gallery(self.root).list_items(studio="minimax_h3_image")["total"], 0)

    def test_gallery_studio_scan_matches_filtering_the_full_listing(self):
        from modules_forge.aikimi_gallery import STUDIOS, Gallery

        paths = (
            "output/FLUX3-KLEIN/output.png",
            "output/minimax_h3/IMAGES/image.png",
            "output/moss-image/job/output.png",
            "output/qwen-image-2.1/output-preserved.png",
            "output/irodori/audio.wav",
            "outputs/flux3-klein/output.png",
            "outputs/minimax_h3/images/image.png",
            "outputs/minimax_h3/imported_clip.mp4",
            "outputs/ming-image/job/output.png",
            "outputs/yue2/audio.flac",
        )
        self._create_gallery_files(paths)
        gallery = Gallery(self.root)
        full = gallery.list_items()
        self.assertFalse(full["truncated"])
        for studio in sorted({"forge", *STUDIOS.values()}):
            with self.subTest(studio=studio):
                items = [item for item in full["items"] if item["studio"] == studio]
                self.assertTrue(items)
                expected = {"items": items, "total": len(items), "truncated": False}
                self.assertEqual(gallery.list_items(studio=studio), expected)

    def test_studio_data_directory(self):
        from modules_forge import aikimi_gallery
        from modules_forge.flux3_klein import service as flux
        from modules_forge.irodori import service as irodori
        from modules_forge.moss_image import service as moss

        with patch("modules.paths_internal.data_path", str(self.root)):
            for module, owner in ((flux, "flux3"), (irodori, "irodori"), (moss, "moss_image")):
                with self.subTest(studio=owner):
                    path = module.Service().outputs
                    self.assertTrue(path.is_relative_to(self.root / "outputs"))
                    path.mkdir()
                    (path / ("audio.wav" if owner == "irodori" else "output.png")).touch()
                    self.assertEqual(aikimi_gallery.Gallery(self.root).list_items(studio=owner)["total"], 1)

    def test_relative_data_directory_keeps_absolute_worker_output_paths(self):
        import os

        from modules_forge.flux3_klein import service as flux
        from modules_forge.flux3_klein.history import History
        from modules_forge.irodori import service as irodori
        from modules_forge.moss_image import service as moss

        with (
            tempfile.TemporaryDirectory(dir=ROOT) as directory,
            patch("modules.paths_internal.data_path", os.path.relpath(directory)),
        ):
            for module in (flux, irodori, moss):
                path = module.Service().outputs
                self.assertTrue(path.is_relative_to(Path(directory).resolve() / "outputs"))
            self.assertEqual(History().root, flux.Service().outputs)

    def test_bounded_scan_and_pagination(self):
        from modules_forge import aikimi_gallery as gallery

        for i in range(100):
            (self.root / f"outputs/{i}.wav").touch()
        instance = gallery.Gallery(self.root)
        with (
            patch.object(gallery, "MAX_SCAN_ENTRIES", 24, create=True),
            patch.object(instance, "_metadata", return_value={}) as read,
        ):
            first = instance.list_items(limit=5)
            second = instance.list_items(offset=5, limit=5)
            self.assertTrue(first["truncated"])
            self.assertEqual(first["total"], 24)
            self.assertEqual(read.call_count, 10)
            self.assertEqual(len({v["id"] for v in first["items"] + second["items"]}), 10)
            read.reset_mock()
            instance.list_items(query="absent")
            self.assertLessEqual(read.call_count, 24)

    def test_gallery_searches_filename_and_cached_sidecars_together(self):
        from modules_forge import aikimi_gallery

        image = self.root / "outputs/sea.wav"
        image.touch()
        sidecar = image.with_suffix(".json")
        sidecar.write_text('{"prompt":"sky"}')
        gallery = aikimi_gallery.Gallery(self.root)
        with patch.object(aikimi_gallery, "read_json", wraps=aikimi_gallery.read_json) as read:
            for _ in range(2):
                self.assertEqual(gallery.list_items(query="sea.wav sky")["total"], 1)
            self.assertEqual(sum(call.args[0] == sidecar for call in read.call_args_list), 1)
            sidecar.write_text('{"prompt":"sunrise"}')
            self.assertEqual(gallery.list_items(query="sky")["total"], 0)
            self.assertEqual(gallery.list_items(query="sunrise")["total"], 1)

    def test_moss_slg_label(self):
        from tools.tests.test_moss_image_ui import UITests

        module = UITests().load_screen()
        blocks = module.on_ui_tabs()[0][0]
        self.addCleanup(blocks.close)
        skip = next(c for c in blocks.blocks.values() if c.elem_id == "moss-image-skip-layer")
        for cfg in (1, 3):
            self.assertTrue(module.cfg_controls(cfg)[1]["label"].startswith(skip.label))

    def test_single_cpu_updates(self):
        from modules import ui_extensions as ext

        for cores in (1, None):
            with (
                self.subTest(cores=cores),
                patch.object(ext.os, "cpu_count", return_value=cores),
                patch.object(ext.shared, "state", Mock()),
                patch.object(ext, "extension_table", return_value=""),
                patch.object(ext.extensions, "extensions", []),
            ):
                self.assertEqual(ext.check_updates("", "[]"), ("", ""))

    def test_sparse_ranges_validated_before_expansion(self):
        mod = load("extensions-builtin/sd_forge_sparse/scripts/sparse.py")
        parse = mod.SparseAttentionForForge._parse_block_list
        self.assertEqual(parse("0, 1-3"), {0, 1, 2, 3})
        for invalid in ("1-99999999", "0-256,0-256", "3-1", "1,x", "-1", "256,257", ",".join(["0"] * 300)):
            with (
                self.subTest(invalid=invalid),
                patch.object(mod, "range", side_effect=AssertionError("expanded"), create=True),
                self.assertRaises(ValueError),
            ):
                parse(invalid)

    def test_euler_four_model_evaluations(self):
        import torch

        from modules_forge.packages.k_diffusion.sampling import sample_euler

        with patch.dict(sys.modules, networks=SimpleNamespace(available_network_aliases={})):
            mod = load("extensions-builtin/sd_forge_lora_schedule/scripts/control.py")
        wrapper = mod.OnlineLoRAPatch("w", [0.25, None], name="a")
        unet = SimpleNamespace(weight_wrapper_patches={"w": [wrapper]})
        fake = SimpleNamespace(sd_model=SimpleNamespace(forge_objects=SimpleNamespace(unet=unet)))
        mod.LoRAControl.mapping["a"] = [(0, 0), (1, 1)]
        self.addCleanup(mod.LoRAControl.restore)
        denoiser = SimpleNamespace(step=0, total_steps=4)
        params = SimpleNamespace(sampling_step=0, total_sampling_steps=4, denoiser=denoiser)
        weights = []

        def evaluate(x, sigma):
            mod.LoRAControl.adjust_lora(params)
            weights.append(wrapper.patch[0][0])
            denoiser.step += 1
            return x

        with patch.object(mod, "shared", fake):
            sample_euler(
                evaluate,
                torch.ones(1, 1),
                torch.arange(4, -1, -1),
                disable=True,
                callback=lambda d: setattr(params, "sampling_step", d["i"]),
            )
        self.assertEqual(weights, [0, 1 / 3, 2 / 3, 1])

    def test_spectrum_uses_sampler_pass_steps(self):
        extension = ROOT / "extensions-builtin/sd_forge_spectrum"
        with (
            patch.object(sys, "path", [str(extension), *sys.path]),
            patch.dict(sys.modules, {"modules.infotext_utils": SimpleNamespace(PasteField=Mock())}),
        ):
            mod = load("extensions-builtin/sd_forge_spectrum/scripts/spectrum.py")
        p = Mock(steps=20, txt2img_upscale=False, extra_generation_params={})
        with patch.object(mod.SpectrumNode, "patch") as apply:
            for p.is_hr_pass, p.hr_second_pass_steps, expected in ((False, 8, 20), (True, 8, 8), (True, 0, 20)):
                with self.subTest(hires=p.is_hr_pass, steps=p.hr_second_pass_steps):
                    mod.SpectrumForForge().process_before_every_sampling(p, True, *range(7))
                    self.assertEqual(apply.call_args.args[1], expected)
