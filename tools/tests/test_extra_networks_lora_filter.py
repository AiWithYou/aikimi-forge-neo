from __future__ import annotations

import ast
import html
import json
import os
import re
import shutil
import subprocess
import threading
import unittest
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

ROOT = Path(__file__).resolve().parents[2]
EXTRA_NETWORKS_JS = ROOT / "javascript" / "extraNetworks.js"
LORA_PAGE_PY = ROOT / "extensions-builtin" / "sd_forge_lora" / "ui_extra_networks_lora.py"
EXTRA_NETWORKS_PY = ROOT / "modules" / "ui_extra_networks.py"


def load_definitions(path, names, **namespace):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    definitions = [
        node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names
    ]
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), namespace)  # noqa: S102
    return SimpleNamespace(**namespace)


def load_extra_networks(pages, **namespace):
    # Exercise the real renderers and registered callbacks without importing the model runtime.
    buttons = {}
    gr = MagicMock()
    gr.HTML.side_effect = lambda value, elem_id: elem_id
    gr.Button.side_effect = lambda label, elem_id, **kwargs: buttons.setdefault(elem_id, Mock())
    names = {
        "ExtraNetworksUi", "create_ui", "ExtraNetworksPage", "ExtraNetworksItem", "get_tree", "quote_js", "get_single_card"
    }
    namespace.update(
        gr=gr, extra_pages=pages, pages_in_preferred_order=list, os=os, html=html, json=json, dataclass=dataclass
    )
    return load_definitions(EXTRA_NETWORKS_PY, names, buttons=buttons, Path=Path, **namespace)


class ExtraNetworksPageTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        model = self.root / "portraits" / "sample.safetensors"
        model.parent.mkdir()
        model.touch()
        self.item = dict(
            name="sample", filename=str(model), prompt="''", shorthash="abc", local_preview="", user_metadata={}
        )
        self.opts = SimpleNamespace(
            samples_format="png",
            extra_networks_tree_view_style="Tree",
            extra_networks_tree_view_default_enabled=True,
            extra_networks_tree_view_default_width=180,
            extra_networks_card_order="Ascending",
            extra_networks_card_order_field="Path",
            extra_networks_dir_button_function=False,
            extra_networks_show_hidden_directories=True,
            extra_networks_hidden_models="Always",
            extra_networks_card_height=0,
            extra_networks_card_width=0,
            extra_networks_card_text_scale=1,
            extra_networks_card_show_desc=True,
            extra_networks_card_description_is_html=False,
        )
        util = load_definitions(
            ROOT / "modules/util.py", {"MassFileLister", "MassFileListerCachedDir", "natural_sort_key"}, os=os, re=re
        )
        shared = SimpleNamespace(
            opts=self.opts,
            cmd_opts=SimpleNamespace(ckpt_dirs=[]),
            natural_sort_key=util.natural_sort_key,
            html=lambda name: (ROOT / "html" / name).read_text(encoding="utf-8"),
        )
        extra_networks = load_definitions(ROOT / "modules/extra_networks.py", {"get_user_metadata"}, os=os, json=json)
        self.module = load_extra_networks(
            [], shared=shared, util=util, urllib=urllib, extra_networks=extra_networks, allowed_preview_extensions=lambda: ("png",), errors=Mock()
        )
        self.page = self.module.ExtraNetworksPage("LoRA")
        self.page.allowed_directories_for_previews = lambda: [str(self.root)]
        self.page.list_items = Mock(return_value=[self.item])

    def publish_checkpoints(self, *entries):
        self.sd_models.checkpoints_list = {item.title: item for item in entries}
        aliases = self.sd_models.checkpoints_list.copy()
        for item in entries:
            aliases[item._abspath] = aliases[item._path_key] = item
        self.sd_models.checkpoint_aliases = aliases

    def checkpoint_page(self, *models):
        checkpoints = {}
        for model in models:
            model.parent.mkdir(parents=True, exist_ok=True)
            model.touch()
            short = "def" if f"{model.name} [abc]" in checkpoints else "abc"
            title = f"{model.name} [{short}]"
            checkpoints[title] = SimpleNamespace(
                title=title,
                name_for_extra=model.stem,
                filename=str(model),
                _abspath=str(model),
                _path_key=os.path.normcase(str(model)),
                sha256=short + "123",
                shorthash=short,
                metadata={},
            )
        metadata = load_definitions(
            ROOT / "modules/ui_extra_networks_checkpoints_user_metadata.py",
            {"metadata_version", "read_checkpoint_metadata"},
            os=os, json=json, gr=SimpleNamespace(Error=ValueError), _save_lock=threading.RLock(),
        )
        module = load_definitions(
            ROOT / "modules/ui_extra_networks_checkpoints.py",
            {"ExtraNetworksPageCheckpoints"},
            checkpoint_metadata=metadata,
            sd_models=SimpleNamespace(model_path=str(self.root), _checkpoint_lock=threading.Lock()),
            ui_extra_networks=self.module,
            shared=self.module.shared,
            os=os,
            html=html,
        )
        page = module.ExtraNetworksPageCheckpoints()
        self.sd_models = module.sd_models
        self.publish_checkpoints(*checkpoints.values())
        self.module.extra_pages.append(page)
        return page

    def test_checkpoint_listing_keeps_the_pending_card_across_a_rehash(self):
        first, second = self.root / "one.ckpt", self.root / "two.ckpt"
        page = self.checkpoint_page(first, second)
        create = page.create_item
        calls = []

        def extension(name, index=None, enable_filter=True, possible_directories=None):
            calls.append(name)
            return create(name, index, enable_filter, possible_directories)

        page.create_item = extension
        cards = page.list_items()
        self.assertEqual(next(cards)["filename"], str(first))
        old_title = "two.ckpt [abc]"
        info = self.sd_models.checkpoints_list[old_title]
        info.title, info.shorthash, info.sha256 = "two.ckpt [def]", "def", "def456"
        self.publish_checkpoints(*self.sd_models.checkpoints_list.values())
        remaining = list(cards)
        self.assertEqual([card["filename"] for card in remaining], [str(second)])
        self.assertEqual(remaining[0]["shorthash"], "def")
        self.assertIn(html.escape(self.module.quote_js(str(second))), remaining[0]["onclick"])
        self.assertEqual(calls, ["one.ckpt [abc]", info.title])
        self.assertIsNone(create(old_title))
        self.assertEqual(create(info.title, enable_filter=False)["filename"], str(second))

    def test_checkpoint_listing_retries_when_a_rehash_retires_the_requested_title(self):
        model = self.root / "changed.ckpt"
        page = self.checkpoint_page(model)
        create = page.create_item
        info = self.sd_models.checkpoint_aliases[str(model)]

        def rehash(*args, **kwargs):
            info.title, info.shorthash, info.sha256 = "changed.ckpt [def]", "def", "def456"
            self.publish_checkpoints(info)
            return create(*args, **kwargs)

        with patch.object(page, "create_item", side_effect=rehash) as hook:
            self.assertEqual([card["shorthash"] for card in page.list_items()], ["def"])
            self.assertEqual(hook.call_count, 2)

        with patch.object(page, "create_item", return_value=None) as hide:
            self.assertEqual(list(page.list_items()), [])
            hide.assert_called_once()

    def test_checkpoint_listing_omits_a_deleted_namesake_on_refresh(self):
        first = self.root / "one" / "model.ckpt"
        second = self.root / "two" / "model.ckpt"
        page = self.checkpoint_page(first, second)
        cards = page.list_items()
        kept = next(cards)
        self.assertEqual(kept["filename"], str(first))
        second.unlink()
        self.publish_checkpoints(self.sd_models.checkpoint_aliases[str(first)])
        self.assertEqual(list(cards), [])
        self.assertEqual(kept["_checkpoint_lookup_name"], str(first))
        self.assertIn(html.escape(self.module.quote_js(str(first))), kept["onclick"])

    def test_checkpoint_listing_revalidates_an_item_after_the_extension_returns(self):
        model = self.root / "changed.ckpt"
        page = self.checkpoint_page(model)
        create = page.create_item
        original = self.sd_models.checkpoint_aliases[str(model)]
        replacement = SimpleNamespace(**(vars(original) | {"metadata": {"kind": "new"}}))

        def replace(*args, **kwargs):
            item = create(*args, **kwargs)
            self.publish_checkpoints(replacement)
            return item

        with patch.object(page, "create_item", replace):
            self.assertEqual(next(page.list_items())["metadata"], replacement.metadata)

        def remove(*args, **kwargs):
            item = create(*args, **kwargs)
            self.publish_checkpoints()
            return item

        with patch.object(page, "create_item", remove):
            self.assertEqual(list(page.list_items()), [])

    def test_checkpoint_listing_accepts_an_equivalent_refresh_during_preview(self):
        model = self.root / "kept.ckpt"
        page = self.checkpoint_page(model)
        create = page.create_item

        def refresh(*args, **kwargs):
            item = create(*args, **kwargs)
            live = self.sd_models.checkpoint_aliases[str(model)]
            self.publish_checkpoints(SimpleNamespace(**vars(live)))
            return item

        with patch.object(page, "create_item", side_effect=refresh) as hook:
            self.assertEqual([item["filename"] for item in page.list_items()], [str(model)])
            hook.assert_called_once()

    def test_checkpoint_listing_rejects_a_transient_namesake(self):
        model = self.root / "model.ckpt"
        other = self.root / "other" / model.name
        other.parent.mkdir()
        other.touch()
        page = self.checkpoint_page(model)
        create = page.create_item
        original = self.sd_models.checkpoint_aliases[str(model)]
        alternative = SimpleNamespace(**(vars(original) | {
            "filename": str(other), "_abspath": str(other), "_path_key": os.path.normcase(str(other)),
        }))

        def switch(*args, **kwargs):
            self.publish_checkpoints(alternative)
            item = create(*args, **kwargs)
            self.publish_checkpoints(original)
            return item

        with patch.object(page, "create_item", side_effect=switch):
            self.assertEqual(list(page.list_items()), [])

    def test_checkpoint_listing_reuses_metadata_and_preview_directories(self):
        names = ("custom", "legacy", "text", "plain")
        models = [self.root / "portraits" / f"{name}.safetensors" for name in names]
        page = self.checkpoint_page(*models)
        metadata = {"description": "A & B", "vae_te": ["a.vae", "b.te"], "sd_version_str": "sdxl"}
        models[0].with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
        models[1].with_suffix(".json").write_text('{"vae": "old.vae"}', encoding="utf-8")
        models[2].with_suffix(".txt").write_text("Plain text", encoding="utf-8")
        extra = self.module.extra_networks
        for style in ("Tree", "Dirs"):
            with self.subTest(style=style):
                self.opts.extra_networks_tree_view_style = style
                with (
                    patch.object(extra, "get_user_metadata", wraps=extra.get_user_metadata) as read,
                    patch("builtins.open", wraps=open) as opened,
                    patch.object(
                        page, "allowed_directories_for_previews", wraps=page.allowed_directories_for_previews
                    ) as dirs,
                ):
                    pane = page.create_html("txt2img")
                self.assertEqual(read.call_args_list, [call(str(model), lister=page.lister) for model in models])
                self.assertEqual(
                    [c.args[0] for c in opened.call_args_list if c.args[0].endswith(".json")],
                    [str(model.with_suffix(".json")) for model in models[:2]],
                )
                self.assertEqual(dirs.call_count, 3)
                self.assertEqual(page.items["custom"]["vae"], metadata["vae_te"])
                self.assertEqual(page.items["legacy"]["vae"], ["old.vae"])
                self.assertEqual(page.items["plain"]["user_metadata"], {})
                self.assertIn('data-sort-SDversion="sdxl"', pane)
                self.assertIn('<span class="description">A &amp; B</span>', pane)
                self.assertIn('<span class="description">Plain text</span>', pane)
                for model in models:
                    item = page.items[model.stem]
                    modules = '["a.vae", "b.te"]' if model == models[0] else "null"
                    onclick = html.escape(f"return selectCheckpoint({self.module.quote_js(str(model))}, {modules})")
                    self.assertEqual(pane.count(onclick), 2 if style == "Tree" else 1)
                    self.assertIn(page.create_item_html("txt2img", item, page.card_tpl), pane)
                    if style == "Tree":
                        path = os.path.relpath(model, self.root.parent)
                        self.assertIn(page.create_tree_file_item_html("txt2img", path, item), pane)

    def test_single_card_uses_the_listed_path_if_the_display_name_is_an_ambiguous_alias(self):
        target = self.root / "base [deadbeef].ckpt"
        page = self.checkpoint_page(self.root / "base.ckpt", target)
        self.sd_models.checkpoint_aliases[target.stem] = None
        page.create_html("txt2img")
        response = self.module.get_single_card(page.name, "txt2img", target.stem)
        self.assertEqual(page.items[target.stem]["filename"], str(target))
        self.assertIn(html.escape(self.module.quote_js(str(target))), json.loads(response.body)["html"])

    def test_single_card_keeps_the_displayed_namesake_and_sort_order_with_one_json_read(self):
        first, second = (self.root / folder / "same.ckpt" for folder in ("a", "b"))
        page = self.checkpoint_page(first, second)
        self.sd_models.checkpoint_aliases["same"] = None
        page.create_html("txt2img")
        second.with_suffix(".json").write_text('{"description":"new"}', encoding="utf-8")
        with patch("json.load", wraps=json.load) as read, patch.object(page, "list_items") as scan:
            response = self.module.get_single_card(page.name, "img2img", "same")
        scan.assert_not_called()
        self.assertEqual(read.call_count, 1)
        card = json.loads(response.body)["html"]
        self.assertIn('data-sort-default="1"', card)
        self.assertIn('<span class="description">new</span>', card)
        self.assertEqual(page.items["same"]["filename"], str(second))

    def test_failed_single_card_does_not_replace_the_listed_item(self):
        model = self.root / "sample.ckpt"
        page = self.checkpoint_page(model)
        page.create_html("txt2img")
        listed = page.items[model.stem]
        for failure in (None, OSError("unavailable"), dict(listed, filename="another.ckpt")):
            page.items[model.stem] = listed
            with self.subTest(failure=failure), patch.object(page, "create_item", Mock(side_effect=[failure])):
                response = self.module.get_single_card(page.name, "txt2img", model.stem)
                self.assertIs(page.items[model.stem], listed)
                self.assertFalse(json.loads(response.body).get("html"))
        model.with_suffix(".json").write_text("{", encoding="utf-8")
        response = self.module.get_single_card(page.name, "txt2img", model.stem)
        self.assertFalse(json.loads(response.body).get("html"))
        self.assertIs(page.items[model.stem], listed)

    def test_single_card_does_not_publish_after_a_change_during_rendering(self):
        model = self.root / "sample.ckpt"
        page = self.checkpoint_page(model)
        sidecar = model.with_suffix(".json")
        original = self.sd_models.checkpoint_aliases[str(model)]

        def rewrite():
            stamp = model.stat()
            model.write_bytes(b"BBBB")
            os.utime(model, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))

        for change in (
            lambda: sidecar.write_text('{"notes":"saved"}', encoding="utf-8"),
            lambda: page.items[model.stem].update(_checkpoint_edit=object()),
            lambda: setattr(page, "items", page.items.copy()),
            self.publish_checkpoints,
            rewrite,
            model.unlink,
        ):
            self.publish_checkpoints(original)
            model.write_bytes(b"AAAA")
            sidecar.write_text('{"notes":"old"}', encoding="utf-8")
            page.create_html("txt2img")
            listed = page.items[model.stem]

            def update(*args, change=change, **kwargs):
                change()
                return "stale"

            with self.subTest(change=change), patch.object(page, "create_item_html", side_effect=update) as render:
                response = self.module.get_single_card(page.name, "txt2img", model.stem)
                render.assert_called_once()
                self.assertIs(page.items[model.stem], listed)
                self.assertFalse(json.loads(response.body).get("html"))

    def test_single_card_reloads_metadata_after_an_extension_returns_a_cached_card(self):
        model = self.root / "sample.ckpt"
        page = self.checkpoint_page(model)
        sidecar = model.with_suffix(".json")
        sidecar.write_text('{"description":"old","vae":"old.vae","sd_version_str":"old"}', encoding="utf-8")
        page.create_html("txt2img")
        cached = page.items[model.stem]

        def extension(*args, **kwargs):
            sidecar.write_text('{"description":"latest"}', encoding="utf-8")
            return cached

        with patch.object(page, "create_item", extension):
            response = self.module.get_single_card(page.name, "txt2img", model.stem)
        self.assertIn('<span class="description">latest</span>', json.loads(response.body)["html"])
        self.assertNotIn("vae", page.items[model.stem])
        self.assertNotIn("sd_version_str", page.items[model.stem])
        self.assertEqual(cached["description"], "old")
        sidecar.unlink()
        with patch.object(page, "create_item", return_value=cached):
            response = self.module.get_single_card(page.name, "txt2img", model.stem)
        self.assertNotIn('<span class="description">old</span>', json.loads(response.body)["html"])

    def test_single_card_rechecks_files_after_waiting_for_either_publication_lock(self):
        model = self.root / "sample.ckpt"
        page = self.checkpoint_page(model)
        metadata = page._refresh_checkpoint_card.__globals__["checkpoint_metadata"]
        sidecar = model.with_suffix(".json")
        for owner, key in ((metadata, "_save_lock"), (self.sd_models, "_checkpoint_lock")):
            sidecar.write_text('{"description":"old"}', encoding="utf-8")
            page.create_html("txt2img")
            row = page.items[model.stem]
            busy = MagicMock()
            busy.acquire.side_effect = [False, True]

            def rewrite():
                stamp = sidecar.stat()
                sidecar.write_text('{"description":"new"}', encoding="utf-8")
                os.utime(sidecar, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))

            def render(*args, busy=busy, **kwargs):
                busy.__enter__.side_effect = rewrite
                return "old"

            with self.subTest(key=key), patch.object(owner, key, busy), patch.object(page, "create_item_html", render):
                response = self.module.get_single_card(page.name, "txt2img", model.stem)
                self.assertFalse(json.loads(response.body).get("html"))
                self.assertIs(page.items[model.stem], row)
            self.assertIn("new", self.module.get_single_card(page.name, "txt2img", model.stem).body.decode())

    def test_discarded_single_card_cannot_hide_a_new_preview_in_the_directory_cache(self):
        model = self.root / "sample.ckpt"
        preview = model.with_suffix(".png")
        page = self.checkpoint_page(model)
        page.create_html("txt2img")
        page.lister.reset()
        directory = self.module.util.MassFileListerCachedDir
        scan = directory.__init__

        def save_after_scan(cache, path):
            scan(cache, path)
            if not preview.exists():
                preview.touch()
                page.items[model.stem]["_checkpoint_edit"] = object()
                page.lister.update_file_entry(str(preview))
                page.find_preview(str(model.with_suffix("")))

        with patch.object(directory, "__init__", save_after_scan):
            stale = self.module.get_single_card(page.name, "txt2img", model.stem)
        self.assertFalse(json.loads(stale.body).get("html"))
        fresh = self.module.get_single_card(page.name, "img2img", model.stem)
        self.assertIn("sample.png", json.loads(fresh.body)["html"])

    def test_later_single_card_can_publish_even_if_the_older_render_finishes_first(self):
        model = self.root / "sample.ckpt"
        page = self.checkpoint_page(model)
        page.create_html("txt2img")
        first_ready, second_ready = threading.Event(), threading.Event()

        def render(tab, *args, **kwargs):
            if tab == "txt2img":
                first_ready.set()
                self.assertTrue(second_ready.wait(10))
            else:
                second_ready.set()
                first.result(10)
            return tab

        with patch.object(page, "create_item_html", render), ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(self.module.get_single_card, page.name, "txt2img", model.stem)
            self.assertTrue(first_ready.wait(10))
            second = self.module.get_single_card(page.name, "img2img", model.stem)
            self.assertFalse(json.loads(first.result(10).body).get("html"))
            self.assertEqual(json.loads(second.body), {"html": "img2img"})

    def test_single_checkpoint_card_refreshes_modules_and_description_using_lookup_name(self):
        model = self.root / "sample.safetensors"
        page = self.checkpoint_page(model)
        name = "sample.safetensors [abc]"
        sidecar = model.with_suffix(".json")
        sidecar.write_text('{"vae_te": ["old.vae"], "description": "old"}', encoding="utf-8")
        page.create_html("txt2img")
        sidecar.write_text('{"vae_te": ["new.vae"], "description": "new"}', encoding="utf-8")
        with patch("json.load", wraps=json.load) as read:
            response = self.module.get_single_card(page.name, "txt2img", name)
        read.assert_called_once()
        card = json.loads(response.body)["html"]
        path_arg = self.module.quote_js(str(model))
        self.assertIn(html.escape(f'return selectCheckpoint({path_arg}, ["new.vae"])'), card)
        self.assertIn('<span class="description">new</span>', card)

        # The uncached re-read must also update a previously created item.
        sidecar.write_text('{"vae_te": [], "description": "cleared"}', encoding="utf-8")
        self.assertEqual(list(page.items), [model.stem])
        item = page.items[model.stem]
        page.read_user_metadata(item, use_cache=False)
        self.assertEqual(item["onclick"], html.escape(f"return selectCheckpoint({path_arg}, null)"))
        self.assertEqual(item["description"], "cleared")

    def test_item_renderers_reuse_an_explicitly_empty_directory_list(self):
        with patch.object(self.page, "allowed_directories_for_previews", return_value=[]) as dirs:
            self.page.create_item_html("txt2img", self.item, self.page.card_tpl, allowed_directories=[])
            self.page.create_tree_file_item_html("txt2img", "sample", self.item, allowed_directories=[])
            dirs.assert_not_called()
            self.page.create_item_html("txt2img", self.item)
            dirs.assert_called_once_with()

    def test_loading_pane_skips_directory_access(self):
        for page in (self.page, self.checkpoint_page(self.root / "model.safetensors")):
            with self.subTest(page=page.name):
                self.check_loading_pane(page)

    def check_loading_pane(self, page):
        prefix = f"txt2img_{page.extra_networks_tabname}"
        for style in ("Tree", "Dirs"):
            with self.subTest(style=style), ExitStack() as stack:
                self.opts.extra_networks_tree_view_style = style
                probes = {}
                for owner, names in (
                    (page, ("list_items", "allowed_directories_for_previews")),
                    (page, ("create_tree_view_html", "create_dirs_view_html")),
                    (os, ("walk", "scandir", "listdir")),
                    (os.path, ("isdir", "relpath")),
                ):
                    for name in names:
                        probes[name] = stack.enter_context(patch.object(owner, name, wraps=getattr(owner, name)))
                pane = page.create_html("txt2img", empty=True)
                self.assertEqual({name: fn.call_count for name, fn in probes.items() if fn.called}, {})
                self.assertIn("Loading...", pane)
                self.assertIn(f"id='{prefix}_pane'", pane)
                self.assertIn(f"id='{prefix}_cards'", pane)
                self.assertIn(f'id="{prefix}_controls"', pane)
                self.assertRegex(pane, rf"id='{prefix}_{style.lower()}'[^>]*>\s*</div>")
                if style == "Tree":
                    self.assertIn("resize-handle-row", pane)

    def assert_dir_buttons(self, *paths):
        """Only empty folders omit the trailing separator, even when hidden entries are filtered out."""
        expected = "".join(
            f"\n        <button class='lg secondary gradio-button custom-button{' search-all' if not path else ''}' "
            """onclick='extraNetworksSearchButton("txt2img", "lora", event)'>\n"""
            f"        {html.escape(path.replace('/', os.sep) or 'all')}\n        </button>\n        "
            for path in ("", *paths)
        )
        with (
            patch.object(os, "walk", wraps=os.walk) as walk,
            patch.object(os, "listdir", wraps=os.listdir) as listdir,
            patch.object(os.path, "isdir", wraps=os.path.isdir) as isdir,
        ):
            actual = self.page.create_dirs_view_html("txt2img")
        self.assertEqual(actual, expected)
        walk.assert_called_once_with(str(self.root), followlinks=True)
        listdir.assert_not_called()
        isdir.assert_not_called()

    def test_dirs_use_one_walk_for_all_button_and_hidden_directory_settings(self):
        (self.root / ".hidden" / "child").mkdir(parents=True)
        (self.root / "empty & more").mkdir()
        (self.root / "group10" / ".sub").mkdir(parents=True)
        (self.root / "group2").mkdir()
        (self.root / "group2" / ".note").touch()
        for prefix in ("", "/"):
            for hidden in (False, True):
                with self.subTest(prefix=prefix, hidden=hidden):
                    self.opts.extra_networks_dir_button_function = bool(prefix)
                    self.opts.extra_networks_show_hidden_directories = hidden
                    paths = ["empty & more", "group2/", "group10/", "portraits/"]
                    if hidden:
                        paths = [".hidden/", *paths, ".hidden/child", "group10/.sub"]
                    self.assert_dir_buttons(*(prefix + path for path in paths))

    def test_dirs_recheck_only_children_missing_from_walk(self):
        empty = self.root / "empty"
        empty.mkdir()
        partial = [(str(self.root), ["portraits", "gone", "empty"], []), (str(empty), [], [])]
        with (
            patch.object(os, "walk", return_value=partial),
            patch.object(os, "listdir", wraps=os.listdir) as listdir,
            patch.object(os.path, "isdir", wraps=os.path.isdir) as isdir,
        ):
            buttons = self.page.create_dirs_view_html("txt2img")
        self.assertIn("empty", buttons)
        self.assertIn(f"portraits{os.sep}", buttons)
        self.assertNotIn("gone", buttons)
        self.assertEqual(isdir.call_args_list, [call(str(self.root / name)) for name in ("gone", "portraits")])
        listdir.assert_called_once_with(str(self.root / "portraits"))

    def test_tree_only_computes_relative_paths_for_roots_and_retained_entries(self):
        empty = Path(self.enterContext(TemporaryDirectory())).resolve()
        portraits = self.root / "portraits"
        ignored = self.root / "ignored"
        ignored.mkdir()
        (ignored / "readme.txt").touch()
        (portraits / "sample.png").touch()
        roots = [str(self.root), str(empty)]
        item = self.module.ExtraNetworksItem(self.item)
        with (
            patch.object(os, "scandir", wraps=os.scandir) as scandir,
            patch.object(os, "listdir", wraps=os.listdir) as listdir,
            patch.object(os.path, "isdir", wraps=os.path.isdir) as isdir,
            patch.object(os.path, "relpath", wraps=os.path.relpath) as relpath,
        ):
            tree = self.module.get_tree(roots, {self.item["filename"]: item})
        folder = os.path.join(self.root.name, "portraits")
        model = os.path.join(folder, "sample.safetensors")
        self.assertEqual(tree, {self.root.name: {folder: {model: item}}, empty.name: {}})
        self.assertCountEqual(
            [c.args[0] for c in relpath.call_args_list], [*roots, str(portraits), self.item["filename"]]
        )
        self.assertEqual(isdir.call_args_list, [call(root) for root in roots])
        listdir.assert_not_called()
        self.assertCountEqual([c.args[0] for c in scandir.call_args_list], [*roots, str(portraits), str(ignored)])

    def test_tree_keeps_file_and_missing_roots(self):
        item = self.module.ExtraNetworksItem(self.item)
        for path in (Path(self.item["filename"]), self.root / "missing"):
            with self.subTest(name=path.name):
                self.assertEqual(self.module.get_tree(str(path), {}), {path.name: {}})
                self.assertEqual(self.module.get_tree(str(path), {str(path): item}), {path.name: item})
        with self.assertRaises(ValueError):
            self.module.get_tree("", {})

    def test_tree_treats_failed_directory_checks_as_files(self):
        entry = Mock(path=self.item["filename"])
        entry.is_dir.side_effect = PermissionError
        item = self.module.ExtraNetworksItem(self.item)
        with patch.object(os, "scandir") as scan:
            scan.return_value.__enter__.return_value = iter([entry])
            tree = self.module.get_tree(str(self.root / "portraits"), {entry.path: item})
        entry.is_dir.assert_called_once_with()
        self.assertEqual(tree, {"portraits": {os.path.join("portraits", "sample.safetensors"): item}})

    def test_tree_closes_directory_iterator_before_descending(self):
        deep = self.root / "a" / "b" / "c" / "deep.safetensors"
        deep.parent.mkdir(parents=True)
        deep.touch()
        item = self.module.ExtraNetworksItem({"filename": str(deep)})
        real_scandir = os.scandir
        active = 0
        peak = 0

        class TrackedScan:
            def __init__(self, target):
                self._scan = real_scandir(target)

            def __enter__(self):
                nonlocal active, peak
                active += 1
                peak = max(peak, active)
                return self._scan.__enter__()

            def __exit__(self, *exc):
                nonlocal active
                active -= 1
                return self._scan.__exit__(*exc)

        with patch.object(os, "scandir", side_effect=TrackedScan):
            tree = self.module.get_tree(str(self.root), {str(deep): item})
        self.assertEqual((peak, active), (1, 0))
        a = os.path.join(self.root.name, "a")
        b = os.path.join(a, "b")
        c = os.path.join(b, "c")
        self.assertEqual(tree, {self.root.name: {a: {b: {c: {os.path.join(c, deep.name): item}}}}})

    def test_dirs_and_tree_follow_directory_symlinks(self):
        alias = self.root / "alias"
        try:
            alias.symlink_to(self.root / "portraits", target_is_directory=True)
            (self.root / "broken").symlink_to(self.root / "missing")
        except OSError as exc:
            self.skipTest(f"Symlinks unavailable: {exc}")
        (alias / "empty").mkdir()
        self.assert_dir_buttons("alias/", "portraits/", "alias/empty", "portraits/empty")
        model = alias / "sample.safetensors"
        item = self.module.ExtraNetworksItem({"filename": str(model)})
        tree = self.module.get_tree(str(self.root), {str(model): item})
        folder = os.path.join(self.root.name, "alias")
        self.assertEqual(tree, {self.root.name: {folder: {os.path.join(folder, model.name): item}}})

    def test_full_pane_keeps_navigation_with_and_without_cards(self):
        no_cards = self.module.shared.html("extra-networks-no-cards.html").format(dirs=f"<li>{self.root}</li>")
        for style in ("Tree", "Dirs"):
            self.opts.extra_networks_tree_view_style = style
            for items in ([], [self.item]):
                with self.subTest(style=style, cards=len(items)):
                    self.page.list_items.return_value = items
                    pane = self.page.create_html("txt2img", empty=False)
                    self.assertNotIn("Loading...", pane)
                    self.assertEqual(no_cards in pane, not items)
                    self.assertEqual('class="card"' in pane, bool(items))
                    if style == "Tree":
                        self.assertIn("tree-list--tree", pane)
                        self.assertEqual("tree-list-content-file" in pane, bool(items))
                    else:
                        self.assertIn('extraNetworksSearchButton("txt2img", "lora", event)', pane)
                        self.assertIn(f"portraits{os.sep}", pane)

    def test_refresh_before_first_load_renders_the_full_pane(self):
        self.module.extra_pages.append(self.page)
        self.page.create_user_metadata_editor = Mock()
        for style in ("Tree", "Dirs"):
            with self.subTest(style=style):
                self.opts.extra_networks_tree_view_style = style
                interface = Mock()
                ui = self.module.create_ui(interface, [], "txt2img")
                self.assertIn("Loading...", self.module.gr.HTML.call_args.args[0])
                refresh = self.module.buttons["txt2img_lora_extra_refresh_internal"].click.call_args.kwargs["fn"]
                pane = refresh()
                self.assertIn('class="card"', pane)
                self.assertIn("tree-list-content-file" if style == "Tree" else "extraNetworksSearchButton", pane)
                self.assertEqual(ui.pages_contents, [])
                self.assertEqual(interface.load.call_args.kwargs["fn"](), [pane])


class ExtraNetworksRefreshTests(unittest.TestCase):
    def setUp(self):
        names = ("checkpoints", "lora", "textual_inversion")
        self.pages = [Mock(extra_networks_tabname=name) for name in names]
        module = load_extra_networks(self.pages)
        interface = Mock()
        self.ui = module.create_ui(interface, [], "txt2img")
        self.pages_html = interface.load.call_args.kwargs["fn"]
        self.clicks = [module.buttons[f"txt2img_{name}_extra_refresh_internal"].click.call_args.kwargs for name in names]
        for page in self.pages:
            page.create_html.return_value = page.extra_networks_tabname
            page.reset_mock()

    def test_refresh_targets_only_its_own_html_component(self):
        for index, click in enumerate(self.clicks):
            with self.subTest(index=index):
                self.assertEqual(click["outputs"], [self.ui.pages[index]])

    def test_refresh_replaces_only_the_selected_cached_page(self):
        expected = self.pages_html().copy()
        for index, click in enumerate(self.clicks):
            with self.subTest(index=index):
                for page in self.pages:
                    page.reset_mock()
                    page.create_html.return_value = f"{page.extra_networks_tabname}-{index}"
                result = click["fn"]()
                selected = self.pages[index]
                selected.refresh.assert_called_once_with()
                selected.create_html.assert_called_once_with("txt2img")
                for page in self.pages:
                    if page is not selected:
                        page.refresh.assert_not_called()
                        page.create_html.assert_not_called()
                expected[index] = selected.create_html.return_value
                self.assertEqual(result, expected[index])
                self.assertEqual(self.ui.pages_contents, expected)
                self.assertEqual(self.pages_html(), expected)

    def test_refresh_before_first_load_keeps_all_pages_available(self):
        result = self.clicks[1]["fn"]()
        self.assertEqual([page.refresh.call_count for page in self.pages], [0, 1, 0])
        self.assertEqual([page.create_html.call_count for page in self.pages], [0, 1, 0])
        self.assertEqual(result, "lora")
        self.assertEqual(self.ui.pages_contents, [])
        self.assertEqual(self.pages_html(), ["checkpoints", "lora", "textual_inversion"])


class ExtraNetworksLoraFilterTests(unittest.TestCase):
    def test_server_keeps_every_preset_available_for_client_side_switches(self):
        tree = ast.parse(LORA_PAGE_PY.read_text(encoding="utf-8"))
        page_class = next(
            node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ExtraNetworksPageLora"
        )
        list_items = next(
            node for node in page_class.body if isinstance(node, ast.FunctionDef) and node.name == "list_items"
        )
        create_item = next(
            node
            for node in ast.walk(list_items)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "create_item"
        )
        enable_filter = next(keyword.value for keyword in create_item.keywords if keyword.arg == "enable_filter")

        self.assertIsInstance(enable_filter, ast.Constant)
        self.assertIs(enable_filter.value, False)

    def test_card_renderer_exposes_the_canonical_preset_name(self):
        tree = ast.parse(EXTRA_NETWORKS_PY.read_text(encoding="utf-8"))
        assignment = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Subscript)
            and isinstance(node.targets[0].slice, ast.Constant)
            and node.targets[0].slice.value == "SDversion"
        )
        canonical_get = assignment.value
        fallback_get = canonical_get.args[1]

        self.assertEqual(canonical_get.args[0].value, "sd_version")
        self.assertEqual(fallback_get.args[0].value, "sd_version_str")
        self.assertEqual(fallback_get.args[1].value, "SdVersion.Unknown")
        self.assertIn('data-sort-sdversion="{sd_version}"', EXTRA_NETWORKS_PY.read_text(encoding="utf-8"))

    def test_current_dropdown_value_controls_lora_compatibility_filter(self):
        source = EXTRA_NETWORKS_JS.read_text(encoding="utf-8")
        apply_filter = source.split("let applyFilter = function", 1)[1].split("let applySort = function", 1)[0]

        self.assertIn('querySelector("#forge_ui_preset input")?.value', apply_filter)
        self.assertIn("opts.lora_preset_filter === true", apply_filter)
        self.assertIn("extraNetworksLoraCardMatchesPreset", apply_filter)
        self.assertIn("extraNetworksApplyLoraTreePresetFilter", apply_filter)
        self.assertNotIn("radioButtons", apply_filter)
        self.assertNotIn("== True", apply_filter)

    def test_sd_to_krea_switch_matches_only_the_current_preset(self):
        source = EXTRA_NETWORKS_JS.read_text(encoding="utf-8")
        helper = (
            "function extraNetworksLoraCardMatchesPreset"
            + source.split("function extraNetworksLoraCardMatchesPreset", 1)[1].split(
                "function setupExtraNetworksForTab", 1
            )[0]
        )
        node = shutil.which("node")
        if node is None:
            self.skipTest("Node.js is required for the JavaScript regression test")

        harness = (
            helper
            + r"""
const assert = require("node:assert/strict");
const cards = ["sd", "krea", "Unknown", null];
function visible(preset, enabled = true) {
    return cards.filter((version) => extraNetworksLoraCardMatchesPreset(version, preset, enabled));
}
assert.deepEqual(visible("sd"), ["sd", "Unknown", null]);
assert.deepEqual(visible("krea"), ["krea", "Unknown", null]);
assert.deepEqual(visible("krea", false), cards);
"""
        )
        result = subprocess.run(  # noqa: S603
            [node, "-e", harness],
            capture_output=True,
            check=False,
            text=True,
        )

        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
