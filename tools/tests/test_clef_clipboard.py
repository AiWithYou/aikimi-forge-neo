"""File imports and manual page changes update the input preview without GPU work."""

import copy
import os
import time
from collections import OrderedDict
from unittest.mock import call, patch

import gradio as gr
import pytest
from PIL import Image

from modules.file_identity import cache_file_identity
from modules_forge.clef import collection
from modules_forge.clef import workspace_ui as workspace
from modules_forge.clef.collection import scan_files, scan_folder
from modules_forge.clef.core import ClefError


def build(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace, "history_for", lambda: [])
    monkeypatch.setattr(workspace, "environment_status", lambda: "test")
    monkeypatch.setattr(
        workspace.STUDIO, "start", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("No inference"))
    )
    with gr.Blocks() as app:
        workspace.build(outputs=tmp_path / "outputs")
    return app


def callback(app, name):
    return next(function for function in app.fns.values() if function.fn and function.fn.__name__ == name)


def image(path, color="blue"):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (12, 16), color).save(path)
    return str(path)


def test_paste_is_scoped_to_the_existing_multiple_file_component(tmp_path, monkeypatch):
    app = build(tmp_path, monkeypatch)
    controls = {
        component.elem_id: component for component in app.blocks.values() if getattr(component, "elem_id", None)
    }
    assert isinstance(controls["clef-individual-images"], gr.Accordion)
    files = controls["clef-images"]
    assert isinstance(files, gr.File) and files.file_count == "multiple" and files.type == "filepath"
    paste = controls["clef-image-paste"]
    assert isinstance(paste, gr.HTML) and paste.js_on_load
    imports = callback(app, "load_files")
    assert imports.inputs[-1] is files
    assert imports.show_progress == "hidden" and imports.concurrency_limit == 1
    assert not any(isinstance(output, gr.Code) for output in imports.outputs)


@pytest.fixture
def preview_event(tmp_path, monkeypatch):
    app = build(tmp_path, monkeypatch)
    images, _, gallery, page, _ = callback(app, "load_files").outputs
    (event,) = [fn for fn in app.fns.values() if any(target == page._id for target, _ in fn.targets)]
    assert event.inputs == [images, page] and event.outputs == [gallery]
    return event


def test_preview_page_only_handles_user_input(preview_event):
    assert preview_event.targets == [(preview_event.inputs[1]._id, "input")]
    assert preview_event.trigger_mode == "always_last"
    assert preview_event.show_progress == "hidden" and preview_event.concurrency_limit == 1


def test_preview_page_skips_empty_input(preview_event):
    value = {"items": list(range(24))}
    with patch.object(workspace, "thumbnails") as thumbnails:
        assert preview_event.fn(value, None) == gr.skip()
        thumbnails.assert_not_called()


def test_preview_page_clamps_to_available_pages(preview_event):
    value = {"items": list(range(25))}
    with patch.object(workspace, "thumbnails") as thumbnails:
        for number, expected in ((2, 2), (0, 1), (99, 3)):
            assert preview_event.fn(value, number) is thumbnails.return_value
            thumbnails.assert_called_once_with(value, expected)
            thumbnails.reset_mock()


def test_individual_additions_and_removal_preserve_the_folder(tmp_path, monkeypatch):
    app = build(tmp_path, monkeypatch)
    image(tmp_path / "folder" / "one.png")
    (tmp_path / "folder" / "notes.txt").write_text("skip", encoding="utf-8")
    added = image(tmp_path / "uploads" / "clipboard.png", "red")
    scanned = callback(app, "load_folder").fn(str(tmp_path / "folder"), False, [])
    base = scanned[0]
    frozen = copy.deepcopy(base)
    result = callback(app, "load_files").fn(base, [added])
    collection = result[0]
    assert [item["name"] for item in collection["items"]] == ["one.png", "clipboard.png"]
    assert [item["id"] for item in collection["items"]] == ["0", "1"]
    assert collection["root"] == base["root"] and collection["skipped"] == base["skipped"]
    assert collection["bytes"] == sum(item["bytes"] for item in collection["items"])
    assert "2件" in result[1] and len(result[2]["value"]) == 2
    assert base == frozen
    cleared = callback(app, "load_files").fn(base, [])
    assert cleared[0] == base and "1件" in cleared[1]


def test_loading_a_new_folder_keeps_individual_additions_and_reindexes(tmp_path, monkeypatch):
    app = build(tmp_path, monkeypatch)
    image(tmp_path / "folder" / "one.png")
    added = image(tmp_path / "uploads" / "clipboard.png", "red")
    result = callback(app, "load_folder").fn(str(tmp_path / "folder"), False, [added])
    assert [item["name"] for item in result[0]["items"]] == ["one.png"]
    assert [item["name"] for item in result[1]["items"]] == ["one.png", "clipboard.png"]


def test_same_path_is_not_added_twice_but_identical_images_at_other_paths_are_distinct(tmp_path, monkeypatch):
    app = build(tmp_path, monkeypatch)
    path = image(tmp_path / "folder" / "one.png")
    other = image(tmp_path / "uploads" / "same.png")
    base = scan_folder(str(tmp_path / "folder"))
    result = callback(app, "load_files").fn(base, [path, other, other])
    assert [item["name"] for item in result[0]["items"]] == ["one.png", "same.png"]
    assert [item["id"] for item in result[0]["items"]] == ["0", "1"]


def test_workbench_inspects_only_new_individual_files_across_both_imports(tmp_path, monkeypatch):
    app = build(tmp_path, monkeypatch)
    folder = tmp_path / "folder"
    folder.mkdir()
    base = scan_folder(str(folder))
    paths = [image(tmp_path / f"{i}.png") for i in range(4)]
    with patch.object(collection, "inspect_image", wraps=collection.inspect_image) as inspect:
        for count in range(1, len(paths) + 1):
            callback(app, "load_files").fn(base, paths[:count])
        callback(app, "load_folder").fn(str(folder), False, paths)
        assert inspect.call_args_list == [call(path) for path in paths]
        other = build(tmp_path, monkeypatch)
        callback(other, "load_files").fn(base, paths[:1])
        assert inspect.call_count == len(paths) + 1


def test_cached_items_keep_alias_names_and_follow_symlink_changes(tmp_path):
    first, second = tmp_path / "first.png", tmp_path / "second.png"
    image(first)
    image(second, "red")
    alias = tmp_path / "alias.png"
    try:
        alias.symlink_to(first)
    except OSError:
        pytest.skip("Symlink permission unavailable")
    cache = OrderedDict()
    with patch.object(collection, "inspect_image", wraps=collection.inspect_image) as inspect:
        original, linked = scan_files([first, alias], cache=cache)["items"]
        assert linked == {**original, "name": alias.name, "id": "1"}
        inspect.assert_called_once_with(first)
        alias.unlink()
        alias.symlink_to(second)
        updated = scan_files([alias], cache=cache)["items"][0]
        assert updated["name"] == alias.name and updated["path"] == str(second.resolve())
        assert updated["sha256"] != original["sha256"]
        assert inspect.call_count == 2


def test_scan_results_cannot_mutate_cached_metadata(tmp_path):
    path = image(tmp_path / "source.png")
    expected = scan_files([path])
    cache = OrderedDict()
    for _ in range(2):
        item = scan_files([path], cache=cache)["items"][0]
        item["sha256"] = "edited"
        item["source_size"][0] = 0
    assert scan_files([path], cache=cache) == expected


def test_same_size_rewrite_with_restored_mtime_invalidates_scan(tmp_path):
    path = tmp_path / "source.bmp"
    image(path)
    cache = OrderedDict()
    original = scan_files([path], cache=cache)["items"][0]
    before = cache_file_identity(path)
    time.sleep(0.02)  # Let the filesystem clock advance before restoring the original mtime.
    image(path, "red")
    os.utime(path, ns=(before[1], before[1]))
    after = cache_file_identity(path)
    assert before[1:3] == after[1:3] and before[4] == after[4]
    assert before[-1] != after[-1]
    updated = scan_files([path], cache=cache)["items"][0]
    assert updated["sha256"] != original["sha256"]


@pytest.mark.parametrize("condition", ["no_change_time", "stat_error", "changed_during_read", "restat_error"])
def test_unreliable_file_identity_never_caches_an_inspection(tmp_path, condition):
    path = tmp_path / "source.png"
    image(path)
    expected = scan_files([path])
    before = (*cache_file_identity(path)[:-1], 1)
    identities = {
        "no_change_time": [(*before[:-1], None)],
        "stat_error": [OSError()],
        "changed_during_read": [before, (*before[:-1], 2)],
        "restat_error": [before, OSError()],
    }[condition]
    cache = OrderedDict()
    with (
        patch.object(collection, "cache_file_identity", side_effect=identities * 2),
        patch.object(collection, "inspect_image", wraps=collection.inspect_image) as inspect,
    ):
        for _ in range(2):
            assert scan_files([path], cache=cache) == expected
        assert inspect.call_count == 2
        assert not cache


def test_corrupt_files_are_never_cached(tmp_path):
    path = tmp_path / "broken.png"
    path.write_bytes(b"broken")
    cache = OrderedDict()
    with patch.object(collection, "inspect_image", wraps=collection.inspect_image) as inspect:
        for _ in range(2):
            with pytest.raises(ClefError, match="broken.png"):
                scan_files([path], cache=cache)
        assert inspect.call_count == 2
        assert not cache


def test_scan_evicts_the_least_recently_used_of_256_files(tmp_path):
    paths = [image(tmp_path / f"{i}.png") for i in range(257)]
    cache = OrderedDict()
    scan_files(paths[:256], cache=cache)
    with patch.object(collection, "inspect_image", wraps=collection.inspect_image) as inspect:
        scan_files([paths[0], paths[256], paths[0], paths[1]], cache=cache)
        assert inspect.call_args_list == [call(paths[256]), call(paths[1])]
    assert len(cache) == 256
