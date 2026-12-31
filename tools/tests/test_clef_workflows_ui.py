"""Use-case views use stable displayed records, without exposing source folders."""

import asyncio
import copy
import io
import json
import os
from collections import OrderedDict
from pathlib import Path
from unittest.mock import patch

import gradio as gr
import pytest
from gradio import processing_utils
from gradio.state_holder import SessionState

from modules_forge import local_assets
from modules_forge.clef import ui
from modules_forge.clef import workspace_ui as workspace
from modules_forge.clef.collection import scan_files
from modules_forge.clef.core import ClefError, atomic_json
from modules_forge.clef.ui import build_conditions, gallery_token, selected_token, table_view


def run():
    return {
        "id": "run-1",
        "request": {"questions": {"q": {"type": "noul", "instructions": "条件"}}},
        "items": [
            {"id": "0", "name": "same.webp", "status": "done", "answers": {"q": {"type": "noul", "noul": 0.8}}},
            {"id": "1", "name": "same.webp", "status": "done", "answers": {"q": {"type": "noul", "noul": 0.5}}},
        ],
    }


def test_filtered_table_carries_the_original_run_and_item_id():
    data = run()
    review = {"decisions": {"1": "hold"}}
    view = table_view(data, "曖昧な順", review, "保留", [])
    assert len(view["data"]) == 1
    assert selected_token(data, view["data"][0]) == ["run-1", "1"]
    assert view["metadata"]["display_value"][0][0] == "2"
    new_run = copy.deepcopy(data)
    new_run["id"] = "run-2"
    with pytest.raises(ClefError, match="表示"):
        selected_token(new_run, view["data"][0])


def test_table_ids_preserve_order_duplicates_and_filtered_selection():
    from modules_forge.clef.ui import table_item_ids, visible_selection

    data = run()
    assert table_item_ids(data, table_view(data)) == ["0", "1"]
    assert table_item_ids(data, table_view(data, "曖昧な順")) == ["1", "0"]
    data["items"].reverse()
    view = table_view(data)
    view["data"].append(view["data"][0])
    ids = table_item_ids(data, view)
    assert ids == ["1", "0", "1"]
    assert visible_selection(data, ["run-1", "0"], ids)["id"] == "0"
    filtered = table_view(data, review={"decisions": {"1": "hold"}}, visibility="保留")
    ids = table_item_ids(data, filtered)
    assert ids == ["1"]
    assert visible_selection(data, ["run-1", "0"], ids)["id"] == "1"


@pytest.mark.parametrize("token", ["other:0", "run-1:1", "run-1", "run-1:2"])
def test_table_ids_reject_foreign_deleted_malformed_and_non_string_ids(token):
    from modules_forge.clef.ui import table_item_ids

    data = run()
    data["items"].pop()
    data["items"].append({"id": 2})
    with pytest.raises(ClefError, match="表示"):
        table_item_ids(data, {"data": [[token]]})


def test_table_ids_scan_items_once_across_pages():
    from modules_forge.clef.ui import table_item_ids, visible_selection

    class Items(list):
        visits = 0

        def __iter__(self):
            for item in super().__iter__():
                self.visits += 1
                yield item

    data = run()
    data["items"] = Items(dict(data["items"][0], id=str(i)) for i in range(50))
    view = table_view(data)
    data["items"].visits = 0
    ids = table_item_ids(data, view)
    assert data["items"].visits == len(data["items"])
    assert ids == list(map(str, range(50)))
    assert visible_selection(data, ["run-1", "15"], ids[12:24])["id"] == "15"
    assert visible_selection(data, ["run-1", "15"], ids[24:36])["id"] == "24"


def test_quick_conditions_become_individual_fixed_questions():
    schema = build_conditions("青い服を着ている。\n\n背景に文字がある。")
    assert len(schema) == 2 and all(question["type"] == "noul" for question in schema.values())
    assert "青い服" in schema["condition_1"]["instructions"]
    with pytest.raises(ClefError):
        build_conditions("")


def test_gallery_selection_rejects_an_image_from_a_previous_run():
    data = run()
    assert gallery_token(data, "C:/cache/run-1__1.jpg") == ["run-1", "1"]
    with pytest.raises(ClefError, match="表示"):
        gallery_token(data, "C:/cache/old-run__1.jpg")


def test_selected_item_cannot_survive_outside_the_visible_results():
    from modules_forge.clef.ui import visible_selection

    data = run()
    assert visible_selection(data, ["run-1", "0"], ["1"])["id"] == "1"
    assert visible_selection(data, ["run-1", "0"], []) is None
    assert visible_selection(data, ["old", "1"], ["0", "1"])["id"] == "0"


def _save_metadata_image(path, seed=42):
    from PIL import Image, PngImagePlugin

    info = PngImagePlugin.PngInfo()
    info.add_text("workflow", json.dumps({"nodes": [{"id": 12}]}))
    info.add_text("prompt", json.dumps({"12": {"inputs": {"seed": seed, "steps": 20}}}))
    Image.new("RGB", (640, 320), "blue").save(path, pnginfo=info)


@pytest.fixture
def metadata_tab(tmp_path):
    path = tmp_path / "settings.png"
    _save_metadata_image(path)
    with gr.Blocks() as app:
        workspace.metadata_tab(gr.State({}), tmp_path / "outputs")
    callbacks = {fn.fn.__name__: fn.fn for fn in app.fns.values() if fn.fn}
    event = gr.SelectData(None, {"index": [0, 0], "value": "1", "row_value": ["1"]})
    return path, scan_files([path]), callbacks["inspect"], callbacks["choose"], event


@pytest.mark.parametrize("action", ["inspect", "choose", "fallback", "saved"])
def test_metadata_reads_the_source_once_per_action(metadata_tab, tmp_path, action):
    path, source, inspect, choose, event = metadata_tab
    items, directory, rows, _ = inspect(source)
    assert rows[0][2:5] == ["workflow + prompt", "42", "20"]
    opened = []
    original_open = io.open

    def track_open(file, mode="r", *args, **kwargs):
        if mode == "rb" and Path(file) == path:
            opened.append(Path(file))
        return original_open(file, mode, *args, **kwargs)

    with patch("io.open", track_open), patch("builtins.open", track_open):
        if action == "inspect":
            assert inspect(source)[0] == items
        elif action == "saved":
            args = (str(path), str(tmp_path / "saved"), "0", items[0]["sha256"])
            text, files = workspace.saved_metadata(*args)
            assert workspace.saved_metadata(*args) == (text, files)
            assert text == "seed: 42\nsteps: 20"
            assert set(files) == {"workflow", "prompt"}
        else:
            chosen = source["items"] if action == "fallback" else items
            image, text, workflow, prompt = choose(chosen, directory, event)
            assert image["value"].size == (300, 150)
            assert text == "seed: 42\nsteps: 20"
            assert workflow["interactive"] and prompt["interactive"]
    assert opened == [path]


@pytest.mark.parametrize("fallback", [False, True])
def test_metadata_reselection_reuses_extracted_settings_and_json(metadata_tab, fallback):
    _, source, inspect, choose, event = metadata_tab
    items, directory, _, _ = inspect(source)
    chosen = source["items"] if fallback else items
    with (
        patch.object(workspace, "generation_metadata", wraps=workspace.generation_metadata) as extract,
        patch.object(workspace, "atomic_json", wraps=atomic_json) as write,
    ):
        first = choose(chosen, directory, event)
        again = choose(chosen, directory, event)
    if not fallback:
        extract.assert_not_called()
    assert first[1:] == again[1:]
    assert write.call_count == 2
    for kind, download in zip(("workflow", "prompt"), first[2:], strict=True):
        assert json.loads(Path(download["value"]).read_bytes()) == items[0]["metadata"][kind]


@pytest.mark.parametrize("problem", ["same_size", "oversized"])
def test_metadata_rechecks_source_even_after_selection(metadata_tab, problem):
    path, source, inspect, choose, event = metadata_tab
    items, directory, _, _ = inspect(source)
    choose(items, directory, event)
    if problem == "same_size":
        before = path.stat()
        _save_metadata_image(path, seed=43)
        assert path.stat().st_size == before.st_size
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        error = "画像が変更"
    else:
        with path.open("ab") as stream:
            stream.truncate(32 * 1024**2 + 1)
        error = "32MiB"
    with pytest.raises(gr.Error, match=error):
        choose(items, directory, event)
    with pytest.raises(gr.Error, match=error):
        inspect(source)
    with pytest.raises(ClefError, match=error):
        workspace.saved_metadata(str(path), directory, "0", items[0]["sha256"])


def test_app_has_working_use_case_tabs_and_all_session_values_are_excluded(tmp_path, monkeypatch):
    monkeypatch.setattr(ui, "OUTPUTS", tmp_path / "outputs")
    monkeypatch.setattr(workspace, "history_for", lambda: [])
    monkeypatch.setattr(workspace, "environment_status", lambda: "test")
    with gr.Blocks() as app:
        ui.build_ui()
    labels = {getattr(component, "label", "") for component in app.blocks.values()}
    assert {"画像", "文章", "JSONデータ"} <= labels
    assert not {"画像の仕分け", "文章・JSON"} & labels
    assert {"フォルダの絶対パス", "判定する文章", "判定するJSONデータ", "質問セットのJSON"} <= labels
    image_template = next(
        component
        for component in app.blocks.values()
        if getattr(component, "label", "") == "テンプレートから質問を読み込む"
    )
    assert image_template.value is None
    assert any(
        isinstance(component, gr.State)
        and isinstance(component.value, dict)
        and set(component.value) == {"style", "marks", "background"}
        for component in app.blocks.values()
    )
    limits = [
        component.value
        for component in app.blocks.values()
        if getattr(component, "label", "") == "総入力トークン上限 · 超過は切り捨てずエラー"
    ]
    assert limits and all(value >= 2828 for value in limits)
    buttons = {component.value for component in app.blocks.values() if isinstance(component, gr.Button)}
    assert {
        "フォルダを読み込む",
        "条件を判断項目に適用",
        "保存条件で未完了分を再開",
        "生成設定を読む",
        "テンプレートを適用",
    } <= buttons
    assert "現在の実行に戻る" in buttons
    downloads = {
        component.value if isinstance(component.value, str) else component.label
        for component in app.blocks.values()
        if isinstance(component, gr.DownloadButton)
    }
    assert {"workflow JSONを保存", "API prompt JSONを保存"} <= downloads
    assert {"表示中の結果 JSONを保存", "表示中の一覧 CSVを保存", "採用画像 ZIPを保存"} <= downloads
    gallery = next(
        component for component in app.blocks.values() if getattr(component, "elem_id", "") == "clef-result-gallery"
    )
    assert isinstance(gallery, gr.Gallery) and gallery.columns == 4
    assert any(isinstance(component, gr.JSON) and not component.visible for component in app.blocks.values())
    assert all(
        not component.interactive
        for component in app.blocks.values()
        if isinstance(component, gr.Button) and getattr(component, "elem_id", "") == "clef-judge"
    )
    assert all(dependency["api_visibility"] == "private" for dependency in app.get_config_file()["dependencies"])
    filter_ids = {
        component._id
        for component in app.blocks.values()
        if getattr(component, "label", "")
        in {
            "表示する項目",
            "一覧の順序",
            "絞り込む判断項目",
            "対象の選択肢・段階",
            "最低確率 · 正答率ではありません",
            "複数の真偽条件",
        }
    }
    assert not any(
        event == "change" and component_id in filter_ids
        for dependency in app.get_config_file()["dependencies"]
        for component_id, event in dependency["targets"]
    )
    for function in app.fns.values():
        if function.fn and function.fn.__name__ == "poll":
            assert isinstance(function.inputs[2], gr.State)
            assert isinstance(function.inputs[-1], gr.State)
            displayed_id = function.outputs[0]._id
            writers = [
                candidate
                for candidate in app.fns.values()
                if any(output._id == displayed_id for output in candidate.outputs)
            ]
            assert len({candidate.concurrency_id for candidate in writers}) == 1
            assert all(candidate.concurrency_limit == 1 for candidate in writers)
    studio = next(
        component for component in app.blocks.values() if getattr(component, "elem_id", None) == "clef-studio"
    )

    def visit(component):
        assert component.do_not_save_to_config
        for child in getattr(component, "children", []):
            visit(child)

    visit(studio)


def test_rendering_reads_latest_result_and_table_selection_changes_page(tmp_path, monkeypatch):
    from PIL import Image

    from modules_forge.clef.core import TEMPLATES, sha256

    path = tmp_path / "input.png"
    Image.new("RGB", (32, 32)).save(path)
    request = {
        "profile": "flash-int8",
        "state": "evaluate",
        "questions": TEMPLATES["顔・手の見直し（参考）"],
        "max_pixels": 262144,
        "max_length": 4096,
    }
    latest = {
        "id": "20261006T135224-12345678",
        "status": "partial",
        "request": request,
        "items": [
            {
                "id": str(index),
                "name": f"{index}.png",
                "kind": "image",
                "path": str(path),
                "sha256": sha256(path),
                "status": "cancelled",
            }
            for index in range(25)
        ],
    }
    stale = copy.deepcopy(latest)
    stale["status"] = "running"
    monkeypatch.setattr(workspace, "_read_run", lambda _: copy.deepcopy(latest))
    monkeypatch.setattr(workspace, "history_for", lambda: [])
    monkeypatch.setattr(workspace, "environment_status", lambda: "test")
    with gr.Blocks() as app:
        workspace.build(outputs=tmp_path / "outputs")
    select = next(
        function.fn
        for function in app.fns.values()
        if function.fn
        and function.fn.__name__ == "select"
        and any(getattr(component, "label", "") == "補足の文章・JSON" for component in function.inputs)
    )
    current = [
        "flash-int8",
        "official:flash-int8",
        "evaluate",
        request["questions"],
        262144,
        4096,
        {"items": latest["items"]},
    ]
    view = ["入力順", "すべて", None, 1]
    event = gr.SelectData(None, {"index": [24, 0], "value": "25", "row_value": [latest["id"] + ":24"]})
    output = select(stale, *current, view, event)
    assert output[0]["status"] == "partial" and output[11]["visible"]
    assert output[8] == [latest["id"], "24"] and output[18]["value"] == 3
    assert output[17]["selected_index"] == 0 and len(output[17]["value"]) == 1
    assert output[19] == output[23] == gr.skip(), "Selecting a row must not reset the filters or accordion"
    record_input = [*current[:-1], {"source": "json", "items": [{"kind": "record", "sha256": "other"}]}]
    record_view = select(stale, *record_input, view, event)
    assert record_view[17]["visible"] and record_view[3]["value"] == str(path)
    assert "visible" not in record_view[25]
    assert record_view[25]["elem_classes"] == [] and "不一致" in record_view[5]
    review = next(
        function.fn
        for function in app.fns.values()
        if function.fn
        and function.fn.__name__ == "review"
        and any(getattr(component, "label", "") == "補足の文章・JSON" for component in function.inputs)
    )
    output = review(stale, [latest["id"], "0"], [latest["id"], "24"], *current, output[-1])
    assert output[8] == [latest["id"], "24"]
    decisions = json.loads((tmp_path / "outputs" / latest["id"] / "review.json").read_text(encoding="utf-8"))[
        "decisions"
    ]
    assert decisions == {"0": "accepted"}
    import pytest

    exporter = next(
        function for function in app.fns.values() if function.fn and function.fn.__name__ == "export_images"
    )
    assert exporter.concurrency_id == next(
        function.concurrency_id for function in app.fns.values() if function.fn is select
    )
    with pytest.raises(gr.Error, match="表示する実行が変わりました"):
        exporter.fn(latest, "another-run · old heading", True)


def test_return_to_current_clears_history_so_the_same_run_can_be_reopened(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace, "history_for", lambda: [])
    monkeypatch.setattr(workspace, "environment_status", lambda: "test")
    with gr.Blocks() as app:
        workspace.build(outputs=tmp_path / "outputs")
    buttons = {
        component._id
        for component in app.blocks.values()
        if isinstance(component, gr.Button) and component.value == "現在の実行に戻る"
    }
    callbacks = [
        function
        for function in app.fns.values()
        if function.fn and any(target[0] in buttons for target in function.targets)
    ]
    assert len(callbacks) == 1
    for callback in callbacks:
        history = [
            output
            for output in callback.outputs
            if getattr(output, "label", "") in {"保存した判定を開く", "文章の判定記録を開く"}
        ]
        assert len(history) == 1, "Returning to current must also clear the history selection"
        result = callback.fn(None, *[component.value for component in callback.inputs[1:]])
        assert result[callback.outputs.index(history[0])]["value"] is None


@pytest.fixture
def history_dir(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    monkeypatch.setattr(ui, "OUTPUTS", root)
    monkeypatch.setattr(ui, "_HISTORY_LABEL_CACHE", OrderedDict())
    return root


@pytest.mark.parametrize("action", ["select", "history", "return_current"])
def test_result_callbacks_read_and_render_once_per_action(history_dir, monkeypatch, action):
    monkeypatch.setattr(workspace, "history_for", lambda: [])
    monkeypatch.setattr(workspace, "environment_status", lambda: "test")
    with gr.Blocks() as app:
        workspace.build(outputs=history_dir)
    callbacks = {fn.fn.__name__: fn for fn in app.fns.values() if fn.fn}
    history = callbacks["return_current"].outputs[-1]
    callbacks["history"] = next(fn for fn in app.fns.values() if (history._id, "change") in fn.targets)

    data = run()
    key = "20261011T120000-12345678"
    data["id"] = key
    directory = history_dir / key
    data["request"].update(profile="flash-int8", state="", max_pixels=262144, max_length=4096)
    for item in data["items"]:
        path = directory / f"{item['id']}.json"
        atomic_json(path, {"state": f"本文{item['id']}"})
        item.update(kind="record", path=str(path), sha256=item["id"])
    collection = {"source": "json", "items": data["items"]}
    current = ["flash-int8", "", "", data["request"]["questions"], 262144, 4096, collection]
    view = ["曖昧な順", "保留", workspace.filter_state(data), 1]
    callback = callbacks[action].fn
    for status, selected in (("running", "1"), ("complete", "0")):
        data["status"] = status
        atomic_json(directory / "result.json", data)
        atomic_json(directory / "review.json", {"run_id": key, "decisions": {selected: "hold"}})
        expected = callbacks["refresh_view"].fn(data, None, *current, view, view[0], view[1], view[3])
        assert expected[0]["status"] == status
        assert expected[8] == [key, selected] and json.loads(expected[4]["value"]) == f"本文{selected}"
        row = expected[1]["data"][0]
        event = gr.SelectData(None, {"index": [0, 0], "value": row[0], "row_value": row})
        with (
            patch.object(workspace, "_read_run", wraps=workspace._read_run) as read,
            patch.object(workspace, "read_review", wraps=workspace.read_review) as review,
            patch.object(workspace, "table_view", wraps=workspace.table_view) as table,
            patch.object(workspace, "table_item_ids", wraps=workspace.table_item_ids) as ids,
        ):
            result = callback(data, *current, view, event) if action == "select" else callback(key, *current, view)
        assert result == (expected + [gr.update(value=None)] if action == "return_current" else expected)
        assert (read.call_count, review.call_count, table.call_count, ids.call_count) == (1, 1, 1, 1)

    if action == "select":
        for conditions in (None, {"run_id": "previous"}):
            selected_view = callback(data, *current, ["入力順", "すべて", conditions, 1], event)
            assert selected_view[19] == selected_view[23] == gr.skip()
    else:
        opened = callback(key, *current, ["入力順", "すべて", None, 1])
        assert opened[19]["value"]["run_id"] == key and opened[23]["open"]
        alias = "20261011T120001-12345678"
        atomic_json(history_dir / alias / "result.json", dict(data, status="partial"))
        assert callback(alias, *current, view) == result


def _save_run(root, key="20261011T120000-12345678", *, status="complete", kind="image"):
    path = root / key / "result.json"
    atomic_json(
        path,
        {"status": status, "request": {"profile": "clef-16gb"}, "items": [{"id": "0", "kind": kind}]},
    )
    return path


def test_history_labels_read_each_saved_run_once(history_dir, monkeypatch):
    image = _save_run(history_dir).parent.name
    record = _save_run(history_dir, "20261011T120001-12345678", kind="record").parent.name
    calls = []
    original = ui._read_run

    def read(key):
        calls.append(key)
        return original(key)

    monkeypatch.setattr(ui, "_read_run", read)
    monkeypatch.setattr(workspace, "_read_run", read)
    choices = workspace.history_for()
    assert choices == [
        (f"文章・JSON · {record} · {ui.PROFILES['clef-16gb']['label']}", record),
        (f"画像 · {image} · {ui.PROFILES['clef-16gb']['label']}", image),
    ]
    assert calls == [record, image]
    calls.clear()
    assert workspace.history_for() == ui._history() == choices
    assert calls == []


def test_running_history_reads_new_journal_entries_each_time(history_dir):
    path = _save_run(history_dir, status="running")
    with patch.object(ui, "_read_run", wraps=ui._read_run) as read:
        first = ui._history()[0][0]
        path.with_name("results.jsonl").write_text(
            '{"item":{"id":"0","kind":"record"},"seconds":1}\n', encoding="utf-8"
        )
        second = ui._history()[0][0]
        assert read.call_count == 2
    assert first.startswith("画像 · ") and second.startswith("文章・JSON · ")
    assert second.endswith(" · 処理中・中断記録")
    assert not ui._HISTORY_LABEL_CACHE


def test_history_invalidates_same_size_replacement_with_restored_mtime(history_dir):
    path = _save_run(history_dir)
    assert ui._history()[0][0].endswith(ui.PROFILES["clef-16gb"]["label"])
    before = local_assets.file_version(path)
    replacement = path.with_name("replacement.json")
    replacement.write_bytes(path.read_bytes().replace(b"clef-16gb", b"clef-24gb"))
    os.utime(replacement, ns=(before[1], before[1]))
    replacement.replace(path)
    assert local_assets.file_version(path)[:2] == before[:2]
    with patch.object(ui, "_read_run", wraps=ui._read_run) as read:
        updated = ui._history()
        assert updated[0][0].endswith(ui.PROFILES["clef-24gb"]["label"])
        assert ui._history() == updated
        read.assert_called_once_with(path.parent.name)


def test_history_bypasses_cache_without_change_time(history_dir):
    path = _save_run(history_dir)
    choices = ui._history()
    size, modified, _, inode = local_assets.file_version(path)
    with (
        patch.object(local_assets, "file_version", return_value=(size, modified, None, inode)),
        patch.object(ui, "_read_run", wraps=ui._read_run) as read,
    ):
        assert ui._history() == choices
        ui._HISTORY_LABEL_CACHE.clear()
        assert ui._history() == choices
        assert read.call_count == 2
        assert not ui._HISTORY_LABEL_CACHE


def test_history_does_not_cache_a_result_changed_during_read(history_dir, monkeypatch):
    _save_run(history_dir)
    original = ui._read_run

    def replace_after_read(key):
        saved = original(key)
        _save_run(history_dir, key, kind="record")
        return saved

    monkeypatch.setattr(ui, "_read_run", replace_after_read)
    assert ui._history()[0][0].startswith("画像 · ")
    assert not ui._HISTORY_LABEL_CACHE
    monkeypatch.setattr(ui, "_read_run", original)
    assert ui._history()[0][0].startswith("文章・JSON · ")


def test_history_evicts_least_recently_used_label_at_256(history_dir, monkeypatch):
    def visit(number):
        root = history_dir / str(number)
        monkeypatch.setattr(ui, "OUTPUTS", root)
        assert len(ui._history()) == 1

    for number in range(257):
        _save_run(history_dir / str(number))
    for number in range(256):
        visit(number)
    assert len(ui._HISTORY_LABEL_CACHE) == 256
    visit(0)
    visit(256)
    assert len(ui._HISTORY_LABEL_CACHE) == 256
    with patch.object(ui, "_read_run", wraps=ui._read_run) as read:
        visit(0)
        read.assert_not_called()
        visit(1)
        read.assert_called_once()


def test_read_run_always_reads_latest_result_after_listing(history_dir):
    key = _save_run(history_dir).parent.name
    assert ui._history()
    with patch.object(ui, "read_result", wraps=ui.read_result) as read:
        assert ui._read_run(key)["items"][0]["kind"] == "image"
        _save_run(history_dir, key, kind="record")
        assert ui._read_run(key)["items"][0]["kind"] == "record"
        assert read.call_count == 2


def test_history_is_scanned_once_at_build_and_only_on_poll_completion(tmp_path, monkeypatch):
    from types import SimpleNamespace

    calls = []
    monkeypatch.setattr(workspace, "history_for", lambda: calls.append(True) or [])
    monkeypatch.setattr(workspace, "environment_status", lambda: "test")
    with gr.Blocks() as app:
        workspace.build(outputs=tmp_path / "outputs")
    assert len(calls) == 1, "History and comparison use the same initial scan"
    poll = next(function.fn for function in app.fns.values() if function.fn and function.fn.__name__ == "poll")
    data = run()
    data["status"] = "running"
    current = ["flash-int8", "official:flash-int8", "", data["request"]["questions"], 262144, 4096, {"items": []}]
    info = {"done": False, "result": data, "message": "running"}
    monkeypatch.setattr(workspace.STUDIO, "status", lambda *args: info)
    arguments = [data["id"], {"id": "viewing-history"}, None, *current, ["入力順", "すべて", None, 1]]
    request = SimpleNamespace(session_hash="owner")
    calls.clear()
    poll(*arguments, request)
    poll(*arguments, request)
    assert not calls, "Running polls must not read historical runs"
    info["done"] = True
    poll(*arguments, request)
    poll(*arguments, request)
    assert len(calls) == 1, "Repeated final polls must refresh history only once"


@pytest.fixture
def image_results(history_dir, monkeypatch):
    from PIL import Image

    from modules_forge.clef.core import sha256

    data = run()
    data.update(id="20261011T120000-12345678", status="complete")
    data["request"]["profile"] = "flash-int8"
    directory = history_dir / data["id"]
    (directory / "inputs").mkdir(parents=True)
    for item in data["items"]:
        path = directory / "inputs" / f"{item['id']}.png"
        Image.new("RGB", (16, 16)).save(path)
        item.update(kind="image", path=str(path), sha256=sha256(path), name=path.name)
    atomic_json(directory / "result.json", data)
    workspace.set_decision(directory, data, [data["id"], "0"], "accepted")
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(history_dir / "gradio"))
    monkeypatch.setattr(workspace, "history_for", lambda: [])
    monkeypatch.setattr(workspace, "environment_status", lambda: "test")
    with gr.Blocks() as app:
        workspace.build(outputs=history_dir)
    callbacks = {fn.fn.__name__: fn for fn in app.fns.values() if fn.fn}
    return app, callbacks, data, directory


@pytest.fixture
def running_results(image_results, monkeypatch):
    app, callbacks, data, directory = image_results
    data["status"] = "running"
    atomic_json(directory / "result.json", data)
    monkeypatch.setattr(workspace, "history_for", ui._history)
    monkeypatch.setattr(workspace.STUDIO, "status", lambda *_: {"done": False, "result": data, "message": "running"})
    for fn in app.fns.values():
        if fn.fn and fn.fn.__name__ == "review":
            callbacks[app.blocks[fn.targets[0][0]].value] = fn
    states = {}

    def call(name="poll", inputs=None, *, event=None, session="owner"):
        if session not in states:
            states[session] = SessionState(app)
            states[session][callbacks["poll"].inputs[0]._id] = data["id"]
        fn = callbacks[name]
        state = states[session]
        values = [None if c.stateful else c.value for c in fn.inputs]
        for index, value in (inputs or {}).items():
            if fn.inputs[index].stateful:
                state[fn.inputs[index]._id] = value
            else:
                values[index] = value
        return asyncio.run(
            app.process_api(
                fn,
                values,
                state=state,
                request=gr.Request(session_hash=session),
                session_hash=session,
                event_data=event,
            )
        )["data"]

    return call, data, directory


def assert_media_skipped(output):
    assert output[1] == gr.skip()
    assert output[3] == gr.skip()
    assert output[17] == gr.skip()


def test_poll_hashes_only_the_first_unchanged_page_and_keeps_results_live(running_results):
    call, data, directory = running_results
    items = data["items"]
    items.extend(dict(items[1], id=str(i)) for i in range(2, 12))
    items[0]["status"] = "pending"
    answers = items[0].pop("answers")
    with patch.object(processing_utils, "hash_file", wraps=processing_utils.hash_file) as hashed:
        first = call()
        assert first[3]["visible"] and len(first[17]["value"]) == 12
        assert hashed.call_count == 13
        assert {Path(c.args[0]) for c in hashed.call_args_list} == {
            Path(items[0]["path"]),
            *(directory / "previews").glob("*.jpg"),
        }
        hashed.reset_mock()
        items[0].update(status="done", answers=answers)
        items.append(dict(items[1], id="12"))
        updated = call()
        assert updated[1]["data"][0] != first[1]["data"][0]
        assert "0.800" in updated[2] and updated[2] != first[2]
        assert "表示 13/13件" in updated[9] and "13/13完了" in updated[28]
        assert updated[3] == updated[17] == gr.skip()
        assert_media_skipped(call())
        hashed.assert_not_called()


def test_poll_resends_same_size_changes_to_the_entire_table(running_results):
    call, data, _ = running_results
    data["items"].extend(dict(data["items"][1], id=str(i)) for i in range(2, 13))
    table = call()[1]
    with patch.object(workspace, "table_view", return_value=table):
        for row, column, value in [
            (table["data"][-1], 1, "2.png"),
            (table["metadata"]["display_value"][-1], 1, "2.png"),
            (table["headers"], -1, "判定結果"),
        ]:
            row[column] = value
            assert call()[1] == table
            assert_media_skipped(call())

        table["data"].reverse()
        table["metadata"]["display_value"].reverse()
        assert call()[1] == table
        assert_media_skipped(call())


def test_poll_resends_identical_empty_table_when_run_changes(running_results):
    call, data, _ = running_results
    call()
    empty = call("refresh_view", {11: "候補だけ"})[1]
    assert empty["data"] == []
    assert_media_skipped(call())

    data["id"] = data["id"][:-1] + "9"
    switched = call(inputs={0: data["id"], 1: None, 2: None})
    assert switched[1] == empty
    assert_media_skipped(call())


def test_poll_tracks_table_gallery_review_and_history_selections(running_results):
    call, data, _ = running_results
    call("refresh_history")
    first = call()[1]
    row = first["data"][1]
    select_row = gr.SelectData(None, {"index": [1, 0], "value": row[0], "row_value": row})
    table = call("select", event=select_row)
    assert table[1] == first
    assert table[17]["selected_index"] == 1
    assert_media_skipped(call())

    previews = table[17]["value"]
    event = gr.SelectData(None, {"index": 0, "value": previews[0]})
    gallery = call("select_image", {1: previews}, event=event)
    assert gallery[1] == first
    assert gallery[17]["selected_index"] == 0
    assert_media_skipped(call())

    for button, label in [("保留", "保留"), ("見送り", "見送り"), ("採用", "採用"), ("選択を解除", "未選択")]:
        reviewed = call(button, {1: [data["id"], "0"]})
        assert reviewed[1]["data"][0][3] == label
        assert reviewed[3]["value"] and reviewed[17]["value"][0]["caption"].endswith(label)
        assert_media_skipped(call())
    selected = call("select", event=select_row)
    opened = call("open_run", {0: data["id"]})
    assert opened[1] == selected[1]
    assert opened[17]["selected_index"] == 0
    assert_media_skipped(call())


def test_poll_updates_gallery_selection_even_when_the_image_path_is_shared(running_results):
    call, data, _ = running_results
    data["items"][1]["path"] = data["items"][0]["path"]
    call()
    changed = call(inputs={2: [data["id"], "1"]})
    assert changed[3] == gr.skip() and changed[17]["selected_index"] == 1
    assert_media_skipped(call())


@pytest.fixture
def running_records(running_results):
    call, data, directory = running_results
    state = {"a": "本文", "b": 1}
    for item in data["items"]:
        path = directory / "inputs" / f"{item['id']}.json"
        atomic_json(path, {"state": state})
        item.update(kind="record", path=str(path), name=path.name, sha256=workspace.canonical_hash(state))
    atomic_json(directory / "result.json", data)
    return call, data, Path(data["items"][0]["path"])


def test_poll_compares_displayed_record_text_and_keeps_results_live(running_records):
    call, data, path = running_records
    item = data["items"][0]
    item["status"] = "pending"
    answers = item.pop("answers")
    first = call()
    assert first[4]["visible"] and json.loads(first[4]["value"]) == {"a": "本文", "b": 1}
    item.update(status="done", answers=answers)
    updated = call()
    assert updated[1]["data"][0] != first[1]["data"][0] and "0.800" in updated[2]
    assert "2/2完了" in updated[28] and updated[20].root == [data["id"], "0"]
    assert updated[4] == gr.skip()

    path.write_text('{"state":{"a":"本文","b":1}}', encoding="utf-8")
    assert call()[4] == gr.skip()
    for state in ({"a": "続き", "b": 1}, {"b": 1, "a": "続き"}, None, False):
        atomic_json(path, {"state": state})
        record = call()[4]
        assert record["visible"] and record["value"] == json.dumps(state, ensure_ascii=False, indent=2)
        assert call()[4] == gr.skip()


def test_poll_rereads_record_and_only_remembers_successful_paints(running_records):
    call, _, path = running_records
    call()
    path.write_text("{", encoding="utf-8")
    with pytest.raises(gr.Error) as corrupt:
        call()
    assert isinstance(corrupt.value.__cause__, json.JSONDecodeError)
    path.unlink()
    with pytest.raises(gr.Error) as missing:
        call()
    assert isinstance(missing.value.__cause__, FileNotFoundError)
    atomic_json(path, {"state": "復旧"})
    with (
        patch.object(workspace, "detail_html", side_effect=ValueError("render failed")),
        pytest.raises(gr.Error, match="render failed"),
    ):
        call()
    assert json.loads(call()[4]["value"]) == "復旧"
    assert call()[4] == gr.skip()


def test_poll_tracks_identical_records_across_selections_filters_and_runs(running_records):
    call, data, _ = running_records
    first = call()
    record = first[4]
    assert call(inputs={2: [data["id"], "1"]})[4] == record
    assert call()[4] == gr.skip()
    row = first[1]["data"][0]
    event = gr.SelectData(None, {"index": [0, 0], "value": row[0], "row_value": row})
    assert call("select", event=event)[4] == record
    assert call()[4] == gr.skip()
    assert call("保留", {1: [data["id"], "0"]})[4] == record
    assert not call("refresh_view", {11: "候補だけ"})[4]["visible"]
    assert call()[4] == gr.skip()
    assert call("refresh_view", {11: "すべて"})[4] == record
    assert call()[4] == gr.skip()

    data["id"] = data["id"][:-1] + "9"
    assert call(inputs={0: data["id"], 1: None, 2: None})[4] == record
    assert call()[4] == gr.skip()
    for session in ("other", None, None, "", ""):
        assert call(session=session)[4] == record


def test_poll_preserves_record_history_and_tracks_return_to_images(running_results):
    call, data, directory = running_results
    key = "20261011T120001-12345678"
    path = directory.parent / key / "0.json"
    atomic_json(path, {"state": {"body": "本文"}})
    item = dict(data["items"][0], kind="record", path=str(path))
    record = dict(data, id=key, items=[item])
    atomic_json(path.parent / "result.json", record)
    call("refresh_history")
    first = call()[1]
    history = call("open_run", {0: key})
    assert len(history[1]["data"]) == 1
    assert not history[3]["visible"] and not history[17]["visible"]
    assert json.loads(history[4]["value"]) == {"body": "本文"}
    paused = call()
    assert paused[1] == paused[4] == gr.skip()
    current = call("return_current")
    assert current[1] == first
    assert current[3]["visible"] and current[17]["visible"] and not current[4]["visible"]
    resumed = call()
    assert_media_skipped(resumed)
    assert resumed[4] == gr.skip()

    data.update(record)
    switched = call(inputs={0: key, 1: record, 2: None})
    assert not switched[3]["visible"] and not switched[17]["visible"]
    assert switched[4] == history[4]
    assert call()[4] == gr.skip()
    atomic_json(path, {"state": "続き"})
    updated = call()
    assert_media_skipped(updated)
    assert json.loads(updated[4]["value"]) == "続き"


def test_poll_tracks_page_order_and_filter_changes(running_results):
    call, data, directory = running_results
    data["items"].extend(dict(data["items"][1], id=str(i)) for i in range(2, 13))
    atomic_json(directory / "result.json", data)
    first = call()
    panel = first[19]["value"]
    page = call("refresh_view", {12: 2})
    assert page[1] == first[1]
    assert len(page[17]["value"]) == 1 and page[18]["value"] == 2
    assert_media_skipped(call())
    ordered = call("refresh_view", {10: "曖昧な順"})
    assert ordered[1]["data"][0] == first[1]["data"][1]
    assert ordered[17]["value"][0]["caption"].startswith("2 ·")
    assert_media_skipped(call())
    empty = call("refresh_view", {11: "候補だけ"})
    assert empty[1]["data"] == []
    assert empty[17]["value"] == [] and not empty[3]["visible"]
    assert_media_skipped(call())
    panel["rows"][0]["enabled"] = True
    changed = call("change_filters", event=gr.EventData(None, dict(panel, revision=1)))
    assert len(changed[1]["data"]) == 1
    assert len(changed[17]["value"]) == 1 and changed[3]["visible"]
    assert_media_skipped(call())


def test_poll_refreshes_only_changed_files_and_captions_after_successful_paint(running_results):
    call, data, directory = running_results
    call()
    source = Path(data["items"][0]["path"])
    preview = directory / "previews" / f"{data['id']}__0.jpg"
    with patch.object(processing_utils, "hash_file", wraps=processing_utils.hash_file) as hashed:
        source.write_bytes(source.read_bytes() + b"x")
        data["items"][0]["answers"]["q"]["noul"] = 0.9
        with (
            patch.object(workspace, "detail_html", side_effect=ValueError("render failed")),
            pytest.raises(gr.Error, match="render failed"),
        ):
            call()
        updated = call()
        assert "0.900" in updated[1]["data"][0][-1]
        assert updated[3]["value"] and updated[17] == gr.skip()
        assert [Path(c.args[0]) for c in hashed.call_args_list] == [source]
        hashed.reset_mock()

        replacement = preview.with_suffix(".tmp")
        replacement.write_bytes(preview.read_bytes())
        mtime = preview.stat().st_mtime_ns
        os.utime(replacement, ns=(mtime, mtime))
        replacement.replace(preview)
        updated = call()
        assert updated[1] == updated[3] == gr.skip() and len(updated[17]["value"]) == 2
        assert hashed.call_count == 2
        workspace.set_decision(directory, data, [data["id"], "0"], "hold")
        updated = call()
        assert updated[3] == gr.skip() and updated[17]["value"][0]["caption"].endswith("保留")
        assert_media_skipped(call())


def test_poll_keeps_64_recent_sessions_and_never_skips_anonymous_requests(running_results):
    call, _, _ = running_results
    for i in range(64):
        first = call(session=str(i))
        assert first[1]["data"] and first[3]["value"] and first[17]["value"]
    assert_media_skipped(call(session="0"))
    call(session="64")
    assert_media_skipped(call(session="0"))
    for session in ("1", None, None, "", ""):
        fresh = call(session=session)
        assert fresh[1]["data"] and fresh[3]["value"] and fresh[17]["value"]
        assert not fresh[4]["visible"]


def test_zip_copy_and_display_only_update_download_availability(image_results):
    _, callbacks, data, directory = image_results
    export = callbacks["export_images"]
    open_run = callbacks["open_run"]
    values = [component.value for component in open_run.inputs[1:]]
    note_index, zip_index = [open_run.outputs.index(output) for output in export.outputs]
    before = open_run.fn(data["id"], *values)
    assert before[zip_index] == gr.update(value=None, interactive=False)

    note, button = export.fn(data, before[5], True)
    assert button == gr.update(value=None, interactive=True)
    receipt = json.loads((directory / "last-export.json").read_text(encoding="utf-8"))
    target = directory / receipt["directory"]
    assert note == gr.update(value=str(target), visible=True)
    assert target.with_suffix(".zip").is_file()
    after = open_run.fn(data["id"], *values)
    assert (after[note_index], after[zip_index]) == (note, button)


def test_row_selection_does_not_hash_the_zip_until_download(image_results):
    app, callbacks, data, _ = image_results
    export = callbacks["export_images"]
    note, _ = export.fn(data, data["id"], False)
    archive = Path(note["value"]).with_suffix(".zip")
    select = callbacks["select"]
    state = SessionState(app)
    state[select.inputs[0]._id] = data
    inputs = [None if component.stateful else component.value for component in select.inputs]
    zip_index = select.outputs.index(export.outputs[1])

    with patch.object(processing_utils, "hash_file", wraps=processing_utils.hash_file) as hashed:
        for index, row in enumerate(table_view(data)["data"]):
            event = gr.SelectData(None, {"index": [index, 0], "value": row[0], "row_value": row})
            result = asyncio.run(app.process_api(select, inputs, state=state, event_data=event))["data"]
            assert state[select.outputs[8]._id] == [data["id"], str(index)]
            assert result[zip_index] == gr.update(value=None, interactive=True)
        assert not any(Path(call.args[0]).suffix == ".zip" for call in hashed.call_args_list)

        download = callbacks["export_zip"]
        assert (export.outputs[1]._id, "click") in download.targets
        assert download.concurrency_id == select.concurrency_id and download.concurrency_limit == 1
        assert download.outputs == callbacks["export_json"].outputs
        success = {fn.trigger_after: fn for fn in app.fns.values() if fn.trigger_only_on_success}
        assert success[download._id].inputs == download.outputs
        assert success[download._id].js == success[callbacks["export_json"]._id].js
        saved = asyncio.run(app.process_api(download, [None, result[5]], state=state))["data"][0]
        assert saved["url"] and Path(saved["path"]).read_bytes() == archive.read_bytes()
        assert any(Path(call.args[0]) == archive for call in hashed.call_args_list)


def test_zip_download_rechecks_the_run_decisions_and_archive_on_click(image_results):
    _, callbacks, data, directory = image_results
    download = callbacks["export_zip"].fn
    heading = data["id"] + " · heading"
    with pytest.raises(gr.Error, match="ZIP"):
        download(data, heading)
    note, _ = callbacks["export_images"].fn(data, heading, False)
    archive = Path(note["value"]).with_suffix(".zip")
    assert download(data, heading) == str(archive)
    with pytest.raises(gr.Error, match="表示する実行が変わりました"):
        download(data, "another-run · heading")
    for invalid in (None, {"items": data["items"]}, dict(data, items=[{"kind": "record"}])):
        with pytest.raises(gr.Error, match="画像"):
            download(invalid, heading)

    atomic_json(directory / "result.json", dict(data, id="20261011T120001-12345678"))
    with pytest.raises(gr.Error, match="表示する実行が変わりました"):
        download(data, heading)
    atomic_json(directory / "result.json", dict(data, items=[{"kind": "record"}]))
    with pytest.raises(gr.Error, match="画像"):
        download(data, heading)
    atomic_json(directory / "result.json", dict(data, fingerprint="changed"))
    with pytest.raises(gr.Error, match="ZIP"):
        download(data, heading)
    atomic_json(directory / "result.json", data)
    workspace.set_decision(directory, data, [data["id"], "1"], "accepted")
    with pytest.raises(gr.Error, match="ZIP"):
        download(data, heading)
    workspace.set_decision(directory, data, [data["id"], "1"], "unreviewed")
    assert download(data, heading) == str(archive)
    archive.unlink()
    with pytest.raises(gr.Error, match="ZIP"):
        download(data, heading)


def test_result_downloads_aggregate_the_latest_running_decisions_on_click(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace, "history_for", lambda: [])
    monkeypatch.setattr(workspace, "environment_status", lambda: "test")
    with gr.Blocks() as app:
        workspace.build(outputs=tmp_path / "outputs")
    latest = run()
    latest["status"] = "running"
    monkeypatch.setattr(workspace, "_read_run", lambda _: copy.deepcopy(latest))
    exports = {
        function.fn.__name__: function
        for function in app.fns.values()
        if function.fn and function.fn.__name__ in {"export_json", "export_csv_file"}
    }
    assert set(exports) == {"export_json", "export_csv_file"}
    saved_json = exports["export_json"].fn({"id": latest["id"]}, latest["id"] + " · heading")
    assert json.loads(Path(saved_json).read_text(encoding="utf-8")) == latest
    saved_csv = exports["export_csv_file"].fn({"id": latest["id"]}, latest["id"] + " · heading")
    assert "0.8" in Path(saved_csv).read_text(encoding="utf-8-sig")
    with pytest.raises(gr.Error, match="表示する実行が変わりました"):
        exports["export_json"].fn({"id": latest["id"]}, "old-run · heading")
