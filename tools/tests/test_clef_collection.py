"""Folder and record inputs retain identity and never alter their sources."""

import builtins
import hashlib
import io
import json
import os
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image, PngImagePlugin

from modules_forge.clef.collection import (
    generation_metadata,
    inspect_image,
    parse_records,
    scan_folder,
    thumbnail_from_bytes,
    thumbnails,
)
from modules_forge.clef.core import ClefError, canonical_hash, sha256
from modules_forge.clef.service import snapshot_inputs


def image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (12, 16), "blue").save(path)
    return path


@pytest.mark.parametrize("stage", ["inspect", "snapshot"])
def test_image_stage_reads_only_the_source_once(tmp_path, monkeypatch, stage):
    path = image(tmp_path / "source.png").resolve()
    data = path.read_bytes()
    record = {
        "kind": "image",
        "name": "nested/source.png",
        "path": str(path),
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "source_size": [12, 16],
    }
    opened, reads = [], []
    original_open = io.open

    def track_open(file, mode="r", *args, **kwargs):
        stream = original_open(file, mode, *args, **kwargs)
        if mode == "rb" and Path(file).suffix == ".png":
            opened.append(Path(file))
            read = stream.read

            def track_read(size=-1):
                chunk = read(size)
                reads.append((size, len(chunk)))
                return chunk

            stream.read = track_read
        return stream

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "open", track_open)
        patch.setattr(io, "open", track_open)
        if stage == "inspect":
            assert inspect_image(path, record["name"]) == record
        else:
            (item,) = snapshot_inputs([record], tmp_path / "run")
            assert item["sha256"] == record["sha256"]
    assert opened == [path]
    assert reads == [(len(data) + 1, len(data))]


@pytest.mark.parametrize("stage", ["inspect", "snapshot"])
@pytest.mark.parametrize("condition", ["missing", "oversized", "growing"])
def test_image_size_limit_before_and_during_read(tmp_path, monkeypatch, stage, condition):
    path = tmp_path / "source.png"
    if condition != "missing":
        image(path)
    original_open = Path.open

    def enlarge():
        with original_open(path, "ab") as stream:
            stream.truncate(32 * 1024**2 + 1)

    def open_file(file, mode="r", *args, **kwargs):
        if file == path and mode == "rb":
            assert condition == "growing"
            enlarge()
        return original_open(file, mode, *args, **kwargs)

    if condition == "oversized":
        enlarge()
    monkeypatch.setattr(Path, "open", open_file)
    if stage == "inspect":
        with pytest.raises(ClefError, match="^ファイルがないか、32MiBを超えています。$"):
            inspect_image(path)
    else:
        with pytest.raises(ClefError, match=r"^画像がないか、32MBを超えています: source\.png$"):
            snapshot_inputs([path], tmp_path / "run")
        assert not (tmp_path / "run" / "inputs").exists()


def test_image_read_follows_file_growth_within_limit(tmp_path, monkeypatch):
    path = image(tmp_path / "source.png")
    original_open = Path.open
    extra = b"0" * 16

    def open_file(file, mode="r", *args, **kwargs):
        if file == path and mode == "rb":
            with original_open(path, "ab") as stream:
                stream.write(extra)
        return original_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_file)
    item = inspect_image(path)
    assert item["bytes"] == path.stat().st_size
    assert item["bytes"] <= 32 * 1024**2


def test_image_byte_and_pixel_limits_are_inclusive(tmp_path):
    path = tmp_path / "limit.png"
    Image.new("1", (8000, 5000)).save(path)
    with path.open("ab") as stream:
        stream.truncate(32 * 1024**2)
    item = inspect_image(path)
    assert item["bytes"] == 32 * 1024**2
    assert item["source_size"] == [8000, 5000]


@pytest.mark.parametrize("error", [OSError, ValueError, Image.DecompressionBombError])
def test_inspect_image_propagates_pillow_errors(tmp_path, monkeypatch, error):
    path = image(tmp_path / "source.png")
    problem = error("unreadable")
    monkeypatch.setattr(Image, "open", Mock(side_effect=problem))
    with pytest.raises(error) as raised:
        inspect_image(path)
    assert raised.value is problem


def test_folder_scan_preserves_relative_names_and_explicit_recursion(tmp_path):
    image(tmp_path / "z.png")
    image(tmp_path / "nested" / "z.png")
    (tmp_path / "notes.txt").write_text("note")
    (tmp_path / "broken.png").write_text("broken")
    top = scan_folder(str(tmp_path))
    assert [item["name"] for item in top["items"]] == ["z.png"]
    assert len(top["skipped"]) == 2
    recursive = scan_folder(f'"{tmp_path}"', recursive=True)
    assert [item["name"] for item in recursive["items"]] == ["nested/z.png", "z.png"]
    assert len({item["id"] for item in recursive["items"]}) == 2


def test_scan_and_snapshot_do_not_silently_stop_at_64_images(tmp_path):
    folder = tmp_path / "source"
    for i in range(65):
        image(folder / f"{i:03d}.png")
    scanned = scan_folder(str(folder))
    assert len(scanned["items"]) == 65
    snapshots = snapshot_inputs(scanned["items"], tmp_path / "run")
    assert len(snapshots) == 65
    assert snapshots[-1]["name"] == "064.png"


@pytest.mark.parametrize("path", ["", ".", "relative/folder"])
def test_folder_path_must_be_explicit_and_absolute(path):
    with pytest.raises(ClefError, match="絶対"):
        scan_folder(path)


def test_folder_link_outside_root_is_reported_without_opening_the_image(tmp_path, monkeypatch):
    folder = tmp_path / "source"
    folder.mkdir()
    outside = image(tmp_path / "outside.png")
    try:
        (folder / "linked.png").symlink_to(outside)
    except OSError:
        pytest.skip("Windows symlink permission unavailable")
    inspect = Mock()
    monkeypatch.setattr("modules_forge.clef.collection.inspect_image", inspect)
    scanned = scan_folder(str(folder))
    inspect.assert_not_called()
    assert not scanned["items"]
    assert scanned["skipped"] == [{"name": "linked.png", "reason": "フォルダ外へのリンク"}]


def test_source_changed_after_scan_cannot_become_a_different_fixed_input(tmp_path):
    path = image(tmp_path / "source" / "nested" / "one.png")
    scanned = scan_folder(str(tmp_path / "source"), recursive=True)
    Image.new("RGB", (12, 16), "red").save(path)
    with pytest.raises(ClefError) as raised:
        snapshot_inputs(scanned["items"], tmp_path / "run")
    assert str(raised.value) == "nested/one.png: 読み込み後に画像が変更されました。フォルダを読み直してください。"
    assert not (tmp_path / "run" / "inputs").exists()


def test_record_formats_are_explicit_and_have_individual_snapshots(tmp_path):
    rows = parse_records('[{"id":"A", "body":"請求が違います"}, {"body":"接続できない"}]', "array")
    snapshots = snapshot_inputs(rows, tmp_path / "run")
    assert len(snapshots) == 2 and all(item["kind"] == "record" for item in snapshots)
    assert json.loads(open(snapshots[0]["path"], encoding="utf-8").read())["state"] == rows[0]["state"]
    assert snapshots[0]["sha256"] == canonical_hash(rows[0]["state"])
    assert len(parse_records("一件目\n\n二件目", "lines")) == 2
    with pytest.raises(ClefError, match="2行"):
        parse_records('{"body":"ok"}\ninvalid', "jsonl")


def test_whole_text_keeps_newlines_and_only_splits_when_requested():
    body = "冒頭の文章。\n続く説明。\n \n別の段落。\n結び。"
    assert [item["state"] for item in parse_records(body, "text")] == [body]
    assert [item["state"] for item in parse_records(body, "lines")] == [
        "冒頭の文章。",
        "続く説明。",
        "別の段落。",
        "結び。",
    ]
    assert [item["state"] for item in parse_records(body, "paragraphs")] == [
        "冒頭の文章。\n続く説明。",
        "別の段落。\n結び。",
    ]
    assert len(parse_records(body.replace("\n", "\r\n"), "paragraphs")) == 2


@pytest.mark.parametrize(
    "value",
    [
        {"body": "任意のJSON", "nested": [1, False, None]},
        [1, {"body": "全文で1件"}],
        [],
        {},
        "",
        "文章",
        0,
        -1.5,
        False,
        None,
    ],
)
def test_any_json_value_can_be_one_record_without_automatic_array_splitting(value):
    items = parse_records(json.dumps(value, ensure_ascii=False), "json")
    assert len(items) == 1 and items[0]["state"] == value


def test_bulk_json_boundaries_are_explicit_and_invalid_data_is_rejected():
    value = '[{"id":"a"}, {"id":"b"}]'
    assert len(parse_records(value, "json")) == 1
    assert [item["name"] for item in parse_records(value, "array")] == ["a", "b"]
    assert [item["state"] for item in parse_records('null\n\nfalse\n{"id":"c"}', "jsonl")] == [None, False, {"id": "c"}]
    with pytest.raises(ClefError, match="配列"):
        parse_records('{"id":"a"}', "array")
    with pytest.raises(ClefError, match="ありません"):
        parse_records("[]", "array")
    for invalid in ('{"a":}', "NaN", "Infinity", "1e400"):
        with pytest.raises(ClefError):
            parse_records(invalid, "json")
    with pytest.raises(ClefError, match="60,000"):
        parse_records("a" * 60_001, "text")


@pytest.mark.parametrize("suffix", [".png", ".jpg"])
def test_generation_metadata_and_preview_match_the_original_file(tmp_path, suffix):
    path = tmp_path / f"settings{suffix}"
    prompt = {"12": {"inputs": {"seed": 42, "steps": 20}}}
    workflow = {"nodes": [{"id": 12}]}
    original = Image.new("RGBA", (640, 320), "blue")
    original.paste("red", (0, 0, 160, 320))
    exif = Image.Exif()
    exif[274] = 6
    if suffix == ".png":
        info = PngImagePlugin.PngInfo()
        info.add_text("prompt", json.dumps(prompt))
        info.add_text("workflow", json.dumps(workflow))
        original.save(path, pnginfo=info, exif=exif)
    else:
        exif[272] = "prompt:" + json.dumps(prompt)
        exif[271] = "workflow:" + json.dumps(workflow)
        original.convert("RGB").save(path, exif=exif)

    data = path.read_bytes()
    expected = generation_metadata(path=path)
    assert expected == {"prompt": prompt, "workflow": workflow, "settings": {"seed": "42", "steps": "20"}, "errors": []}
    assert generation_metadata(os.fsencode(path)) == expected
    assert generation_metadata(io.BytesIO(data)) == expected
    assert generation_metadata(data) == expected
    reference = thumbnails({"items": [{"path": str(path), "name": path.name}]})[0][0]
    preview = thumbnail_from_bytes(data)
    assert preview.mode == reference.mode == "RGB"
    assert preview.size == reference.size == (150, 300)
    assert preview.tobytes() == reference.tobytes()


def test_webp_comfyui_metadata_keeps_workflow_and_api_prompt_separate(tmp_path):
    prompt = {"12": {"class_type": "KSampler", "inputs": {"seed": 42, "steps": 20}}}
    workflow = {"nodes": [{"id": 12}], "links": [], "version": 0.4}
    path = tmp_path / "metadata.webp"
    exif = Image.Exif()
    exif[272] = "prompt:" + json.dumps(prompt)
    exif[271] = "workflow:" + json.dumps(workflow)
    Image.new("RGB", (12, 16)).save(path, exif=exif)
    before = sha256(path)
    metadata = generation_metadata(path)
    assert metadata["prompt"] == prompt and metadata["workflow"] == workflow
    assert metadata["settings"]["seed"] == "42"
    assert sha256(path) == before
    assert generation_metadata(image(tmp_path / "plain.png"))["workflow"] is None
