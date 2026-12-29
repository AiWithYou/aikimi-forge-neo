"""Keep human decisions separate and export only complete, verified snapshots."""

import builtins
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image, PngImagePlugin

from modules_forge.clef import curation
from modules_forge.clef.collection import generation_metadata
from modules_forge.clef.core import ClefError, atomic_json, sha256
from modules_forge.clef.curation import condition_probability, copy_accepted, matching_ids, read_review, set_decision


def run_fixture(tmp_path):
    directory = tmp_path / "run-1"
    (directory / "inputs").mkdir(parents=True)
    items = []
    for i in range(2):
        path = directory / "inputs" / f"{i}.png"
        Image.new("RGB", (12, 16), "blue").save(path)
        items.append(
            {
                "id": str(i),
                "kind": "image",
                "name": "same.png",
                "path": str(path),
                "sha256": sha256(path),
                "status": "done",
                "answers": {"one": {"type": "noul", "noul": 0.8}, "two": {"type": "noul", "noul": 0.75}},
            }
        )
    return directory, {"id": directory.name, "request": {"questions": {}}, "items": items}


def test_export_download_is_tied_to_the_run_and_current_decisions(tmp_path):
    import shutil

    from modules_forge.clef.curation import latest_export

    directory, run = run_fixture(tmp_path)
    set_decision(directory, run, [run["id"], "0"], "accepted")
    exported = copy_accepted(directory, run, False)
    archive = shutil.make_archive(str(exported), "zip", exported)
    atomic_json(directory / "last-export.json", {"directory": exported.relative_to(directory).as_posix()})
    assert latest_export(directory, run, {"0": "accepted"}) == (str(exported), archive)
    assert latest_export(directory, run, {"0": "accepted", "1": "accepted"}) is None
    different = {**run, "id": "run-2"}
    assert latest_export(directory, different, {"0": "accepted"}) is None
    atomic_json(directory / "last-export.json", {"directory": "../elsewhere"})
    assert latest_export(directory, run, {"0": "accepted"}) is None


def test_condition_thresholds_do_not_multiply_or_replace_missing_answers(tmp_path):
    _, run = run_fixture(tmp_path)
    run["items"][1]["answers"].pop("two")
    run["items"].append({"id": "2", "status": "error", "answers": {"one": {"type": "noul", "noul": 1.0}}})
    rules = [{"qid": "one", "target": "true", "minimum": 0.75}, {"qid": "two", "target": "true", "minimum": 0.75}]
    assert matching_ids(run, rules, "すべて") == ["0"]  # 0.8 * 0.75 would incorrectly reject it.
    assert matching_ids(run, rules, "いずれか") == ["0"]  # Missing answers remain unjudged.


def test_choice_and_score_conditions_use_the_requested_probability_mass():
    answer = {"type": "choice", "probabilities": {"a": 0.3, "b": 0.4, "c": 0.3}}
    assert condition_probability(answer, ["a", "b"]) == pytest.approx(0.7)
    answer = {"type": "score", "score": 1.5, "probabilities": {"0": 0.2, "1": 0.1, "2": 0.7}}
    assert condition_probability(answer, "1+") == pytest.approx(0.8)
    assert condition_probability({"type": "noul", "noul": 0.2}, "false") == pytest.approx(0.8)


@pytest.mark.parametrize(
    "probabilities,target,expected",
    [
        ({"0": 0.0001, "1": 0.3, "2": 0.4, "3": 0.3}, "0+", 1.0),
        ({"0": 0.0, "1": 0.2, "2": 0.3, "3": 0.4999}, "0+", 1.0),
        ({"0": 0.0, "1": 0.0001, "2": 0.5, "3": 0.5}, "1+", 1.0),
        ({"0": 0.2, "1": 0.3, "2": 0.4, "3": 0.3}, "0+", None),
    ],
)
def test_rounded_probability_mass_does_not_exclude_valid_images(probabilities, target, expected):
    assert condition_probability({"type": "score", "probabilities": probabilities}, target) == expected


def test_review_survives_worker_updates_and_uses_run_and_item_identity(tmp_path):
    directory, run = run_fixture(tmp_path)
    set_decision(directory, run, ["run-1", "1"], "accepted")
    atomic_json(directory / "result.json", run)
    assert read_review(directory, run)["decisions"]["1"] == "accepted"
    with pytest.raises(ClefError, match="選択"):
        set_decision(directory, run, ["different-run", "1"], "accepted")
    assert "0" not in read_review(directory, run)["decisions"]


def test_concurrent_review_changes_do_not_lose_other_items(tmp_path):
    directory, run = run_fixture(tmp_path)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda item: set_decision(directory, run, [run["id"], item], "accepted"), ["0", "1"]))
    assert len(read_review(directory, run)["decisions"]) == 2


def test_human_can_select_pending_images_while_model_loads(tmp_path):
    directory, run = run_fixture(tmp_path)
    run["items"][0]["status"] = "pending"
    set_decision(directory, run, [run["id"], "0"], "accepted")
    run["items"][0]["status"] = "done"
    atomic_json(directory / "result.json", run)
    assert read_review(directory, run)["decisions"]["0"] == "accepted"


def accepted_run(tmp_path):
    directory, run = run_fixture(tmp_path)
    for item in run["items"]:
        set_decision(directory, run, [run["id"], item["id"]], "accepted")
    return directory, run


def test_copy_preserves_bytes_and_same_names_without_source_changes(tmp_path):
    directory, run = accepted_run(tmp_path)
    target = copy_accepted(directory, run)
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    assert len(list(target.glob("*.png"))) == 2
    assert {row["name"] for row in manifest["items"]} == {"same.png"}
    assert all(sha256(target / row["file"]) == row["sha256"] for row in manifest["items"])
    assert all(sha256(item["path"]) == item["sha256"] for item in run["items"])
    assert copy_accepted(directory, run) != target


def test_copy_treats_missing_kind_as_image(tmp_path):
    directory, run = accepted_run(tmp_path)
    for item in run["items"]:
        del item["kind"]
    target = copy_accepted(directory, run)
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    assert len(list(target.glob("*.png"))) == 2
    assert all(sha256(target / row["file"]) == row["sha256"] for row in manifest["items"])


@pytest.mark.parametrize("with_settings", [False, True])
def test_copy_reads_each_source_once(tmp_path, monkeypatch, with_settings):
    directory, run = accepted_run(tmp_path)
    sources = [Path(item["path"]).resolve() for item in run["items"]]
    opened, reads = [], []
    original_open = io.open

    def track_open(file, mode="r", *args, **kwargs):
        stream = original_open(file, mode, *args, **kwargs)
        if mode == "rb" and Path(file) in sources:
            opened.append(Path(file))
            read = stream.read

            def track_read(size=-1):
                data = read(size)
                reads.append((Path(file), size, len(data)))
                return data

            stream.read = track_read
        return stream

    with monkeypatch.context() as patch:
        patch.setattr(io, "open", track_open)
        patch.setattr(builtins, "open", track_open)
        copy_accepted(directory, run, with_settings)
    assert opened == sources
    assert reads == [(path, path.stat().st_size + 1, path.stat().st_size) for path in sources]


@pytest.mark.parametrize("suffix", [".png", ".webp"])
def test_copy_exports_the_same_settings_as_the_saved_image(tmp_path, suffix):
    directory, run = run_fixture(tmp_path)
    item = run["items"][0]
    source = Path(item["path"]).with_suffix(suffix)
    workflow = {"nodes": [{"id": 12}], "links": [], "version": 0.4}
    prompt = {"12": {"class_type": "KSampler", "inputs": {"seed": 42, "steps": 20}}}
    image = Image.new("RGB", (12, 16))
    if suffix == ".png":
        info = PngImagePlugin.PngInfo()
        info.add_text("workflow", json.dumps(workflow))
        info.add_text("prompt", json.dumps(prompt))
        image.save(source, pnginfo=info)
    else:
        exif = Image.Exif()
        exif[271] = "workflow:" + json.dumps(workflow)
        exif[272] = "prompt:" + json.dumps(prompt)
        image.save(source, exif=exif)
    item.update(path=str(source), name=source.name, sha256=sha256(source))
    set_decision(directory, run, [run["id"], item["id"]], "accepted")
    expected = generation_metadata(source)
    assert expected["workflow"] == workflow and expected["prompt"] == prompt

    target = copy_accepted(directory, run, with_settings=True)
    (row,) = json.loads((target / "manifest.json").read_bytes())["items"]
    for key in ("workflow", "prompt"):
        assert row[key] == f"000000.{key}.json"
        reference = tmp_path / row[key]
        atomic_json(reference, expected[key])
        assert (target / row[key]).read_bytes() == reference.read_bytes()


@pytest.mark.parametrize("problem", ["pending", "record", "outside", "missing"])
def test_copy_checks_all_items_before_reading_images(tmp_path, problem):
    directory, run = accepted_run(tmp_path)
    first, second = run["items"]
    # A hash mismatch on the first image must not mask an invalid selection.
    Path(first["path"]).write_bytes(b"changed")
    message = "コピーできるのは判定済みの画像だけです。"
    if problem == "pending":
        second["status"] = "pending"
    elif problem == "record":
        second["kind"] = "record"
    else:
        path = Path(second["path"])
        if problem == "outside":
            second["path"] = str(path.rename(tmp_path / "outside.png"))
        else:
            path.unlink()
        message = "保存画像がありません、または保存先が不正です。"
    with pytest.raises(ClefError) as raised:
        copy_accepted(directory, run)
    assert str(raised.value) == message
    assert not (directory / "exports").exists()


@pytest.mark.parametrize("oversized", [False, True])
def test_copy_removes_partial_export_on_invalid_source(tmp_path, oversized):
    directory, run = accepted_run(tmp_path)
    source = Path(run["items"][1]["path"])
    if oversized:
        with source.open("ab") as stream:
            stream.truncate(32 * 1024**2 + 1)
        message = "保存画像がありません、または保存先が不正です。"
    else:
        source.write_bytes(b"changed")
        message = "保存画像が変更されています。元画像から自動で補充はしません。"
    with pytest.raises(ClefError) as raised:
        copy_accepted(directory, run, with_settings=True)
    assert str(raised.value) == message
    assert not list((directory / "exports").glob("*"))


def test_copy_verifies_the_written_file_and_removes_corrupt_export(tmp_path, monkeypatch):
    directory, run = accepted_run(tmp_path)

    def check_copy(path):
        if path.name == "000001.png":
            path.write_bytes(b"corrupt")
        return sha256(path)

    monkeypatch.setattr(curation, "sha256", check_copy)
    with pytest.raises(ClefError, match="^コピーした画像のhashが一致しません。書き出しは未完了です。$"):
        copy_accepted(directory, run, with_settings=True)
    assert not list((directory / "exports").glob("*"))


def test_copy_removes_staging_if_publication_is_interrupted(tmp_path, monkeypatch):
    directory, run = accepted_run(tmp_path)
    monkeypatch.setattr(Path, "rename", Mock(side_effect=KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        copy_accepted(directory, run)
    assert not list((directory / "exports").glob("*"))


def test_copy_keeps_an_existing_staging_directory_on_name_collision(tmp_path, monkeypatch):
    directory, run = accepted_run(tmp_path)
    identifier = curation.uuid.uuid4()
    monkeypatch.setattr(curation.uuid, "uuid4", lambda: identifier)
    staging = directory / "exports" / f"preparing-{identifier.hex[:12]}"
    staging.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        copy_accepted(directory, run)
    assert staging.is_dir()
