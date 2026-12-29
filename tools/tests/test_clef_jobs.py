"""Cancellation, partial results and GPU ownership do not depend on the GUI."""

import json
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from modules_forge.clef.collection import inspect_image
from modules_forge.clef.core import TEMPLATES, ClefError, atomic_json, read_result
from modules_forge.clef.service import Job, Studio, snapshot_inputs
from tools.clef_worker import process_run

MODEL_IDENTITY = {"path": "fixture-bundle", "sha256": "fixture-model-content"}


@pytest.fixture(autouse=True)
def selected_model_fixture(monkeypatch):
    monkeypatch.setattr("modules_forge.clef.service.checkpoint_identity", lambda *args: MODEL_IDENTITY.copy())


@pytest.fixture
def journal_writers(monkeypatch):
    """Keep streams alive so automatic cleanup cannot hide a missing close."""
    writers = []
    original_open = Path.open

    def track_open(path, mode="r", *args, **kwargs):
        stream = original_open(path, mode, *args, **kwargs)
        if path.name == "results.jsonl" and "a" in mode:
            writers.append(stream)
        return stream

    monkeypatch.setattr(Path, "open", track_open)
    return writers


def request():
    return {
        "profile": "flash-int8",
        "model_identity": MODEL_IDENTITY.copy(),
        "questions": TEMPLATES["画像の評価"],
        "state": "evaluate",
        "max_pixels": 262144,
        "max_length": 4096,
    }


def image(tmp_path, name):
    target = tmp_path / name
    Image.new("RGB", (32, 32), "red").save(target)
    return str(target)


def test_snapshots_keep_duplicate_names_distinct_and_original_bytes(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    first, second = image(a, "same.png"), image(b, "same.png")
    Image.new("RGB", (32, 32), "blue").save(second)
    items = snapshot_inputs([first, second], tmp_path / "run")
    assert len(items) == 2 and items[0]["path"] != items[1]["path"]
    assert items[0]["sha256"] != items[1]["sha256"]
    assert Path(items[0]["path"]).read_bytes() == Path(first).read_bytes()


@pytest.mark.parametrize("suffix", ["png", "jpg", "webp", "bmp"])
def test_snapshot_stores_the_verified_bytes_and_digest(tmp_path, suffix):
    path = Path(image(tmp_path, f"source.{suffix}"))
    record = inspect_image(path)
    item = snapshot_inputs([record], tmp_path / "run")[0]
    assert Path(item["path"]).read_bytes() == path.read_bytes()
    assert item["sha256"] == record["sha256"]


@pytest.mark.parametrize("format_name, size", [("GIF", (32, 32)), ("PNG", (8000, 5001))])
def test_unsupported_images_are_rejected_before_writing_inputs(tmp_path, format_name, size):
    path = tmp_path / "image.png"
    Image.new("1", size).save(path, format=format_name)
    message = "PNG/JPEG/WebP/BMP、40メガピクセルまで対応します。"
    with pytest.raises(ClefError) as raised:
        inspect_image(path)
    assert str(raised.value) == message
    with pytest.raises(ClefError) as raised:
        snapshot_inputs([path], tmp_path / "run")
    assert str(raised.value) == f"image.png: 画像を読み込めません。{message}"
    assert not (tmp_path / "run" / "inputs").exists()


@pytest.mark.parametrize("truncated", [False, True])
def test_corrupt_images_are_refused_before_start(tmp_path, truncated):
    corrupt = tmp_path / "image.png"
    if truncated:
        image(tmp_path, corrupt.name)
        corrupt.write_bytes(corrupt.read_bytes()[:-12])
    else:
        corrupt.write_text("not an image")
    with pytest.raises(OSError):
        inspect_image(corrupt)
    with pytest.raises(ClefError, match=r"^image\.png: 画像を読み込めません。"):
        snapshot_inputs([str(corrupt)], tmp_path / "run")
    assert not (tmp_path / "run" / "inputs").exists()


def test_job_manifest_scope_ends_before_dependencies_snapshots_and_launch(tmp_path, monkeypatch):
    from modules_forge.clef import local_source, service

    def outside_scope():
        assert local_source._MANIFEST.get() is None

    def snapshot(paths, directory):
        outside_scope()
        return snapshot_inputs(paths, directory)

    def launch(result, directory, python, owner):
        outside_scope()
        atomic_json(directory / "result.json", {**result, "status": "cancelled"})
        return result["id"]

    root = tmp_path.resolve()
    studio = Studio(root, root / "outputs")
    studio._installed = lambda _: "python"
    studio._dependencies = outside_scope
    studio._launch = launch
    monkeypatch.setattr(service, "snapshot_inputs", snapshot)
    identifier = studio.start(request(), [], "owner")
    assert studio.resume(identifier, "owner") == identifier


def test_batch_stop_keeps_first_result_and_marks_remaining(tmp_path, journal_writers):
    tmp_path = tmp_path.resolve()
    items = snapshot_inputs([image(tmp_path, "one.png"), image(tmp_path, "two.png")], tmp_path / "run")
    directory = tmp_path / "run"
    atomic_json(directory / "request.json", request())
    atomic_json(directory / "result.json", {"request": request(), "items": items, "status": "running"})

    def decide(*args):
        (directory / "cancel").touch()
        return {"answers": {"text": {"type": "noul", "noul": 0.8}}, "usage": {"input_tokens": 10, "output_tokens": 0}}

    result = process_run(directory, SimpleNamespace(decide=decide))
    assert result["status"] == "partial"
    assert [x["status"] for x in result["items"]] == ["done", "cancelled"]
    assert len(journal_writers) == 1 and journal_writers[0].closed
    assert (directory / "results.csv").is_file()


def test_batch_publishes_each_item_without_serializing_the_full_batch_again(tmp_path, monkeypatch, journal_writers):
    import modules_forge.clef.service as service
    import tools.clef_worker as worker
    from modules_forge.clef.collection import parse_records

    tmp_path = tmp_path.resolve()
    directory = tmp_path / "run"
    count = 32
    items = snapshot_inputs(parse_records("\n".join(f"record {index}" for index in range(count)), "lines"), directory)
    atomic_json(directory / "request.json", request())
    atomic_json(directory / "result.json", {"request": request(), "items": items, "status": "running"})
    studio = Studio(tmp_path / "runtime", tmp_path / "outputs")
    studio.jobs["run"] = service.Job("owner", directory, Mock())
    serialized_items = []
    original = worker.atomic_json
    calls = []

    def check_progress():
        visible = studio.status("run", "owner")["result"]
        assert visible == read_result(directory)
        assert sum(item["status"] == "done" for item in visible["items"]) == len(calls)

    def save(path, value):
        assert all(writer.closed for writer in journal_writers)
        check_progress()
        serialized_items.append(len(value.get("items", [])))
        return original(path, value)

    def decide(value):
        if not calls:
            assert not journal_writers
        check_progress()
        calls.append(value["state"])
        return {"answers": {}, "usage": {"input_tokens": 2}}

    monkeypatch.setattr(worker, "atomic_json", save)
    result = process_run(directory, SimpleNamespace(decide=decide))
    assert result["status"] == "complete" and len(calls) == count
    assert len(journal_writers) == 1
    assert sum(serialized_items) == count, "Only the final aggregate may serialize all items"
    assert len((directory / "results.jsonl").read_text(encoding="utf-8").splitlines()) == count
    assert json.loads((directory / "result.json").read_text(encoding="utf-8")) == result
    studio.jobs.clear()


def test_resume_without_pending_items_does_not_open_or_create_a_journal(tmp_path, journal_writers):
    directory = tmp_path.resolve() / "run"
    item = {**snapshot_inputs([], directory)[0], "status": "done", "answers": {}}
    initial = {"request": request(), "items": [item], "status": "complete"}
    atomic_json(directory / "request.json", initial["request"])
    atomic_json(directory / "result.json", initial)
    runner = Mock()

    assert process_run(directory, runner) == initial
    runner.decide.assert_not_called()
    assert not journal_writers
    assert not (directory / "results.jsonl").exists()


@pytest.mark.parametrize(
    ("saved", "cache"),
    [(Path("fixture-cache"), {"status": "ready", "path": "fixture-cache"}), (None, {"status": "not-applicable"})],
)
def test_resident_worker_publishes_one_complete_result_with_model_and_cache(tmp_path, monkeypatch, saved, cache):
    import tools.clef_worker as worker

    directory = tmp_path.resolve() / "run"
    value = request()
    item = snapshot_inputs([], directory)[0]
    atomic_json(directory / "request.json", value)
    atomic_json(directory / "result.json", {"request": value, "items": [item], "status": "running"})
    decision = {"answers": {}, "usage": {"input_tokens": 2}}
    runner = SimpleNamespace(saved=saved, decide=lambda _: decision)
    monkeypatch.setattr(worker, "checkpoint_identity", lambda *args: MODEL_IDENTITY.copy())
    monkeypatch.setattr(worker, "_KEY", (MODEL_IDENTITY["path"], MODEL_IDENTITY["sha256"], value["profile"]))
    monkeypatch.setattr(worker, "_RUNNER", runner)
    monkeypatch.setattr(worker, "time", SimpleNamespace(perf_counter=lambda: 0.0))
    published = []

    def save(path, data):
        atomic_json(path, data)
        if path == directory / "result.json":
            published.append(json.loads(path.read_text(encoding="utf-8")))

    monkeypatch.setattr(worker, "atomic_json", save)
    worker.resident_run({"root": str(directory.parent), "job_dir": str(directory)})
    expected = {
        "request": value,
        "items": [{**item, **decision, "status": "done", "seconds": 0.0}],
        "status": "complete",
        "loading": {"seconds": 0, "reused": True},
        "seconds": 0.0,
        "model": MODEL_IDENTITY,
        "quantized_cache": cache,
    }
    assert published == [expected]


def test_partial_result_reader_ignores_an_unfinished_utf8_journal_tail(tmp_path):
    directory = tmp_path / "run"
    atomic_json(directory / "result.json", {"status": "running", "items": [{"id": "0", "status": "pending"}]})
    completed = {"item": {"id": "0", "status": "done", "answers": {}}, "seconds": 0.5}
    (directory / "results.jsonl").write_bytes(json.dumps(completed).encode() + b"\n" + b'{"name":"\xe6\x97')
    result = read_result(directory)
    assert result["items"][0]["status"] == "done" and result["seconds"] == 0.5


@pytest.fixture
def poll(tmp_path):
    studio = Studio(tmp_path / "runtime", tmp_path / "outputs")
    studio.jobs["run"] = Job("owner", tmp_path, Mock())
    items = [{"id": str(i), "status": "pending"} for i in range(2)]
    atomic_json(tmp_path / "result.json", {"status": "running", "items": items})
    (tmp_path / "results.jsonl").touch()
    yield lambda: studio.status("run", "owner")["result"]
    studio.jobs.clear()


def journal_line(index):
    item = {"id": str(index), "name": f"画像{index}", "status": "done", "answers": {"q": {"noul": 0.8}}}
    return json.dumps({"item": item, "seconds": index + 1}, ensure_ascii=False).encode() + b"\n"


def test_running_status_reads_base_and_each_appended_record_once(tmp_path, poll, monkeypatch):
    count = 300
    base, journal = tmp_path / "result.json", tmp_path / "results.jsonl"
    watched = {base.resolve(), journal.resolve()}
    items = [{"id": str(i), "status": "pending"} for i in range(count)]
    atomic_json(base, {"status": "running", "items": items})
    original_open, loads = Path.open, json.loads
    bytes_read = parsed = 0

    def track_open(path, mode="r", *args, **kwargs):
        stream = original_open(path, mode, *args, **kwargs)
        if "r" in mode and path.resolve() in watched:
            read = stream.read

            def track_read(*args, **kwargs):
                nonlocal bytes_read
                start = stream.tell()
                value = read(*args, **kwargs)
                bytes_read += stream.tell() - start
                return value

            stream.read = track_read
        return stream

    def track_loads(data):
        nonlocal parsed
        value = loads(data)
        if "item" in value:
            parsed += 1
        return value

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", track_open)
        patch.setattr(json, "loads", track_loads)
        for i in range(count):
            with journal.open("ab") as stream:
                stream.write(journal_line(i))
            result = poll()
            assert result["seconds"] == i + 1
    assert result == read_result(tmp_path)
    assert (bytes_read, parsed) == (base.stat().st_size + journal.stat().st_size, count)


def test_running_status_waits_for_newline_even_across_split_utf8(tmp_path, poll):
    journal = tmp_path / "results.jsonl"
    line = journal_line(1)
    split = line.index("画".encode()) + 1
    journal.write_bytes(journal_line(0) + line[:split])
    assert poll()["seconds"] == 1
    with journal.open("ab") as stream:
        stream.write(line[split:-1])
    assert poll()["seconds"] == 1
    with journal.open("ab") as stream:
        stream.write(b"\n")
    assert poll() == read_result(tmp_path)
    assert poll()["items"][1]["name"] == "画像1"


@pytest.mark.parametrize("change", ["shrink", "replace", "remove"])
def test_running_status_invalidates_changed_journal(tmp_path, poll, change):
    journal = tmp_path / "results.jsonl"
    journal.write_bytes(journal_line(0) + journal_line(1))
    assert poll()["seconds"] == 2
    if change == "shrink":
        journal.write_bytes(journal_line(0))
    elif change == "replace":
        replacement = tmp_path / "replacement"
        replacement.write_bytes(journal_line(1) + journal_line(0))
        replacement.replace(journal)
    else:
        journal.unlink()
    assert poll() == read_result(tmp_path)


def test_running_status_follows_replaced_base_and_published_result(tmp_path, poll):
    base, journal = tmp_path / "result.json", tmp_path / "results.jsonl"
    journal.write_bytes(journal_line(0))
    assert poll()["items"][0]["status"] == "done"
    atomic_json(base, {"status": "running", "items": [{"id": "0"}], "id": "resumed"})
    assert poll() == read_result(tmp_path)
    complete = {"status": "complete", "items": [{"id": "0", "status": "done"}]}
    atomic_json(base, complete)
    journal.unlink()
    journal.mkdir()  # A published result must be readable even if the journal cannot be opened.
    assert poll() == complete


def test_running_status_isolates_snapshots_and_refreshes_loading(tmp_path, poll):
    loading = tmp_path / "loading.json"
    (tmp_path / "results.jsonl").write_bytes(journal_line(0))
    assert "loading" not in poll()
    atomic_json(loading, {"seconds": 3})
    result = poll()
    assert result["loading"] == {"seconds": 3}
    result["status"] = "failed"
    result["items"][0]["answers"]["q"]["noul"] = 0
    result["items"][1]["status"] = "cancelled"
    result["items"].clear()
    result["loading"].clear()
    assert poll() == read_result(tmp_path)
    atomic_json(loading, {"seconds": 4})
    assert poll()["loading"] == {"seconds": 4}
    loading.unlink()
    assert "loading" not in poll()


def test_resume_recovers_journal_results_and_does_not_repeat_completed_inference(tmp_path, monkeypatch):
    import modules_forge.clef.service as service
    from modules_forge.clef.core import PREPROCESSING_VERSION, fingerprint

    identifier = "20261011T120000-12345678"
    directory = tmp_path / "outputs" / identifier
    items = snapshot_inputs([image(tmp_path, "one.png"), image(tmp_path, "two.png")], directory)
    result = {
        "id": identifier,
        "status": "running",
        "request": request(),
        "items": items,
        "preprocessing": PREPROCESSING_VERSION,
        "fingerprint": fingerprint(request(), items),
    }
    atomic_json(directory / "result.json", result)
    completed = {"item": {**items[0], "status": "done", "answers": {}, "usage": {}}, "seconds": 0.5}
    (directory / "results.jsonl").write_bytes(json.dumps(completed).encode() + b"\n" + b'{"unfinished":')
    calls = []
    runner = SimpleNamespace(decide=lambda *args: calls.append(args) or {"answers": {}, "usage": {}})
    worker = Mock(result=Mock(return_value={"ok": True}))
    worker.start.side_effect = lambda python, script, env, payload, log: process_run(payload["job_dir"], runner)
    lease = Mock(acquire=Mock(return_value=True))
    studio = Studio(
        tmp_path / "runtime", tmp_path / "outputs", ownership_factory=lambda: lease, worker_factory=lambda *a: worker
    )
    studio._installed = lambda _: "python"
    monkeypatch.setattr(service, "execution_stopped", lambda _: True)
    assert studio.resume(identifier, "owner") == identifier
    assert studio.jobs[identifier].done.wait(5)
    assert len(calls) == 1 and studio.status(identifier, "owner")["result"]["status"] == "complete"
    assert len((directory / "results.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    studio.shutdown()


def test_worker_failure_aggregates_previously_published_items_before_releasing_gpu(tmp_path, journal_writers):
    tmp_path = tmp_path.resolve()
    count = []

    def decide(*args):
        count.append(True)
        if len(count) == 2:
            raise SystemExit("worker exited")
        return {"answers": {"text": {"type": "noul", "noul": 0.8}}, "usage": {"input_tokens": 2}}

    worker = Mock()
    worker.start.side_effect = lambda python, script, env, payload, log: process_run(
        payload["job_dir"], SimpleNamespace(decide=decide)
    )
    lease = Mock(acquire=Mock(return_value=True))
    studio = Studio(
        tmp_path / "runtime", tmp_path / "outputs", ownership_factory=lambda: lease, worker_factory=lambda *a: worker
    )
    studio._installed = lambda _: "python"
    identifier = studio.start(request(), [image(tmp_path, "one.png"), image(tmp_path, "two.png")], "owner")
    assert studio.jobs[identifier].done.wait(5)
    result = studio.status(identifier, "owner")["result"]
    assert result["status"] == "partial"
    assert [item["status"] for item in result["items"]] == ["done", "failed"]
    assert result["items"][0]["answers"]["text"]["noul"] == 0.8
    assert len(journal_writers) == 1 and journal_writers[0].closed
    assert (studio.jobs[identifier].directory / "results.csv").is_file()
    lease.release.assert_called_once()
    studio.shutdown()


def test_item_error_does_not_mark_success_or_lose_following_items(tmp_path):
    directory = tmp_path / "run"
    items = snapshot_inputs([image(tmp_path, "one.png"), image(tmp_path, "two.png")], directory)
    atomic_json(directory / "request.json", request())
    atomic_json(directory / "result.json", {"request": request(), "items": items, "status": "running"})
    decide = Mock(
        side_effect=[ValueError("bad input"), {"answers": {}, "usage": {"input_tokens": 4, "output_tokens": 0}}]
    )
    result = process_run(directory, SimpleNamespace(decide=decide))
    assert result["status"] == "partial"
    assert result["items"][0]["status"] == "error" and result["items"][1]["status"] == "done"


def test_worker_uses_each_fixed_record_and_keeps_completed_items_on_resume(tmp_path):
    from modules_forge.clef.collection import parse_records

    directory = tmp_path / "run"
    items = snapshot_inputs(parse_records("請求が違う\n接続できない", "lines"), directory)
    items[0].update(status="done", answers={"text": {"type": "noul", "noul": 0.9}}, seconds=1.0)
    items[1]["status"] = "pending"
    atomic_json(directory / "request.json", request())
    atomic_json(directory / "result.json", {"request": request(), "items": items, "status": "running"})
    decide = Mock(return_value={"answers": {}, "usage": {"input_tokens": 2, "output_tokens": 0}})
    result = process_run(directory, SimpleNamespace(decide=decide))
    assert decide.call_count == 1
    assert decide.call_args.args[0]["state"] == "接続できない"
    assert result["items"][0]["answers"]["text"]["noul"] == 0.9
    assert result["status"] == "complete"


def test_studio_refuses_other_owner_and_busy_gpu(tmp_path):
    lease = Mock(engine="", acquire=Mock(return_value=False))
    studio = Studio(tmp_path / "runtime", tmp_path / "outputs", ownership_factory=lambda: lease)
    studio._installed = lambda _: str(tmp_path / "python")
    with pytest.raises(ClefError, match="GPU"):
        studio.start(request(), [image(tmp_path, "one.png")], "owner")
    assert not list((tmp_path / "outputs").iterdir())
    with pytest.raises(ClefError):
        studio.status("unknown", "other")


def test_input_failure_removes_only_its_unstarted_directory(tmp_path):
    lease = Mock(acquire=Mock(return_value=True))
    outputs = tmp_path / "outputs"
    existing = outputs / "keep"
    existing.mkdir(parents=True)
    (existing / "keep.txt").write_text("saved")
    bad = tmp_path / "bad.png"
    bad.write_text("broken")
    studio = Studio(tmp_path / "runtime", outputs, ownership_factory=lambda: lease, worker_factory=Mock())
    studio._installed = lambda _: "python"
    with pytest.raises(ClefError, match="読み込めません"):
        studio.start(request(), [image(tmp_path, "one.png"), str(bad)], "owner")
    assert list(outputs.iterdir()) == [existing]
    lease.acquire.assert_not_called()


def test_interrupted_execution_needs_both_exact_processes_to_have_stopped(tmp_path, monkeypatch):
    import modules_forge.clef.service as service

    directory = tmp_path / "run"
    atomic_json(directory / "execution.json", {"pid": 101, "created": 1.0})
    atomic_json(directory / "worker-process.json", {"pid": 102, "created": 2.0})
    active = {101}
    monkeypatch.setattr(service, "process_stopped", lambda data: data["pid"] not in active)
    assert not service.execution_stopped(directory)
    active.clear()
    assert service.execution_stopped(directory)
    (directory / "worker-process.json").unlink()
    assert not service.execution_stopped(directory)


def test_final_status_cannot_freeze_a_result_read_before_completion(tmp_path, monkeypatch):
    directory = tmp_path / "run"
    atomic_json(directory / "result.json", {"status": "running", "items": []})
    (directory / "results.jsonl").touch()
    job = Job("owner", directory, Mock())
    studio = Studio(tmp_path / "runtime", tmp_path / "outputs")
    studio.jobs["run"] = job
    original = Path.read_text

    def read_with_completion(path, *args, **kwargs):
        value = original(path, *args, **kwargs)
        if path.name == "result.json":
            atomic_json(path, {"status": "partial", "items": []})
            job.done.set()
        return value

    monkeypatch.setattr(Path, "read_text", read_with_completion)
    info = studio.status("run", "owner")
    assert not (info["done"] and info["result"]["status"] == "running")
    reread = Mock(wraps=read_result)
    monkeypatch.setattr("modules_forge.clef.service.read_result", reread)
    final = studio.status("run", "owner")
    assert final["done"] and final["result"] == {"status": "partial", "items": []}
    assert reread.call_count == 1 and reread.call_args.args[0].resolve() == directory.resolve()


def test_process_receipt_rejects_nonfinite_or_boolean_identity():
    import os

    from modules_forge.clef.service import process_stopped

    assert not process_stopped({"pid": os.getpid(), "created": float("nan")})
    assert not process_stopped({"pid": True, "created": 1.0})


def test_worker_failure_closes_process_before_releasing_gpu(tmp_path):
    events = []
    worker = Mock()
    worker.start.return_value = False
    worker.result.side_effect = RuntimeError("worker failed")
    worker.close.side_effect = lambda: events.append("closed")
    lease = Mock(engine="", acquire=Mock(return_value=True))
    lease.release.side_effect = lambda: events.append("released")
    studio = Studio(
        tmp_path / "runtime",
        tmp_path / "outputs",
        ownership_factory=lambda: lease,
        worker_factory=lambda *a: worker,
        release_vram=lambda: None,
    )
    studio._installed = lambda _: "python"
    identifier = studio.start(request(), [image(tmp_path, "one.png")], "owner")
    assert studio.jobs[identifier].done.wait(5)
    assert events == ["closed", "released"]
    assert studio.status(identifier, "owner")["status"] == "failed"
    with pytest.raises(ClefError):
        studio.cancel(identifier, "other")


def test_failed_stop_keeps_gpu_lease_until_shutdown_can_confirm_exit(tmp_path):
    worker = Mock()
    worker.result.side_effect = RuntimeError("worker failed")
    worker.close.side_effect = RuntimeError("not confirmed")
    lease = Mock(engine="", acquire=Mock(return_value=True))
    studio = Studio(
        tmp_path / "runtime",
        tmp_path / "outputs",
        ownership_factory=lambda: lease,
        worker_factory=lambda *a: worker,
        release_vram=lambda: None,
    )
    studio._installed = lambda _: "python"
    identifier = studio.start(request(), [image(tmp_path, "one.png")], "owner")
    assert studio.jobs[identifier].done.wait(5)
    lease.release.assert_not_called()
    worker.close.side_effect = None
    studio.shutdown()
    lease.release.assert_called_once()


def test_shutdown_during_startup_does_not_spawn_after_releasing_gpu(tmp_path):
    entered, proceed = threading.Event(), threading.Event()

    def release():
        entered.set()
        assert proceed.wait(3)

    worker = Mock()
    lease = Mock(engine="", acquire=Mock(return_value=True))
    studio = Studio(
        tmp_path / "runtime",
        tmp_path / "outputs",
        ownership_factory=lambda: lease,
        worker_factory=lambda *args: worker,
        release_vram=release,
    )
    studio._installed = lambda _: "python"
    identifier = studio.start(request(), [image(tmp_path, "one.png")], "owner")
    assert entered.wait(3)
    closer = threading.Thread(target=studio.shutdown)
    closer.start()
    try:
        assert not lease.release.called
    finally:
        proceed.set()
        closer.join(5)
        studio.jobs[identifier].done.wait(5)
    assert not worker.start.called
    lease.release.assert_called_once()


def test_thread_start_failure_records_failure_and_does_not_leave_a_busy_job(tmp_path, monkeypatch):
    lease = Mock(engine="", acquire=Mock(return_value=True))
    studio = Studio(
        tmp_path / "runtime",
        tmp_path / "outputs",
        ownership_factory=lambda: lease,
        worker_factory=Mock(),
        release_vram=lambda: None,
    )
    studio._installed = lambda _: "python"
    monkeypatch.setattr(threading.Thread, "start", Mock(side_effect=RuntimeError("no thread")))
    with pytest.raises(RuntimeError, match="no thread"):
        studio.start(request(), [image(tmp_path, "one.png")], "owner")
    job = next(iter(studio.jobs.values()))
    assert job.done.is_set() and not job.lease_held
    assert json.loads((job.directory / "result.json").read_text(encoding="utf-8"))["status"] == "failed"
    lease.release.assert_called_once()


def test_worker_phase_is_visible_until_the_job_finishes(tmp_path):
    worker = Mock(result=Mock(return_value=None))
    lease = Mock(engine="", acquire=Mock(return_value=True))
    studio = Studio(
        tmp_path / "runtime",
        tmp_path / "outputs",
        ownership_factory=lambda: lease,
        worker_factory=lambda *args: worker,
        release_vram=lambda: None,
    )
    studio._installed = lambda _: "python"
    identifier = studio.start(request(), [image(tmp_path, "one.png")], "owner")
    job = studio.jobs[identifier]
    atomic_json(job.directory / "progress.json", {"message": "量子化重みを保存中"})
    try:
        assert studio.status(identifier, "owner")["message"] == "量子化重みを保存中"
    finally:
        studio.cancel(identifier, "owner")
        assert job.done.wait(5)
    assert studio.status(identifier, "owner")["message"] != "量子化重みを保存中"


def test_resume_uses_frozen_inputs_and_never_repeats_done_items(tmp_path):
    calls = []
    runner = SimpleNamespace(decide=lambda *args: calls.append(args[0]) or {"answers": {}, "usage": {}})
    worker = Mock(result=Mock(return_value={"ok": True}))
    worker.start.side_effect = lambda python, script, env, payload, log: process_run(payload["job_dir"], runner)
    lease = Mock(acquire=Mock(return_value=True))
    studio = Studio(
        tmp_path / "runtime", tmp_path / "outputs", ownership_factory=lambda: lease, worker_factory=lambda *a: worker
    )
    studio._installed = lambda _: "python"
    sources = [image(tmp_path, "one.png"), image(tmp_path, "two.png")]
    identifier = studio.start(request(), sources, "owner")
    assert studio.jobs[identifier].done.wait(5)
    directory = studio.jobs[identifier].directory
    result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
    result["status"] = "partial"
    result["items"][1]["status"] = "cancelled"
    atomic_json(directory / "result.json", result)
    Path(sources[1]).unlink()
    calls.clear()
    assert studio.resume(identifier, "owner") == identifier
    assert studio.jobs[identifier].done.wait(5)
    assert len(calls) == 1 and studio.status(identifier, "owner")["result"]["status"] == "complete"
    studio.shutdown()


def test_resume_rejects_modified_saved_input_before_acquiring_gpu(tmp_path):
    runner = SimpleNamespace(decide=lambda *a: {"answers": {}, "usage": {}})
    worker = Mock(result=Mock(return_value={"ok": True}))
    worker.start.side_effect = lambda python, script, env, payload, log: process_run(payload["job_dir"], runner)
    lease = Mock(acquire=Mock(return_value=True))
    studio = Studio(
        tmp_path / "runtime", tmp_path / "outputs", ownership_factory=lambda: lease, worker_factory=lambda *a: worker
    )
    studio._installed = lambda _: "python"
    identifier = studio.start(request(), [image(tmp_path, "one.png")], "owner")
    assert studio.jobs[identifier].done.wait(5)
    directory = studio.jobs[identifier].directory
    result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
    result["status"] = "partial"
    result["items"][0]["status"] = "cancelled"
    atomic_json(directory / "result.json", result)
    Image.new("RGB", (10, 10), "red").save(result["items"][0]["path"])
    lease.acquire.reset_mock()
    with pytest.raises(ClefError, match="変更"):
        studio.resume(identifier, "owner")
    lease.acquire.assert_not_called()
    studio.shutdown()


def test_resume_refuses_to_mix_a_previous_image_pipeline(tmp_path):
    runner = SimpleNamespace(decide=lambda *a: {"answers": {}, "usage": {}})
    worker = Mock(result=Mock(return_value={"ok": True}))
    worker.start.side_effect = lambda python, script, env, payload, log: process_run(payload["job_dir"], runner)
    lease = Mock(acquire=Mock(return_value=True))
    studio = Studio(
        tmp_path / "runtime", tmp_path / "outputs", ownership_factory=lambda: lease, worker_factory=lambda *a: worker
    )
    studio._installed = lambda _: "python"
    identifier = studio.start(request(), [image(tmp_path, "one.png")], "owner")
    assert studio.jobs[identifier].done.wait(5)
    directory = studio.jobs[identifier].directory
    result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
    result.update(status="partial", preprocessing="exif-rgb-v1")
    result["items"][0]["status"] = "cancelled"
    atomic_json(directory / "result.json", result)
    lease.acquire.reset_mock()
    with pytest.raises(ClefError, match="前処理"):
        studio.resume(identifier, "owner")
    lease.acquire.assert_not_called()
    studio.shutdown()
