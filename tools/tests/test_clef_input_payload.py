"""Only the active Clef draft travels with previews and submissions."""

import asyncio
import json
import shutil
import subprocess

import gradio as gr
import pytest
from gradio.state_holder import SessionState

from modules_forge.clef import workspace_ui as workspace


@pytest.fixture
def events(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace, "history_for", lambda: [])
    monkeypatch.setattr(workspace, "environment_status", lambda: "test")
    with gr.Blocks() as app:
        workspace.build(outputs=tmp_path / "outputs")
    dependencies = app.get_config_file()["dependencies"]

    def handlers(name):
        return [dep for dep in dependencies if getattr(app.fns[dep["id"]].fn, "__name__", None) == name]

    [submit] = handlers("submit")
    return app, handlers("preview_input"), submit


def send(event, rows):
    if not event["js"]:
        return rows
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required to run Clef's input handlers")
    script = f"""
        const prepare = ({event["js"]});
        const inputs = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
        const original = structuredClone(inputs);
        const payloads = inputs.map(args => prepare(...args));
        require("node:assert/strict").deepEqual(inputs, original);
        process.stdout.write(JSON.stringify(payloads));
    """
    result = subprocess.run(  # noqa: S603 - local Gradio handler and fixed test inputs
        [node, "-e", script], input=json.dumps(rows), capture_output=True, encoding="utf-8", check=True, timeout=10
    )
    return json.loads(result.stdout)


def test_all_input_events_keep_state_slots_and_latest_drafts(events):
    app, previews, submit = events
    source = submit["inputs"][:6]
    assert len(submit["inputs"]) == 12
    [(button, event_name)] = submit["targets"]
    assert event_name == "click" and app.blocks[button].elem_id == "clef-judge"
    assert [app.blocks[source[i]].elem_id for i in (0, 2, 4)] == [
        "clef-input-source",
        "clef-text-input",
        "clef-json-input",
    ]
    assert [i for i, cid in enumerate(submit["inputs"]) if isinstance(app.blocks[cid], gr.State)] == [1, 9]
    assert sorted(dep["targets"][0] for dep in previews) == sorted((cid, "change") for cid in source)
    assert all(dep["inputs"] == source for dep in previews)
    assert all(dep["backend_fn"] for dep in [*previews, submit])
    assert all(set(dep["outputs"]).isdisjoint(source) for dep in [*previews, submit])

    images = {"items": [{"id": "one"}]}
    conditions = ["flash-int8", "official:flash-int8", "補足", {"question": "質問"}, 589824, 6144]
    text, data = "一行目\n二行目", "[null, false, 0]"
    for event in [*previews, submit]:
        tail = conditions if event is submit else []
        rows = [[kind, images, text, "lines", data, "array", *tail] for kind in ("image", "text", "json", "unknown")]
        rows.append(["text", images, "書き直した文章", "paragraphs", "{}", "json", *tail])
        rows.append(["json", images, "書き直した文章", "paragraphs", '{"id":"最新"}', "jsonl", *tail])
        assert send(event, rows) == [
            ["image", images, "", "lines", "", "array", *tail],
            ["text", images, text, "lines", "", "array", *tail],
            ["json", images, "", "lines", data, "array", *tail],
            rows[3],
            ["text", images, "書き直した文章", "paragraphs", "", "json", *tail],
            ["json", images, "", "paragraphs", '{"id":"最新"}', "jsonl", *tail],
        ]


def test_invalid_active_data_still_reaches_server_validation(events, monkeypatch):
    app, previews, submit = events
    monkeypatch.setattr(workspace.STUDIO, "start", lambda *_: pytest.fail("Invalid input started a job"))
    state = SessionState(app)
    preview = previews[0]
    for kind, error in [("json", "JSONの1行目"), ("unknown", "入力タブ")]:
        values = [kind, None, "下書き", "text", '{"broken":}', "json"]
        [payload] = send(preview, [values])
        asyncio.run(app.process_api(preview["id"], payload, state=state))
        assert error in state[preview["outputs"][0]]["error"]
        [payload] = send(submit, [[*values, "flash-int8", "official:flash-int8", "", None, 262144, 4096]])
        with pytest.raises(gr.Error, match=error):
            asyncio.run(app.process_api(submit["id"], payload, state=state))
