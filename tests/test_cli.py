"""CLI dispatch: commands are HTTP clients of the worker (no in-process models).

_http_call is monkeypatched, so no worker/GPU is needed -- these tests pin
the request shapes and the video submit/poll flow.
"""

import json

import pytest

import main as cli


@pytest.fixture
def http(monkeypatch):
    calls = []

    def fake(method, path, payload=None):
        calls.append((method, path, payload))
        return {"kind": "image", "path": "/tmp/x.png", "width": 8, "height": 8, "elapsed_s": 0.1}

    monkeypatch.setattr(cli, "_http_call", fake)
    return calls


def _args(parser, argv):
    return parser.parse_args(argv)


def test_parser_covers_all_commands():
    parser = cli.build_parser()
    for argv in (
        ["serve"],
        ["web"],
        ["image", "a cat"],
        ["edit", "a.png", "--prompt", "night"],
        ["svg", "rocket icon"],
        ["svg", "fox", "--trace"],
        ["video", "a boat"],
        ["jobs"],
        ["jobs", "vid-123"],
        ["enhance", "a cat"],
        ["status"],
        ["evict"],
        ["bench"],
    ):
        args = _args(parser, argv)
        assert callable(args.func)


def test_image_command_posts_best_of_n(http):
    args = _args(cli.build_parser(), ["image", "a cat", "--n", "3", "--seed", "5"])
    cli.cmd_image(args)
    method, path, payload = http[0]
    assert (method, path) == ("POST", "/v1/image")
    assert payload["n"] == 3 and payload["seed"] == 5 and payload["prompt"] == "a cat"


def test_edit_command_posts_references(http):
    args = _args(cli.build_parser(), ["edit", "a.png", "b.png", "--prompt", "blend them"])
    cli.cmd_edit(args)
    method, path, payload = http[0]
    assert path == "/v1/image/edit"
    assert payload["image_paths"] == ["a.png", "b.png"] and payload["n"] == 1


def test_status_prints_worker_health(http, capsys):
    cli.cmd_status(_args(cli.build_parser(), ["status"]))
    out = capsys.readouterr().out
    assert json.loads(out)["path"] == "/tmp/x.png"  # whatever the worker returned


def test_video_command_submits_and_polls(monkeypatch):
    calls = []
    job = {"job_id": "vid-1", "status": "queued"}
    running = {"status": "running", "progress": 0.5, "progress_msg": "denoise 10/20"}
    done = {
        "status": "done",
        "progress": 1.0,
        "result": {
            "kind": "video",
            "path": "/tmp/v.mp4",
            "width": 832,
            "height": 480,
            "elapsed_s": 12.0,
            "meta": {"num_frames": 17, "fps": 16, "duration_s": 1.06, "text_encode_s": 3, "denoise_s": 73},
        },
    }
    responses = [job, running, done]

    def fake(method, path, payload=None):
        calls.append((method, path))
        return responses.pop(0)

    monkeypatch.setattr(cli, "_http_call", fake)
    monkeypatch.setattr("time.sleep", lambda *_a, **_k: None)
    cli.cmd_video(_args(cli.build_parser(), ["video", "a boat on a lake"]))
    assert calls[0] == ("POST", "/v1/video")
    assert calls[1][1] == "/jobs/vid-1"


def test_video_command_failure_exits_nonzero(monkeypatch):
    responses = [{"job_id": "vid-2"}, {"status": "error", "error": "boom"}]
    monkeypatch.setattr(cli, "_http_call", lambda m, p, payload=None: responses.pop(0))
    monkeypatch.setattr("time.sleep", lambda *_a, **_k: None)
    with pytest.raises(SystemExit) as exc:
        cli.cmd_video(_args(cli.build_parser(), ["video", "a boat"]))
    assert exc.value.code == 1
