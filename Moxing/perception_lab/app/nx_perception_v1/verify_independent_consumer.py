"""N06V02 缓存的 NX CPU 独立生产/双读取进程验证；不调用模型、GPU或相机。"""

import argparse
import hashlib
import json
from pathlib import Path
import secrets
import subprocess
import sys
import time


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def emit(value):
    print(json.dumps(value, ensure_ascii=False, separators=(",", ":")), flush=True)


def rows_from(path):
    return {item["tick"]: item for item in
            (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())}


def geometry_digest(candidates):
    keys = ("class_id", "name", "confidence", "xyxy", "contours")
    normalized = [{key: item[key] for key in keys} for item in candidates]
    return hashlib.sha256(json.dumps(normalized, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def producer(app, fixture):
    sys.path.insert(0, str(app))
    from object_feed_v1 import ObjectFeed
    from perception_v1_transport.transport import SnapshotServer

    rows = rows_from(fixture)
    feed = ObjectFeed()
    server = SnapshotServer(feed)
    run = "N06V02-nx-fixture-" + secrets.token_hex(6)
    server.begin_run(run)
    emit(dict(pid=__import__("os").getpid(), address=server.address,
              session=server.session, run_id=run))
    try:
        for line in sys.stdin:
            request = json.loads(line)
            op = request["op"]
            if op == "publish":
                row = rows[request["tick"]]
                keys = ("class_id", "name", "confidence", "xyxy", "contours")
                candidates = [{key: item[key] for key in keys} for item in row["candidates"]]
                feed.publish(run, row["source_frame"], row["source_pts_s"], (1080, 1920),
                             time.monotonic_ns(), candidates, selection=row["selection"] or {})
                emit(dict(op=op, tick=row["tick"], frame_id=row["source_frame"],
                          source_pts_s=row["source_pts_s"], count=len(candidates)))
            elif op == "new_run":
                run = "N06V02-nx-fixture-" + secrets.token_hex(6)
                server.begin_run(run)
                emit(dict(op=op, run_id=run, session=server.session))
            elif op in ("complete", "stop", "error"):
                state = {"complete": "completed", "stop": "stopped", "error": "error"}[op]
                reason = "injected_test_failure" if op == "error" else "fixture_" + state
                feed.finish(run, state, reason)
                emit(dict(op=op, state=state, reason=reason, run_id=run))
    finally:
        server.close()


def reader(app):
    sys.path.insert(0, str(app))
    from perception_v1_transport.transport import SnapshotReader

    client = None
    emit(dict(pid=__import__("os").getpid(), role="reader"))
    for line in sys.stdin:
        request = json.loads(line)
        op = request["op"]
        if op == "connect":
            address = ("127.0.0.1", request["port"])
            if client is None:
                client = SnapshotReader(address)
            else:
                client.set_address(address)
            emit(dict(op=op))
            continue
        if op == "reset":
            client.reset_session()
            emit(dict(op=op))
            continue
        view = client.read() if op == "read" else client.current()
        frame = view.get("frame")
        summary = {key: view.get(key) for key in
                   ("available", "state", "reason", "session", "seq", "age_upper_ms",
                    "valid_until_monotonic_ns")}
        if frame is not None:
            summary.update(run_id=frame["run_id"], frame_id=frame["frame_id"],
                           source_pts_s=frame["source_pts_s"], image_hw=frame["image_hw"],
                           count=len(frame["candidates"]),
                           track_ids=[item["track_id"] for item in frame["candidates"]],
                           contour_points=sum(len(ring) for item in frame["candidates"]
                                              for ring in item["contours"]),
                           geometry_sha256=geometry_digest(frame["candidates"]))
        emit(summary)


def send(process, value):
    process.stdin.write(json.dumps(value) + "\n")
    process.stdin.flush()
    line = process.stdout.readline()
    if not line:
        raise RuntimeError(f"子进程 {process.pid} 未返回：{process.poll()}")
    return json.loads(line)


def check_frame(view, row, run_id):
    assert view["available"] and view["state"] == "valid"
    assert view["run_id"] == run_id and view["frame_id"] == row["source_frame"]
    assert view["source_pts_s"] == row["source_pts_s"] and view["image_hw"] == [1080, 1920]
    assert view["count"] == len(row["candidates"])
    assert view["geometry_sha256"] == geometry_digest(row["candidates"])
    assert len(set(view["track_ids"])) == len(view["track_ids"])


def verify(app, fixture, out):
    if out.exists():
        raise RuntimeError("独立输出目录已存在")
    expected = "629d624dbdc01a86f803d78809cdc0a1f51c716c34d657a00e129558367a1599"
    if digest(fixture) != expected:
        raise RuntimeError("N06V02 真实候选缓存 SHA 不符")
    rows = rows_from(fixture)
    for tick, count in ((26, 0), (51, 2), (52, 2)):
        if len(rows[tick]["candidates"]) != count or not rows[tick]["consumer_available"]:
            raise RuntimeError(f"fixture tick{tick} 数量/原消费者有效性不符")
    app_codes = {name: digest(app / name) for name in
                 ("object_feed_v1.py", "perception_feed_v1.py",
                  "perception_v1_transport/transport.py")}
    expected_object = "fbb42900c6131bb9cd82150e49a2c9c947c5597d87f81a74c6c2f4a5f3373a92"
    expected_feed = "1e5899abc2fa65a062c9d7fcbbc2199d55b6895555236c650f17136a85174807"
    expected_transport = "13ddeafec3016c24be7968e6c10404035d0d1d688f15a7c64ee90f580e3e361d"
    if (app_codes["object_feed_v1.py"] != expected_object
            or app_codes["perception_feed_v1.py"] != expected_feed
            or app_codes["perception_v1_transport/transport.py"] != expected_transport):
        raise RuntimeError("盒端固定接口识别码不符")
    executable = [sys.executable, "-u", str(Path(__file__).resolve())]
    processes = [subprocess.Popen(executable + ["producer", str(app), str(fixture)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True, encoding="utf-8")]
    processes += [subprocess.Popen(executable + ["reader", str(app)],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, text=True, encoding="utf-8")
                  for _ in range(2)]
    server, left, right = processes
    evidence = []
    try:
        info = json.loads(server.stdout.readline())
        left_info = json.loads(left.stdout.readline())
        right_info = json.loads(right.stdout.readline())
        assert len({info["pid"], left_info["pid"], right_info["pid"]}) == 3
        assert info["address"][0] == "127.0.0.1" and info["address"][1] > 0
        for client in (left, right):
            send(client, dict(op="connect", port=info["address"][1]))
        run_id = info["run_id"]
        evidence.append(dict(check="processes", server_pid=info["pid"],
                             reader_pids=[left_info["pid"], right_info["pid"]],
                             loopback=info["address"]))

        send(server, dict(op="publish", tick=26))
        empty = [send(client, dict(op="read")) for client in (left, right)]
        for view in empty:
            check_frame(view, rows[26], run_id)
        evidence.append(dict(check="valid_empty_frame", views=empty))

        send(server, dict(op="publish", tick=51))
        multi = [send(client, dict(op="read")) for client in (left, right)]
        for view in multi:
            check_frame(view, rows[51], run_id)
        assert multi[0]["geometry_sha256"] == multi[1]["geometry_sha256"]
        assert multi[0]["contour_points"] == multi[1]["contour_points"]
        evidence.append(dict(check="same_run_frame_two_readers_full_contours", views=multi))

        time.sleep(.36)
        expired = [send(client, dict(op="current")) for client in (left, right)]
        assert all(not item["available"] and item["state"] == "stale"
                   and item["reason"] == "client_deadline_reached" for item in expired)
        evidence.append(dict(check="no_message_client_deadline", views=expired))

        send(server, dict(op="publish", tick=52))
        restored = [send(client, dict(op="read")) for client in (left, right)]
        for view in restored:
            check_frame(view, rows[52], run_id)
        evidence.append(dict(check="new_frame_restored", views=restored))

        finished = send(server, dict(op="complete"))
        terminal = [send(client, dict(op="read")) for client in (left, right)]
        assert all(not item["available"] and item["state"] == "completed" for item in terminal)
        evidence.append(dict(check="normal_finish", producer=finished, readers=terminal))

        for op, expected_state in (("stop", "stopped"), ("error", "error")):
            new = send(server, dict(op="new_run"))
            for client in (left, right):
                send(client, dict(op="reset"))
            send(server, dict(op="publish", tick=51))
            before = [send(client, dict(op="read")) for client in (left, right)]
            for view in before:
                check_frame(view, rows[51], new["run_id"])
            ended = send(server, dict(op=op))
            after = [send(client, dict(op="read")) for client in (left, right)]
            assert all(not item["available"] and item["state"] == expected_state for item in after)
            evidence.append(dict(check=op + "_terminal", source="explicit_fixture_injection",
                                 producer=ended, readers=after))

        new = send(server, dict(op="new_run"))
        for client in (left, right):
            send(client, dict(op="reset"))
        send(server, dict(op="publish", tick=51))
        before_kill = [send(client, dict(op="read")) for client in (left, right)]
        for view in before_kill:
            check_frame(view, rows[51], new["run_id"])
        server.kill()
        server.wait(timeout=2)
        time.sleep(.36)
        after_kill = [send(client, dict(op="current")) for client in (left, right)]
        disconnected = [send(client, dict(op="read")) for client in (left, right)]
        assert all(not item["available"] and item["reason"] == "client_deadline_reached"
                   for item in after_kill)
        assert all(not item["available"] and item["state"] == "disconnected"
                   for item in disconnected)
        evidence.append(dict(check="real_producer_sigkill", producer_exit=server.returncode,
                             current_after_deadline=after_kill, next_read=disconnected))
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=2)
    out.mkdir(parents=True)
    result = dict(status="passed", scope="NX CPU N06V02 saved real candidate replay fixture",
                  elapsed_mode="new host monotonic receive times; source media PTS retained",
                  no_model_gpu_camera=True, fixture_sha256=expected, app_sha256=app_codes,
                  script_sha256=digest(Path(__file__)), evidence=evidence)
    (out / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
    emit(dict(status="passed", checks=len(evidence), out=str(out / "verification.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("verify", "producer", "reader"))
    parser.add_argument("app", type=Path)
    parser.add_argument("fixture", type=Path, nargs="?")
    parser.add_argument("out", type=Path, nargs="?")
    args = parser.parse_args()
    if args.role == "producer":
        producer(args.app, args.fixture)
    elif args.role == "reader":
        reader(args.app)
    else:
        verify(args.app, args.fixture, args.out)


if __name__ == "__main__":
    main()
