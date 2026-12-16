"""N06V02 已存真实消费者结果回放；服务端与读取者各为独立 Python 进程。"""

import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
SOURCE = ROOT / "results/object_feed_video_v1/observations.jsonl"
OUT = ROOT / "results/perception_v1_transport"
sys.path.insert(0, str(APP))


def emit(value):
    print(json.dumps(value, ensure_ascii=False, separators=(",", ":")), flush=True)


def receive(process):
    line = process.stdout.readline()
    if not line:
        raise RuntimeError(f"子进程退出: {process.poll()} / {process.stderr.read()}")
    return json.loads(line)


def command(process, value):
    process.stdin.write(json.dumps(value, ensure_ascii=False) + "\n")
    process.stdin.flush()
    return receive(process)


def fixture():
    rows = [json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines()]
    return {row["tick"]: row for row in rows}


def serve():
    from object_feed_v1 import ObjectFeed
    from perception_v1_transport.transport import SnapshotServer

    rows = fixture()
    feed = ObjectFeed()
    server = SnapshotServer(feed)
    run_id = "N06V02-replay-" + __import__("secrets").token_hex(8)
    server.begin_run(run_id)
    emit(dict(address=server.address, run_id=run_id, session=server.session))
    try:
        for line in sys.stdin:
            action = json.loads(line)
            if action["op"] == "publish":
                row = rows[action["tick"]]
                # 保留源片 PTS；接收时间重新取本次进程的单调时钟。
                candidates = [{key: item[key] for key in
                               ("class_id", "name", "confidence", "xyxy", "contours")}
                              for item in row["candidates"]]
                feed.publish(run_id, row["source_frame"], row["source_pts_s"],
                             (1080, 1920), time.monotonic_ns(), candidates,
                             selection=row["selection"] or {})
                emit(dict(op="published", tick=row["tick"], frame_id=row["source_frame"],
                          source_pts_s=row["source_pts_s"]))
            elif action["op"] in ("finish", "stop", "error"):
                state = {"finish": "completed", "stop": "stopped", "error": "error"}[action["op"]]
                feed.finish(run_id, state, "replay_window_" + state)
                emit(dict(op=state))
            elif action["op"] == "new_run":
                run_id = "N06V02-replay-" + __import__("secrets").token_hex(8)
                server.begin_run(run_id)
                emit(dict(op="new_run", run_id=run_id, session=server.session))
            elif action["op"] == "exit":
                emit(dict(op="exiting"))
                break
    finally:
        server.close()


def reader():
    from perception_v1_transport.transport import SnapshotReader

    rows = fixture()
    client = None
    for line in sys.stdin:
        action = json.loads(line)
        if action["op"] == "address":
            address = (action["host"], action["port"])
            if client is None:
                client = SnapshotReader(address)
            else:
                client.set_address(address)
            emit(dict(op="address_set"))
        elif action["op"] == "reset":
            client.reset_session()
            emit(dict(op="reset"))
        elif action["op"] == "force_seq":
            client.last_seq = action["seq"]
            emit(dict(op="force_seq"))
        elif action["op"] in ("read", "current"):
            result = client.read() if action["op"] == "read" else client.current()
            frame = result.pop("frame", None)
            if frame is not None:
                expected = rows[action["tick"]]
                actual_candidates = frame["candidates"]
                equal = len(actual_candidates) == len(expected["candidates"])
                for actual, original in zip(actual_candidates, expected["candidates"]):
                    equal &= all(actual[key] == original[key] for key in
                                 ("class_id", "name", "confidence", "xyxy", "contours"))
                result.update(frame_id=frame["frame_id"], source_pts_s=frame["source_pts_s"],
                              image_hw=frame["image_hw"], candidate_count=len(actual_candidates),
                              contour_points=sum(len(ring) for c in actual_candidates
                                                 for ring in c["contours"]),
                              fixture_geometry_equal=bool(equal),
                              run_id=frame["run_id"])
            emit(result)


def verify():
    OUT.mkdir(parents=True, exist_ok=True)
    source_sha = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    child_cmd = [sys.executable, "-u", str(Path(__file__).resolve())]
    evidence = []
    server = subprocess.Popen(child_cmd + ["serve"], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, encoding="utf-8")
    client = subprocess.Popen(child_cmd + ["reader"], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, encoding="utf-8")
    client_b = subprocess.Popen(child_cmd + ["reader"], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, encoding="utf-8")
    try:
        info = receive(server)
        process_ids = dict(first_server=server.pid, reader=client.pid, reader_b=client_b.pid)
        command(client, dict(op="address", host=info["address"][0], port=info["address"][1]))
        command(client_b, dict(op="address", host=info["address"][0], port=info["address"][1]))
        command(server, dict(op="publish", tick=34))
        first = command(client, dict(op="read", tick=34))
        evidence.append(dict(check="same_frame_full_contours", result=first))
        assert first["available"] and first["fixture_geometry_equal"]
        assert first["frame_id"] == fixture()[34]["source_frame"]
        assert first["source_pts_s"] == fixture()[34]["source_pts_s"]
        other_reader = command(client_b, dict(op="read", tick=34))
        evidence.append(dict(check="two_independent_readers_same_run_frame_contours", result=other_reader))
        assert (other_reader["available"] and other_reader["fixture_geometry_equal"]
                and other_reader["frame_id"] == first["frame_id"]
                and other_reader["run_id"] == first["run_id"]
                and other_reader["session"] == first["session"]
                and other_reader["contour_points"] == first["contour_points"])
        time.sleep(0.03)
        repeated = command(client, dict(op="read", tick=34))
        evidence.append(dict(check="duplicate_does_not_renew_age", result=repeated))
        assert repeated["seq"] == first["seq"]
        assert repeated["age_upper_ms"] >= first["age_upper_ms"]
        assert repeated["valid_until_monotonic_ns"] <= first["valid_until_monotonic_ns"]
        cached_valid = command(client, dict(op="current", tick=34))
        assert cached_valid["available"] and cached_valid["frame_id"] == first["frame_id"]
        time.sleep(0.35)
        cached_stale = command(client, dict(op="current", tick=34))
        evidence.append(dict(check="cached_deadline_without_new_request", result=cached_stale))
        assert not cached_stale["available"] and cached_stale["reason"] == "client_deadline_reached"
        stale = command(client, dict(op="read", tick=34))
        evidence.append(dict(check="publication_stopped", result=stale))
        assert not stale["available"] and stale["state"] == "stale"
        command(server, dict(op="publish", tick=35))
        recovered = command(client, dict(op="read", tick=35))
        evidence.append(dict(check="next_frame_restored", result=recovered))
        assert recovered["available"] and recovered["fixture_geometry_equal"]
        command(server, dict(op="finish"))
        finished = command(client, dict(op="read", tick=35))
        evidence.append(dict(check="terminal_revoked", result=finished))
        assert not finished["available"] and finished["state"] == "completed"
        command(server, dict(op="exit"))
        server.wait(timeout=3)
        disconnected = command(client, dict(op="read", tick=35))
        evidence.append(dict(check="connection_interrupted", result=disconnected))
        assert not disconnected["available"] and disconnected["state"] == "disconnected"
        server = subprocess.Popen(child_cmd + ["serve"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  text=True, encoding="utf-8")
        new_info = receive(server)
        process_ids["restarted_server"] = server.pid
        command(client, dict(op="address", host=new_info["address"][0],
                             port=new_info["address"][1]))
        command(server, dict(op="publish", tick=34))
        old_session = command(client, dict(op="read", tick=34))
        evidence.append(dict(check="old_session_rejected", result=old_session))
        assert not old_session["available"] and old_session["reason"] == "session_mismatch"
        command(client, dict(op="reset"))
        fresh = command(client, dict(op="read", tick=34))
        evidence.append(dict(check="restart_explicit_recovery", result=fresh))
        assert fresh["available"] and fresh["fixture_geometry_equal"]
        command(server, dict(op="stop"))
        stopped = command(client, dict(op="read", tick=34))
        evidence.append(dict(check="active_stop_revoked", result=stopped))
        assert not stopped["available"] and stopped["state"] == "stopped"
        command(client, dict(op="force_seq", seq=fresh["seq"] + 10))
        old_seq = command(client, dict(op="read", tick=34))
        evidence.append(dict(check="old_sequence_rejected", result=old_seq))
        assert not old_seq["available"] and old_seq["reason"] == "sequence_regressed"
        command(server, dict(op="new_run"))
        command(client, dict(op="reset"))
        command(server, dict(op="publish", tick=34))
        abnormal_fresh = command(client, dict(op="read", tick=34))
        assert abnormal_fresh["available"] and abnormal_fresh["fixture_geometry_equal"]
        command(server, dict(op="error"))
        abnormal = command(client, dict(op="read", tick=34))
        evidence.append(dict(check="error_terminal_revoked", result=abnormal))
        assert not abnormal["available"] and abnormal["state"] == "error"
        # 本机哑套接字分段慢发，检查整次请求时限不被每段 recv 续长。
        with socket.socket() as silent:
            silent.bind(("127.0.0.1", 0))
            silent.listen(1)
            def trickle():
                try:
                    with silent.accept()[0] as peer:
                        for part in (b"{", b'"', b"v", b"e", b"r", b"s"):
                            peer.sendall(part)
                            time.sleep(0.09)
                except OSError:
                    pass
            worker = threading.Thread(target=trickle, daemon=True)
            worker.start()
            command(client, dict(op="address", host="127.0.0.1", port=silent.getsockname()[1]))
            started = time.monotonic()
            timeout = command(client, dict(op="read", tick=34))
            timeout_ms = (time.monotonic() - started) * 1000
        evidence.append(dict(check="whole_request_timeout_with_trickle",
                             elapsed_ms=round(timeout_ms, 2), result=timeout))
        assert not timeout["available"] and timeout["state"] == "disconnected" and timeout_ms < 400
    finally:
        for process in (client, client_b, server):
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=3)
    result = dict(status="passed", fixture="N06V02 saved real model consumer observations",
                  fixture_sha256=source_sha, fixture_ticks=[34, 35],
                  model_rerun=False, host="Windows PC", process_ids=process_ids,
                  transport="127.0.0.1 ephemeral TCP request-response",
                  checks=evidence)
    (OUT / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
    emit(dict(status="passed", checks=len(evidence), output=str(OUT / "verification.json")))


if __name__ == "__main__":
    {"serve": serve, "reader": reader, "verify": verify}[sys.argv[1]]()
