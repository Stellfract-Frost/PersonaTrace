"""MCP server 测试：协议层单测 + 真实子进程端到端。

跑法：D:/Anaconda3/python.exe -m pytest test_mcp_server.py -q
"""

import json
import os
import subprocess
import sys
import time
from datetime import datetime

import pytest

from personatrace import mcp_server
from personatrace.intentions import IntentStore
from personatrace.memory_v2 import MemoryBackend, MemoryV2, belief_id
from personatrace.merged_memory import MergedMemory
from personatrace.routines import RoutineStore


@pytest.fixture(autouse=True)
def fresh_mem():
    memory = MemoryV2(backend=MemoryBackend(), user_id="mcp_user")
    mcp_server._mem = memory
    mcp_server._merged = MergedMemory(
        memory=memory,
        intents=IntentStore(":memory:", default_tz="Asia/Shanghai"),
        user_id="mcp_user",
    )
    yield
    mcp_server._mem = None
    mcp_server._merged = None


def _workspace_db(name):
    """A DB under the repo (sandbox-safe on Windows), not the user's home."""
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, name)
    for suffix in ("", "-wal", "-shm"):
        try:
            os.remove(path + suffix)
        except OSError:
            pass
    return path


def call(name, **args):
    return mcp_server.handle({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": name, "arguments": args},
    })


def payload(resp):
    return json.loads(resp["result"]["content"][0]["text"])


def test_initialize_and_capabilities():
    resp = mcp_server.handle({
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": mcp_server.PROTOCOL_VERSION},
    })
    assert resp["result"]["protocolVersion"] == mcp_server.PROTOCOL_VERSION
    assert resp["result"]["capabilities"]["tools"] is not None
    assert resp["result"]["serverInfo"]["name"] == "personatrace-memory"

    newer = mcp_server.handle({
        "jsonrpc": "2.0", "id": 2, "method": "initialize",
        "params": {"protocolVersion": "2099-01-01"},
    })
    assert newer["result"]["protocolVersion"] == mcp_server.PROTOCOL_VERSION


def test_notification_has_no_response():
    assert mcp_server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_tools_list():
    resp = mcp_server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = {t["name"] for t in resp["result"]["tools"]}
    assert names == {
        "memory_state", "memory_recall", "memory_observe", "memory_correct",
        "memory_predict", "memory_remember", "memory_context", "memory_agenda",
        "memory_turn", "memory_episodes", "memory_routine_probe",
        "memory_routine_feedback", "memory_routine_label", "memory_prune",
        "memory_calculate", "memory_routine_observe",
    }
    for t in resp["result"]["tools"]:
        assert t["inputSchema"]["type"] == "object"


def test_observing_a_report_uses_the_activity_time_and_owned_evidence():
    eid = payload(call("memory_turn", user_msg="昨天排练了", now="2026-11-04T22:15:00+08:00"))["episode_id"]
    args = {"action": "排练", "occurrence_date": "2026-11-03", "episode_id": eid}
    skipped = payload(call("memory_routine_observe", **args))
    assert skipped["reason"] == "occurrence_time_unknown"
    assert mcp_server.get_merged().routines.list("mcp_user") == []
    assert mcp_server.get_merged().episodes.get(eid).user_msg == "昨天排练了"
    first = payload(call("memory_routine_observe", **args, time="19:00"))
    assert first["weekdays"] == [2] and first["local_time"] == "19:00"
    assert first["evidence_episode_ids"] == [eid] and first["status"] == "candidate"
    assert payload(call("memory_routine_observe", **args, time="19:00")) == first
    assert not payload(call("memory_routine_probe", now="2026-11-03T19:01:00+08:00"))["items"]
    assert payload(call("memory_routine_probe", now="2026-11-10T19:01:00+08:00"))["items"][0]["routine_id"] == first["id"]


def test_memory_calculate_exact_arithmetic():
    assert payload(call("memory_calculate", operation="sum", values=["2", "1.5"], unit="weeks")) == {
        "value": "3.5", "unit": "weeks",
    }
    assert payload(call("memory_calculate", operation="difference", values=["0.3", "0.1"]))["value"] == "0.2"
    assert call("memory_calculate", operation="sum", values=["2", "NaN"])["result"]["isError"]


def test_observe_then_state():
    r = payload(call("memory_observe", category="goals", label="交付 V1.0", track="work"))
    assert r["hits"] == 1 and 0 < r["retention"] <= 1

    r = payload(call("memory_observe", category="goals", label="交付 V1.0", track="work"))
    assert r["hits"] == 2                                  # 幂等：同一条，不是副本

    state = payload(call("memory_state"))
    assert state["count"] == 1


def test_recall_pins_constraints():
    call("memory_observe", category="constraints", label="不接受远程办公", track="work")
    call("memory_observe", category="likes", label="喜欢深色主题", track="work")
    r = payload(call("memory_recall", query="远程"))
    assert r["pinned"] == 1
    labels = [x["label"] for x in r["items"]]
    assert "不接受远程办公" in labels


def test_correct_keeps_history():
    bid = payload(call("memory_observe", category="goals", label="学 Rust", track="work"))["id"]
    call("memory_correct", belief_id=bid)
    assert payload(call("memory_state"))["count"] == 0
    assert payload(call("memory_state", include_invalidated=True))["count"] == 1   # 没删，只是失效


def test_predict():
    import time
    m = mcp_server.get_mem()
    t = time.time() - 60
    for i, k in enumerate(["app", "ask", "app", "ask", "app", "ask"]):
        m.record_behavior(k, "debug", ts=t + i)
    r = payload(call("memory_predict"))
    assert r["predictions"][0]["next"] == "app"




def test_merged_remember_context_agenda():
    now = "2026-10-23T10:00:00+08:00"
    r = payload(call(
        "memory_remember",
        beliefs=[{"category": "identity", "label": "名字叫小陌", "confidence": 0.9}],
        intentions=[{"action": "上课", "due": "后天", "importance": 0.9}],
        now=now,
    ))
    assert r["beliefs"] == 1
    assert r["intentions"] == 1

    context = payload(call("memory_context", query="我那个 deadline 是几号", now=now))
    assert context["agenda_lines"]
    assert any("上课" in line for line in context["agenda_lines"])
    assert any(row["label"] == "名字叫小陌" for row in context["pinned"])

    agenda = payload(call("memory_agenda", now=now))
    assert agenda["items"][0]["title"] == "上课"


def test_merged_remember_source_gate():
    r = payload(call(
        "memory_remember",
        beliefs=[{"category": "identity", "label": "名字叫小陌"}],
        source="attention",
    ))
    assert r["status"] == "skipped"
    assert payload(call("memory_context", query="名字"))["pinned"] == []




def test_merged_turn_episodes_link_beliefs():
    now = "2026-10-27T10:00:00+08:00"
    turn = payload(call("memory_turn", user_msg="上次说每周二上课", now=now))
    assert turn["episode_id"]

    written = payload(call(
        "memory_remember",
        beliefs=[{"category": "identity", "label": "名字叫小陌"}],
        episode_id=turn["episode_id"],
        now=now,
    ))
    assert written["episode_id"] == turn["episode_id"]

    episodes = payload(call("memory_episodes", query="上课", now=now))["items"]
    assert episodes
    assert episodes[0]["user_msg"] == "上次说每周二上课"
    assert written["belief_ids"][0] in episodes[0]["belief_ids"]


def test_routine_label_probe_feedback():
    now = "2026-10-27T19:05:00+08:00"
    labeled = payload(call(
        "memory_routine_label",
        action="attend class", time="19:00", weekdays=[2],
        anchor_date="2026-10-20", status="candidate", now=now,
    ))
    assert labeled["weekdays"] == [2]
    assert labeled["status"] == "candidate"

    probes = payload(call("memory_routine_probe", now=now))["items"]
    assert probes
    assert probes[0]["action"] == "attend class"

    result = payload(call(
        "memory_routine_feedback", probe_id=probes[0]["probe_id"],
        result="confirmed", now=now,
    ))
    assert result["status"] == "confirmed"
    assert payload(call("memory_routine_probe", now=now))["items"] == []


def test_stdio_end_probe_on_next_workday_and_same_occurrence_feedback(tmp_path):
    env = {**os.environ, "PERSONA_DB": str(tmp_path / "class.db"), "PERSONA_USER_ID": "learner",
           "PERSONA_TZ": "Asia/Shanghai", "PERSONA_EMBEDDING_MODEL": ""}
    def exchange(*calls):
        requests = [{"jsonrpc": "2.0", "id": index, "method": "tools/call",
                     "params": {"name": name, "arguments": args}} for index, (name, args) in enumerate(calls, 1)]
        output = subprocess.run([sys.executable, "-m", "personatrace.mcp_server"],
                                input="".join(json.dumps(req) + "\n" for req in requests),
                                capture_output=True, encoding="utf-8", timeout=30, env=env, check=True)
        return [payload(json.loads(line)) for line in output.stdout.splitlines() if line.strip()]

    friday = "2026-11-06T17:10:00+08:00"
    monday = "2026-11-09T17:10:00+08:00"
    turn, = exchange(("memory_turn", {"user_msg": "周一到周五都这个点，刚下课。", "now": friday}))
    routine, first, weekend, later = exchange(
        ("memory_routine_observe", {"action": "课程", "phase": "end", "window_basis": "report_time",
                                    "weekdays": [1,2,3,4,5], "episode_id": turn["episode_id"]}),
        ("memory_routine_probe", {"now": friday}), ("memory_routine_probe", {"now": "2026-11-07T17:10:00+08:00"}),
        ("memory_routine_probe", {"now": monday}),
    )
    assert routine["window_basis"] == "report_time" and first["items"] == weekend["items"] == []
    offer, = later["items"]
    args = {"probe_id": offer["probe_id"], "now": monday}
    asked, duplicate, confirmed, ctx = exchange(
        ("memory_routine_feedback", {**args, "result": "asked"}), ("memory_routine_probe", {"now": monday}),
        ("memory_routine_feedback", {**args, "result": "confirmed"}),
        ("memory_context", {"query": "回来了", "now": "2026-11-10T17:10:00+08:00"}),
    )
    assert asked["status"] == "candidate" and duplicate["items"] == []
    assert confirmed["status"] == "confirmed"
    assert ctx["routine_context"][0]["phase"] == "end"


def test_old_and_merged_tools_share_one_namespace():
    """memory_observe / memory_state / memory_context must see the same user."""
    payload(call("memory_observe", category="likes", label="喜欢单一命名空间", track="work"))
    assert payload(call("memory_state"))["count"] == 1

    context = payload(call("memory_context", query="单一命名空间"))
    labels = [row["label"] for row in context["pinned"] + context["related"]]
    assert "喜欢单一命名空间" in labels

    payload(call("memory_remember", beliefs=[{"category": "identity", "label": "名字叫小陌"}]))
    state = payload(call("memory_state"))
    labels = [row["label"] for row in state["beliefs"]]
    assert "名字叫小陌" in labels


def test_batch_messages_are_handled_without_crashing():
    batch = [
        {"jsonrpc": "2.0", "id": 1, "method": "ping"},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
         "params": {"name": "memory_observe",
                    "arguments": {"category": "likes", "label": "批处理写入"}}},
    ]
    responses = mcp_server._handle_batch(batch)
    assert [r["id"] for r in responses] == [1, 2]
    assert responses[1]["result"]["isError"] is False

    # Non-object / empty batches are protocol errors, not AttributeErrors.
    assert mcp_server._handle_batch([])["error"]["code"] == -32600
    assert mcp_server._handle_batch([1, "x"])[0]["error"]["code"] == -32600


def test_batch_stdio_does_not_kill_the_process():
    db = _workspace_db("_test_mcp_batch.db")
    batch = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    ]
    here = os.path.dirname(os.path.abspath(__file__))
    env = dict(os.environ, PYTHONPATH=here, PERSONA_DB=db,
               PERSONA_USER_ID="stdio_batch")
    proc = subprocess.run(
        [sys.executable, "-m", "personatrace.mcp_server"],
        input=json.dumps(batch, ensure_ascii=False) + "\n",
        capture_output=True, text=True, encoding="utf-8", timeout=60, env=env,
    )
    assert proc.returncode == 0, proc.stderr[-800:]
    responses = json.loads(proc.stdout)
    assert [r["id"] for r in responses] == [1, 2]


def test_worker_timeout_is_real_and_restartable(monkeypatch):
    db = _workspace_db("_test_mcp_timeout.db")
    monkeypatch.setenv("PERSONA_DB", db)
    monkeypatch.setenv("PERSONA_USER_ID", "timeout_user")
    # 3s, not 1s: the fresh worker's first memory_state import can be slow on
    # a cold CI runner, and the test should measure the timeout, not imports.
    runner = mcp_server._ProcessRunner(timeout=3.0)
    try:
        started = time.monotonic()
        result = runner.call("__sleep__", {"seconds": 8})
        elapsed = time.monotonic() - started
        assert result["isError"] is True
        text = result["content"][0]["text"]
        assert "memory_timeout" in text
        payload = json.loads(text)
        assert payload["timeout_s"] == 3.0
        # __sleep__ 不是只读工具：超时后宿主不能假设"什么都没发生"。
        assert payload["side_effect"] == "unknown"
        assert elapsed < 6.0, "timeout must terminate the worker, not wait for sleep"

        again = runner.call("memory_state", {})
        assert again["isError"] is False
        assert "count" in json.loads(again["content"][0]["text"])
    finally:
        runner.close()


def test_mcp_naive_iso_uses_the_store_timezone(monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    monkeypatch.setenv("PERSONA_TZ", "Asia/Shanghai")
    expected = datetime(2026, 10, 25, 0, 0, tzinfo=ZoneInfo("Asia/Shanghai")).timestamp()
    assert mcp_server._as_ts("2026-10-25") == expected
    assert mcp_server._as_ts("2026-10-25T00:00:00+08:00") == expected
    assert mcp_server._as_ts("2026-10-24T16:00:00Z") == expected


def test_in_memory_mode_does_not_create_an_off_file(monkeypatch, tmp_path):
    monkeypatch.setenv("PERSONA_DB", "off")
    monkeypatch.chdir(tmp_path)
    mcp_server._merged = None
    mcp_server._mem = None

    written = payload(call("memory_observe", category="likes", label="内存模式"))
    assert written["hits"] == 1
    assert payload(call("memory_state"))["count"] == 1
    assert not (tmp_path / "off").exists()


def test_observe_typed_time_preserves_clears_and_revives():
    now = "2026-10-27T10:00:00+08:00"
    later = "2026-10-27T11:00:00+08:00"
    due = 1893456000  # 2030-01-01, far outside the test date

    first = payload(call(
        "memory_observe", category="goals", label="带截止的观察", track="work",
        due_at_ts=due, time_kind="due", time_raw="2030 年", now=now,
    ))
    # Omitting typed-time fields preserves the old value.
    payload(call("memory_observe", category="goals", label="带截止的观察",
                 track="work", now=later))
    row = payload(call("memory_state", as_of="2026-10-27T10:30:00+08:00"))["beliefs"][0]
    assert row["due_at_ts"] == due
    assert row["time_kind"] == "due"

    # Explicit null / "none" / "" clears it.
    payload(call(
        "memory_observe", category="goals", label="带截止的观察", track="work",
        due_at_ts=None, time_kind="none", time_raw="", now="2026-10-27T11:30:00+08:00",
    ))
    row = payload(call("memory_state", as_of="2026-10-27T11:45:00+08:00"))["beliefs"][0]
    assert row["due_at_ts"] is None
    assert row["time_kind"] == "none"

    payload(call("memory_correct", belief_id=first["id"],
                 ts="2026-10-27T12:00:00+08:00",
                 recorded_at="2026-10-27T12:00:00+08:00"))
    payload(call("memory_observe", category="goals", label="带截止的观察",
                 track="work", now="2026-10-27T13:00:00+08:00"))
    state = payload(call("memory_state", as_of="2026-10-27T13:30:00+08:00"))
    assert [row["label"] for row in state["beliefs"]] == ["带截止的观察"]


def test_stdio_stdout_is_utf8_even_with_gbk_locale():
    """The pipe must be UTF-8 even when the host decodes with a GBK locale."""
    here = os.path.dirname(os.path.abspath(__file__))
    db = _workspace_db("_test_mcp_utf8.db")
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    ]
    stdin = ("\n".join(json.dumps(r, ensure_ascii=False) for r in requests) + "\n").encode("utf-8")
    env = dict(os.environ, PYTHONPATH=here, PERSONA_DB=db,
               PERSONA_USER_ID="utf8_user", PYTHONIOENCODING="gbk")
    proc = subprocess.run(
        [sys.executable, "-m", "personatrace.mcp_server"],
        input=stdin, capture_output=True, timeout=60, env=env,
    )
    assert proc.returncode == 0, proc.stderr[-800:]
    text = proc.stdout.decode("utf-8")          # strict; no locale involvement
    responses = [json.loads(line) for line in text.splitlines() if line.strip()]
    assert [r["id"] for r in responses] == [1, 2]
    assert any("description" in tool for tool in responses[1]["result"]["tools"])


def test_internal_error_does_not_leak_traceback(monkeypatch):
    def boom(_msg, _runner=None):
        raise RuntimeError("secret internal path /tmp/private")

    monkeypatch.setattr(mcp_server, "_handle_single", boom)
    resp = mcp_server._safe_handle({"jsonrpc": "2.0", "id": 7, "method": "ping"})
    message = resp["error"]["message"]
    assert resp["error"]["code"] == -32603
    assert "Traceback" not in message
    assert "secret internal path" not in message


def test_unknown_tool_and_method():
    resp = call("memory_nope")
    assert resp["error"]["code"] == -32602
    resp = mcp_server.handle({"jsonrpc": "2.0", "id": 9, "method": "nope"})
    assert resp["error"]["code"] == -32601


def test_tool_failure_does_not_raise():
    """插件契约：记忆出错只能变成 isError 结果，不能把宿主搞崩。"""
    def boom(_args):
        raise RuntimeError("backend down")

    mcp_server.HANDLERS["__boom__"] = mcp_server._guarded(boom)
    try:
        resp = mcp_server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                  "params": {"name": "__boom__", "arguments": {}}})
        assert resp["result"]["isError"] is True
        assert "backend down" in resp["result"]["content"][0]["text"]
    finally:
        mcp_server.HANDLERS.pop("__boom__", None)


def test_stdio_end_to_end():
    """真实起进程：走 stdin/stdout，验证协议能跑通。"""
    here = os.path.dirname(os.path.abspath(__file__))
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize"},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
         "params": {"name": "memory_observe",
                    "arguments": {"category": "likes", "label": "用 Vim", "track": "work"}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
         "params": {"name": "memory_state", "arguments": {}}},
    ]
    stdin = "\n".join(json.dumps(r, ensure_ascii=False) for r in requests) + "\n"
    db = _workspace_db("_test_mcp_stdio.db")
    env = dict(os.environ, PYTHONPATH=here, PERSONA_DB=db,
               PERSONA_USER_ID="stdio_user")
    proc = subprocess.run(
        [sys.executable, "-m", "personatrace.mcp_server"],
        input=stdin, capture_output=True, text=True, encoding="utf-8",
        timeout=60, cwd=here, env=env,
    )
    assert proc.returncode == 0, proc.stderr[-800:]
    lines = [json.loads(x) for x in proc.stdout.strip().splitlines() if x.strip()]
    assert len(lines) == 4                      # 通知不产生响应
    assert lines[0]["result"]["serverInfo"]["name"] == "personatrace-memory"
    assert {tool["name"] for tool in lines[1]["result"]["tools"]} == set(mcp_server.HANDLERS)
    assert json.loads(lines[3]["result"]["content"][0]["text"])["count"] == 1


def test_stdio_routine_preference_current_exception_and_correction(tmp_path):
    db = str(tmp_path / "rehearsal.db")
    user = "stdio_rehearsal"
    routine_id = RoutineStore._routine_id(user, "排练", "19:00", [2], 1)
    first_label, corrected_label = "排练时先给摘要", "排练时详细解释"
    first_id = belief_id(user, "persona", "style_notes", first_label, routine_id=routine_id)
    query = "帮我看看这份方案"
    setup, tuesday, wednesday, cancel, change, later = (
        "2026-10-20T18:30:00+08:00", "2026-10-27T19:05:00+08:00", "2026-10-28T19:05:00+08:00",
        "2026-11-03T19:05:00+08:00", "2026-11-04T10:00:00+08:00", "2026-11-10T19:05:00+08:00",
    )
    occurrence = f"{routine_id}@2026-11-03"
    requests = [{"jsonrpc": "2.0", "id": 0, "method": "initialize"}]

    def request(key, tool, **args):
        requests.append({"jsonrpc": "2.0", "id": key, "method": "tools/call",
                         "params": {"name": tool, "arguments": args}})

    request("label", "memory_routine_label", action="排练", weekdays=[2], time="19:00", status="trusted", now=setup)
    request("first", "memory_remember", now=setup, beliefs=[
        {"category": "style_notes", "label": first_label, "routine_id": routine_id, "evidence_text": "排练时先说结论"},
    ])
    request("in_window", "memory_context", query=query, now=tuesday)
    request("outside", "memory_context", query=query, now=wednesday)
    request("recall_outside", "memory_recall", query=first_label, as_of=wednesday)
    request("recall_audit", "memory_recall", query=first_label, as_of=wednesday, include_inapplicable_routines=True)
    request("this_turn", "memory_context", query=query, now=cancel, skip_occurrences=[occurrence])
    request("recall_this_turn", "memory_recall", query=first_label, as_of=cancel, skip_occurrences=[occurrence])
    request("still_scheduled", "memory_context", query=query, now=cancel)
    request("cancel", "memory_routine_feedback", result="skipped_today", occurrence_id=occurrence, now=cancel)
    request("cancel_retry", "memory_routine_feedback", result="skipped_today", occurrence_id=occurrence, now=cancel)
    request("cancelled", "memory_context", query=query, now=cancel)
    request("correction", "memory_remember", now=change, beliefs=[
        {"category": "style_notes", "label": corrected_label, "routine_id": routine_id, "supersedes": first_id,
         "evidence_text": "我改主意了，排练时也详细讲"},
    ])
    request("corrected", "memory_context", query=query, now=later)
    request("replay", "memory_context", query=query, now=tuesday)
    request("constraints", "memory_remember", now=later, beliefs=[
        {"category": "constraints", "label": label, "confidence": confidence}
        for label, confidence in (("消息默认用中文", .99), ("称呼我小王", .98), ("排练时只给摘要", .97))
    ])
    request("rank", "memory_context", query="排练时只给摘要", now=later)
    request("recall", "memory_recall", query="排练时只给摘要", as_of=later, k=4)
    request("zero_recall", "memory_recall", query="排练时只给摘要", as_of=later, k=0)

    env = dict(os.environ, PERSONA_DB=db, PERSONA_USER_ID=user, PERSONA_TZ="Asia/Shanghai", PERSONA_VECTORS="0")
    proc = subprocess.run(
        [sys.executable, "-m", "personatrace.mcp_server"],
        input="".join(json.dumps(row, ensure_ascii=False) + "\n" for row in requests),
        capture_output=True, encoding="utf-8", timeout=60, env=env,
    )
    assert proc.returncode == 0, proc.stderr
    replies = {row["id"]: row for row in map(json.loads, proc.stdout.splitlines())}
    assert len(replies) == len(requests)
    for key, row in replies.items():
        if key != 0:
            assert not row["result"].get("isError"), row
    results = {key: payload(row) for key, row in replies.items() if key != 0}

    assert results["label"]["id"] == routine_id
    assert results["first"]["belief_ids"] == [first_id]
    assert results["recall_outside"]["items"] == results["recall_this_turn"]["items"] == []
    assert [item["id"] for item in results["recall_audit"]["items"]] == [first_id]
    assert results["cancel"] == results["cancel_retry"]
    assert results["still_scheduled"]["routine_context"][0]["occurrence_id"] == occurrence
    assert results["rank"]["related"][0]["label"] == "排练时只给摘要"
    assert results["recall"]["items"][2]["label"] == "排练时只给摘要"
    assert results["zero_recall"]["items"] == []
    assert results["zero_recall"]["hidden"] == 4

    mm = MergedMemory(sqlite_path=db, user_id=user, tz="Asia/Shanghai")
    try:
        for case, now, expected_label, evidence_text, belief_id_value in (
            ("in_window", tuesday, first_label, "排练时先说结论", first_id),
            ("outside", wednesday, "", "", ""),
            ("cancelled", cancel, "", "", ""),
            ("corrected", later, corrected_label, "我改主意了，排练时也详细讲", results["correction"]["belief_ids"][0]),
            ("replay", tuesday, first_label, "排练时先说结论", first_id),
        ):
            dt = datetime.fromisoformat(now)
            context = results[case]["routine_context"]
            assert not results[case]["routine_probes"]
            assert results[case]["query"] == query
            assert context == mm.build_context(query, now=dt).routine_context
            injected = mm.inject(query, now=dt)
            assert len(mm.inject(query, now=dt, max_chars=24)) <= 24
            assert "当前情境参考" not in mm.inject(query, now=dt, max_chars=24)
            if not expected_label:
                assert context == []
                assert "当前情境参考" not in injected
                assert all(first_label not in row["label"] for row in results[case]["related"])
                continue
            assert "用户本轮明确的要求" in results[case]["routine_policy"]
            assert context[0]["applicability"] == "possible"
            preference, = context[0]["preferences"]
            assert (preference["id"], preference["label"], preference["evidence_texts"]) == (
                belief_id_value, expected_label, [evidence_text],
            )
            assert preference["evidence"]
            assert "可能在排练" in injected and expected_label in injected
        assert results["this_turn"]["routine_context"] == []
        assert mm.inject(query, now=datetime.fromisoformat(later), max_chars=0) == ""
    finally:
        mm.close()


def test_stdio_turn_and_write_are_retryable_after_process_restart(tmp_path):
    env = dict(os.environ, PERSONA_DB=str(tmp_path / "stdio_retry.db"), PERSONA_USER_ID="retry_owner")

    def mcp_calls(*calls, user="retry_owner"):
        requests = [{"jsonrpc": "2.0", "id": i, "method": "tools/call",
                     "params": {"name": tool, "arguments": args}} for i, (tool, args) in enumerate(calls, 1)]
        proc = subprocess.run(
            [sys.executable, "-m", "personatrace.mcp_server"],
            input="".join(json.dumps(row) + "\n" for row in requests),
            capture_output=True, encoding="utf-8", timeout=60, env={**env, "PERSONA_USER_ID": user},
        )
        assert proc.returncode == 0, proc.stderr
        replies = [json.loads(line) for line in proc.stdout.splitlines()]
        assert len(replies) == len(calls)
        return replies

    turn = ("memory_turn", {"user_msg": "我喜欢深色", "operation_id": "raw-turn"})
    first_turn, = mcp_calls(turn)
    episode_id = payload(first_turn)["episode_id"]
    write = ("memory_remember", {
        "operation_id": "write-turn", "episode_id": episode_id,
        "beliefs": [{"category": "likes", "label": "喜欢深色"}],
        "intentions": [{"action": "提交周报", "ttl_hours": 48}],
    })
    first_write, = mcp_calls(write)
    retry_turn, retry_write, state, invalid = mcp_calls(
        turn, write, ("memory_state", {"expand": 1}),
        (write[0], {**write[1], "beliefs": [{"category": "likes", "label": "喜欢浅色"}]}),
    )
    assert payload(retry_turn) == payload(first_turn)
    assert payload(first_write)["beliefs"] == payload(first_write)["intentions"] == 1
    assert payload(retry_write) == payload(first_write)
    item, = payload(state)["beliefs"]
    assert item["hits"] == 1 and item["evidence"] == [episode_id]
    assert invalid["result"]["isError"] and "operation_id" in invalid["result"]["content"][0]["text"]

    foreign, foreign_state = mcp_calls(write, ("memory_state", {}), user="retry_other")
    assert foreign["result"]["isError"] and "episode_id" in foreign["result"]["content"][0]["text"]
    assert payload(foreign_state)["beliefs"] == []


def test_timeout_budget_env_override_and_defaults(monkeypatch):
    """超时从"硬编码 8s"变成可配：环境变量一票生效，慢工具默认有更长预算。"""
    monkeypatch.delenv(mcp_server.TIMEOUT_ENV, raising=False)
    monkeypatch.delenv(mcp_server.EPISODE_MODEL_ENV, raising=False)
    runner = mcp_server._ProcessRunner()
    assert runner._budget("memory_state") == mcp_server.DEFAULT_TIMEOUT
    # 只有可能碰远程依赖的工具才拿更长预算
    assert runner._budget("memory_context") == mcp_server.TOOL_TIMEOUTS["memory_context"]
    assert runner._budget("memory_episodes") == mcp_server.TOOL_TIMEOUTS["memory_episodes"]
    monkeypatch.setenv(mcp_server.EPISODE_MODEL_ENV, "local-model")
    assert runner._budget("memory_turn") == mcp_server.VECTOR_TIMEOUT
    assert runner._budget("memory_state") == mcp_server.DEFAULT_TIMEOUT

    monkeypatch.setenv(mcp_server.TIMEOUT_ENV, "3")
    runner = mcp_server._ProcessRunner()
    # 运维显式设了就是全局上限，慢工具也不能偷偷拖到 30s
    assert runner._budget("memory_state") == 3.0
    assert runner._budget("memory_context") == 3.0
    assert runner._budget("memory_turn") == 3.0

    monkeypatch.setenv(mcp_server.TIMEOUT_ENV, "not-a-number")
    monkeypatch.delenv(mcp_server.EPISODE_MODEL_ENV)
    runner = mcp_server._ProcessRunner()
    assert runner._budget("memory_state") == mcp_server.DEFAULT_TIMEOUT
    assert runner._budget("memory_context") == mcp_server.TOOL_TIMEOUTS["memory_context"]


def test_read_only_tools_are_declared_for_timeout_reporting():
    """超时错误要能说清"有没有副作用"，前提是只读集合覆盖所有读工具。"""
    read_tools = {
        "memory_state", "memory_recall", "memory_predict", "memory_context",
        "memory_agenda", "memory_episodes", "memory_routine_probe",
    }
    assert read_tools <= mcp_server.READ_ONLY_TOOLS
    write_tools = {"memory_observe", "memory_correct", "memory_remember",
                   "memory_turn", "memory_routine_feedback", "memory_routine_label"}
    assert not (write_tools & mcp_server.READ_ONLY_TOOLS)


def test_memory_prune_deletes_only_old_turns():
    """保留期要有出口，而且只删原始 turn：belief 不动，原文引用降级为缺失。"""
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    from personatrace.schema import BeliefIn

    z = ZoneInfo("Asia/Shanghai")
    now = datetime(2026, 11, 12, 12, 0, tzinfo=z)
    mm = mcp_server._merged

    old = mm.episodes.add("mcp_user", "四十天前说的话", "",
                          source="direct", ts=(now - timedelta(days=40)).timestamp())
    fresh = mm.episodes.add("mcp_user", "一小时前说的话", "",
                            source="direct", ts=(now - timedelta(hours=1)).timestamp())
    mm._write_beliefs(
        [BeliefIn(category="identity", label="名字叫小陌")],
        "四十天前说的话", now, episode_id=old.id,
    )

    result = payload(call("memory_prune", max_age_days=30, now=now.isoformat()))
    assert result["removed"] == 1
    assert mm.episodes.get(old.id) is None        # 旧 turn 走了
    assert mm.episodes.get(fresh.id) is not None  # 新 turn 留着

    # belief 不因清理而消失，但它的原文引用必须变成显式缺失
    state = payload(call("memory_state", expand=1))
    assert state["count"] == 1
    row = state["beliefs"][0]
    assert row["label"] == "名字叫小陌"
    assert row["evidence_texts"] == []
    assert row["evidence_missing"] == 1


def test_memory_prune_is_not_a_read_side_effect():
    """memory_episodes 只读，绝不能顺手删数据。"""
    assert "memory_prune" in mcp_server.HANDLERS
    assert "memory_prune" not in mcp_server.READ_ONLY_TOOLS


def test_prune_rejects_zero_instead_of_reinterpreting_it():
    """<=0 在库里是"什么都不删"，不能被钳成"删光旧数据"。"""
    mm = mcp_server._merged
    old = mm.episodes.add("mcp_user", "很久以前", "", source="direct", ts=1_000_000.0)
    resp = call("memory_prune", max_age_days=0)
    assert resp["result"]["isError"] is True
    assert "max_age_days" in resp["result"]["content"][0]["text"]
    assert mm.episodes.get(old.id) is not None     # 一条都没删


def test_prune_has_a_wider_deadline_than_the_default():
    """破坏性操作不能被默认 8s 半路杀掉，留下删了一半的库。"""
    runner = mcp_server._ProcessRunner()
    assert runner._budget("memory_prune") >= 30.0
