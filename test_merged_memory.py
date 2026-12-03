"""P1 tests for the merged write/read facade."""

import copy
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from threading import Barrier
from zoneinfo import ZoneInfo

import pytest

from personatrace.intentions import IntentStore
from personatrace.memory_v2 import MemoryBackend, MemoryV2
from personatrace.merged_memory import MergedMemory
from personatrace.schema import BeliefIn

TZ = "Asia/Shanghai"
Z = ZoneInfo(TZ)
NOW = datetime(2026, 10, 23, 10, 0, tzinfo=Z)


class FakeLLM:
    def __init__(self, payloads):
        self.payloads = [copy.deepcopy(p) for p in payloads]
        self.calls = 0

    def chat_json(self, messages, max_tokens=1600):
        self.calls += 1
        if not self.payloads:
            return None
        return self.payloads.pop(0)


def make(payloads):
    mem = MemoryV2(backend=MemoryBackend(), user_id="u")
    intents = IntentStore(":memory:", default_tz=TZ, proactive_cooldown_s=0)
    return MergedMemory(memory=mem, llm=FakeLLM(payloads), intents=intents, user_id="u", tz=TZ)


def test_remember_writes_belief_and_intention():
    mm = make([{
        "beliefs": [{
            "category": "identity", "label": "名字叫小陌",
            "confidence": 0.9, "reasoning": "用户自我介绍",
        }],
        "intentions": [{
            "action": "上课", "detail": "后天要上课",
            "due": "后天", "importance": 0.9, "confidence": 0.8,
        }],
    }])
    result = mm.remember("我叫小陌，后天要上课", now=NOW, force=True)
    assert result["status"] == "success"
    assert result["beliefs"] == 1
    assert result["intentions"] == 1

    labels = [row["label"] for row in mm.memory.state(as_of=NOW.timestamp())]
    assert "名字叫小陌" in labels

    intents = mm.intents.list("u")
    assert len(intents) == 1
    assert intents[0].title == "上课"
    assert intents[0].importance == 0.9
    assert intents[0].due_at == datetime(2026, 10, 25, tzinfo=Z).timestamp()


def test_one_off_importance_is_not_frequency():
    mm = make([{
        "beliefs": [],
        "intentions": [{
            "action": "上课", "due": "后天", "importance": 0.9,
            "confidence": 0.8,
        }],
    }])
    mm.remember("后天要上课", now=NOW, force=True)
    item = mm.intents.list("u")[0]
    assert item.importance == 0.9
    assert len(mm.intents.list("u")) == 1


def test_source_gate_and_empty_user():
    mm = make([{"beliefs": [], "intentions": [{"action": "上课", "due": "后天"}]}])
    assert mm.remember("后天要上课", now=NOW, source="attention", force=True)["status"] == "skipped"
    assert mm.memory.stats()["beliefs"] == 0
    assert mm.intents.list("u") == []

    assert mm.remember("", now=NOW, force=True)["status"] == "skipped"


def test_unparseable_due_is_not_silently_turned_into_ttl():
    mm = make([{
        "beliefs": [],
        "intentions": [{"action": "周末爬山", "due": "周末", "importance": 0.7}],
    }])
    result = mm.remember("周末去爬山", now=NOW, force=True)
    assert result["intentions"] == 0
    assert mm.intents.list("u") == []


def test_no_due_intention_gets_explicit_ttl_and_expires():
    mm = make([{
        "beliefs": [],
        "intentions": [{"action": "买牛奶", "importance": 0.7}],
    }])
    mm.remember("提醒我买牛奶", now=NOW, force=True)
    item = mm.intents.list("u")[0]
    assert item.due_at is not None
    assert abs(item.due_at - (NOW.timestamp() + 86400)) < 5

    agenda = mm.intents.render_agenda("u", now=NOW)
    assert "买牛奶" in agenda
    assert mm.intents.render_agenda("u", now=NOW + timedelta(days=1, seconds=1)) == ""


def test_pydantic_error_is_retried():
    mm = make([
        {"beliefs": [{"category": "not_a_category", "label": "坏数据"}], "intentions": []},
        {"beliefs": [{"category": "identity", "label": "名字叫小陌"}], "intentions": []},
    ])
    result = mm.remember("我叫小陌", now=NOW, force=True)
    assert result["beliefs"] == 1
    assert mm.llm.calls == 2


def test_inject_includes_agenda_and_dated_belief():
    mm = make([{
        "beliefs": [{
            "category": "goals", "label": "周五要演示",
            "confidence": 0.9, "due": "周五", "reasoning": "客户演示",
        }],
        "intentions": [{
            "action": "上课", "due": "后天", "importance": 0.9,
            "confidence": 0.8,
        }],
    }])
    mm.remember("周五要演示，后天要上课", now=NOW, force=True)
    text = mm.inject("我那个 deadline 是几号", now=NOW)
    assert "【短期任务】" in text
    assert "上课" in text
    assert "【和日期有关的】" in text
    assert "周五要演示" in text
    assert "截止" in text


def test_build_context_enriches_only_selected_rows():
    mm = make([])
    mm.write(beliefs=[{
        "category": "identity", "label": "名字叫小陌",
        "reasoning": "用户自我介绍", "evidence_text": "我叫小陌",
    }], now=NOW)
    pack = mm.build_context("我叫什么", now=NOW)
    assert pack.pinned
    row = pack.pinned[0]
    assert row["reasoning"] == "用户自我介绍"
    assert "我叫小陌" in row["evidence_texts"]


def test_build_context_returns_structured_sections():
    mm = make([{
        "beliefs": [{"category": "identity", "label": "名字叫小陌"}],
        "intentions": [],
    }])
    mm.remember("我叫小陌", now=NOW, force=True)
    pack = mm.build_context("我叫什么", now=NOW)
    assert any(row["label"] == "名字叫小陌" for row in pack.pinned)
    assert isinstance(pack.agenda_lines, list)


def test_sqlite_path_persists_beliefs_and_intents(tmp_path):
    path = str(tmp_path / "merged.db")
    llm = FakeLLM([{
        "beliefs": [{"category": "identity", "label": "名字叫小陌"}],
        "intentions": [{"action": "上课", "due": "后天", "importance": 0.9}],
    }])
    first = MergedMemory(llm=llm, user_id="u", tz=TZ, sqlite_path=path)
    first.remember("我叫小陌，后天要上课", now=NOW, force=True)

    second = MergedMemory(llm=FakeLLM([]), user_id="u", tz=TZ, sqlite_path=path)
    assert any(row["label"] == "名字叫小陌" for row in second.memory.state(as_of=NOW.timestamp()))
    assert [item.title for item in second.intents.list("u")] == ["上课"]


def test_hidden_hint_survives_truncation():
    mm = make([])
    for index in range(6):
        mm.memory.observe("likes", f"喜欢东西{index}", track="work", ts=NOW.timestamp())
    text = mm.inject("随便", now=NOW, k=2, max_chars=80)
    assert "另有" in text
    assert "memory_recall" in text
    assert len(text) >= 20

def test_default_constructor_uses_one_durable_file(tmp_path, monkeypatch):
    db = tmp_path / "one.db"
    monkeypatch.setenv("PERSONA_DB", str(db))
    first = MergedMemory(user_id="alice")
    first.write(
        beliefs=[{"category": "identity", "label": "名字叫小陌"}],
        intentions=[{"action": "交报告", "due": "后天"}],
        source="direct",
        now=NOW,
    )
    first.record_turn("上次说要交报告", "收到", session_id="s1", now=NOW)
    first.close()

    second = MergedMemory(user_id="alice")
    try:
        assert [row["label"] for row in second.memory.state(as_of=NOW.timestamp())] == ["名字叫小陌"]
        assert [item.title for item in second.intents.list("alice")] == ["交报告"]
        assert second.episodes_search("报告", limit=2)[0]["user_msg"] == "上次说要交报告"
    finally:
        second.close()


def test_write_does_not_silently_truncate_to_four():
    mm = make([])
    result = mm.write(
        beliefs=[{"category": "likes", "label": f"喜欢测试项{index}"} for index in range(6)],
        intentions=[{"action": f"任务{index}", "importance": 0.5} for index in range(6)],
        now=NOW,
    )
    assert result["requested_beliefs"] == 6
    assert result["requested_intentions"] == 6
    assert result["beliefs"] == 6
    assert result["intentions"] == 6
    assert result["distinct_beliefs"] == 6
    assert result["distinct_intentions"] == 6
    assert result["dropped_beliefs"] == 0
    assert result["dropped_intentions"] == 0
    assert len(mm.memory.state(as_of=NOW.timestamp())) == 6
    assert len(mm.intents.list("u")) == 6


def test_write_preserves_negated_preference_as_separate_evidence():
    mm = MergedMemory(sqlite_path=":memory:")
    try:
        for positive, negative in (
            ("排练期间我希望你主动问我需不需要帮忙", "排练期间我不希望你主动问我需不需要帮忙"),
            ("During rehearsals I want you to ask if I need help", "During rehearsals I don't want you to ask if I need help"),
            ("During rehearsals I don't want you to stop asking if I need help", "During rehearsals I want you to stop asking if I need help"),
        ):
            first, second = [mm.write(beliefs=[{"category": "style_notes", "label": label}], now=NOW)
                             for label in (positive, negative)]
            assert first["belief_ids"] != second["belief_ids"]
        assert all(row["hits"] == 1 for row in mm.memory.state(as_of=NOW.timestamp()))
    finally:
        mm.close()


def test_write_dedups_paraphrased_preference():
    mm = make([])
    mm.write(beliefs=[{"category": "likes", "label": "喜欢深色主题"}], now=NOW)
    mm.write(beliefs=[{"category": "likes", "label": "偏好深色主题"}], now=NOW)

    rows = mm.memory.state(as_of=NOW.timestamp())
    assert [(row["label"], row["hits"]) for row in rows] == [("喜欢深色主题", 2)]


def test_replayed_episode_cannot_restore_superseded_belief_or_completed_intention(tmp_path):
    mm = MergedMemory(sqlite_path=str(tmp_path / "retry.db"), user_id="u")
    try:
        episode = mm.record_turn("我偏好先看摘要，明天交周报", now=NOW)["episode_id"]
        old = {"category": "style_notes", "label": "偏好先看摘要"}
        task = {"action": "交周报", "ttl_hours": 72}
        first = mm.write([old], [task], episode_id=episode, now=NOW)
        completed_at = NOW + timedelta(minutes=3)
        mm.intents.complete(first["intent_ids"][0], now=completed_at)
        replay = mm.write([old], [task], episode_id=episode, now=completed_at)
        assert replay["belief_ids"] == first["belief_ids"]
        assert mm.memory.state(as_of=completed_at.timestamp())[0]["hits"] == 1
        assert mm.intents.get(first["intent_ids"][0]).status == "done"

        first_id, = first["belief_ids"]
        later = NOW + timedelta(days=1)
        correction = {"category": "style_notes", "label": "喜欢详细分析", "supersedes": first_id}
        new_id, = mm.write([correction], now=later, operation_id="switch-to-detail")["belief_ids"]
        mm.write([old, {**old, "label": "喜欢先看摘要"}], now=later)
        assert [row["id"] for row in mm.memory.state(as_of=later.timestamp())] == [new_id]
        restored = mm.write([{**old, "supersedes": new_id}], now=later + timedelta(seconds=1))
        assert restored["belief_ids"] == [first_id]
        retried_correction = mm.write([correction], now=later, operation_id="switch-to-detail")
        assert retried_correction["belief_ids"] == [new_id]
        assert [row["id"] for row in mm.memory.state(as_of=(later + timedelta(seconds=1)).timestamp())] == [first_id]
    finally:
        mm.close()


def test_foreign_episode_is_rejected_before_writing_any_items(tmp_path):
    db = str(tmp_path / "shared.db")
    owner = MergedMemory(sqlite_path=db, user_id="owner")
    other = MergedMemory(sqlite_path=db, user_id="other")
    try:
        eid = owner.record_turn("测试原话", now=NOW)["episode_id"]
        with pytest.raises(ValueError, match="episode_id"):
            other.write([{"category": "likes", "label": "喜欢深色"}], [{"action": "交周报"}], episode_id=eid, now=NOW)
        with pytest.raises(ValueError, match="episode_id"):
            other.observe_routine("排练", episode_id=eid, now=NOW)
        assert owner.episodes.get(eid).belief_ids == []
        assert owner.episodes.get(eid).intention_ids == []
        assert other.memory.state(as_of=NOW.timestamp()) == []
        assert other.intents.list("other") == []
    finally:
        other.close()
        owner.close()


def test_injected_kernel_uses_one_owner_for_all_stores():
    kernel = MemoryV2(backend=MemoryBackend(), user_id="alice")
    with pytest.raises(ValueError, match="user_id"):
        MergedMemory(memory=kernel, user_id="bob")
    mm = MergedMemory(memory=kernel)
    try:
        eid = mm.record_turn("my note", now=NOW)["episode_id"]
        assert mm.episodes.get(eid).user_id == mm.user_id == "alice"
    finally:
        mm.close()


def test_shared_sqlite_keeps_delimited_user_ids_separate_and_reuses_legacy_ids(tmp_path):
    import uuid

    path = str(tmp_path / "multi-user.db")
    owner = MergedMemory(sqlite_path=path, user_id="group:one")
    other = MergedMemory(sqlite_path=path, user_id="group")
    try:
        e1 = owner.record_turn("hello", "owner reply", now=NOW, session_id="chat")["episode_id"]
        i1 = owner.intents.upsert(owner.user_id, "review", detail="owner detail").id
        r1 = owner.label_routine("review", time="19:00", weekdays=[2], now=NOW)["id"]
        # Simulate the stored UUIDs from before tuple-safe identity. The
        # original owner can still address the old records after upgrading.
        old_e = str(uuid.uuid5(uuid.NAMESPACE_URL, f"group:one:chat:{NOW.timestamp():.3f}:hello"))
        old_i = str(uuid.uuid5(uuid.NAMESPACE_DNS, "group:one:review:none:"))
        old_r = str(uuid.uuid5(uuid.NAMESPACE_URL, "group:one:review:19:00:2:1"))
        with owner.episodes.conn as conn:
            for table, old, new in (("episodes", old_e, e1), ("intentions", old_i, i1), ("routines", old_r, r1)):
                conn.execute(f"UPDATE {table} SET id=? WHERE id=?", (old, new))
        assert owner.record_turn("hello", "owner reply", now=NOW, session_id="chat")["episode_id"] == old_e
        assert owner.intents.upsert(owner.user_id, "review", detail="owner detail").id == old_i
        assert owner.label_routine("review", time="19:00", weekdays=[2], now=NOW)["id"] == old_r
        e2 = other.record_turn("hello", "own reply", now=NOW, session_id="one:chat")["episode_id"]
        i2 = other.intents.upsert(other.user_id, "one:review", detail="own detail")
        r2 = other.label_routine("one:review", time="19:00", weekdays=[2], status="ended", now=NOW)
        assert e2 != old_e and other.episodes.get(e2).ai_reply == "own reply"
        assert i2.id != old_i and owner.intents.get(old_i).detail == "owner detail"
        assert r2["id"] != old_r and owner.routines.get(old_r).status == "candidate"
        assert other.observe_routine("one:review", time="19:00", weekdays=[2], now=NOW)["id"] == r2["id"]
    finally:
        other.close()
        owner.close()


def test_write_without_episode_can_retry_partial_batch(tmp_path, monkeypatch):
    path = str(tmp_path / "retry_partial.db")
    mm = MergedMemory(sqlite_path=path, user_id="u")
    beliefs = [{"category": "likes", "label": "喜欢深色"}]
    intentions = [{"action": "交周报", "ttl_hours": 48}]

    def fail_upsert(*args, **kwargs):
        raise OSError("simulated storage interruption")

    monkeypatch.setattr(mm.intents, "upsert", fail_upsert)
    try:
        partial = mm.write(beliefs, intentions, operation_id="partially-committed")
        assert partial["beliefs"] == partial["dropped_intentions"] == 1
    finally:
        mm.close()
    mm = MergedMemory(sqlite_path=path, user_id="u")
    try:
        retry = mm.write(beliefs, intentions, operation_id="partially-committed")
        assert retry["belief_ids"] == partial["belief_ids"]
        assert retry["intentions"] == 1
        assert mm.memory.state()[0]["hits"] == 1
        with pytest.raises(ValueError, match="operation_id"):
            mm.write(beliefs, [], operation_id="partially-committed")
    finally:
        mm.close()


def test_concurrent_retry_counts_once_across_sqlite_connections(tmp_path):
    path = str(tmp_path / "concurrent_retry.db")
    left = MergedMemory(sqlite_path=path, user_id="u")
    right = MergedMemory(sqlite_path=path, user_id="u")
    barrier = Barrier(2)
    episode = left.record_turn("我喜欢深色，明天交周报", now=NOW)["episode_id"]

    def send(memory):
        barrier.wait(timeout=10)
        return memory.write(
            [{"category": "likes", "label": "喜欢深色"}],
            [{"action": "交周报", "ttl_hours": 48}],
            episode_id=episode,
        )

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(send, left)
            second = pool.submit(send, right)
            assert first.result(timeout=20) == second.result(timeout=20)
        assert left.memory.state(as_of=NOW.timestamp())[0]["hits"] == 1
        intent, = right.intents.list("u")
        events = right.intents.conn.execute("SELECT kind FROM intent_events WHERE intention_id=?", (intent.id,))
        assert [row["kind"] for row in events] == ["created"]
        turn = left.episodes.get(episode)
        assert len(turn.belief_ids) == len(turn.intention_ids) == 1
    finally:
        right.close()
        left.close()


def test_intention_and_targeted_correction_do_not_scan_unrelated_beliefs(tmp_path, monkeypatch):
    mm = MergedMemory(sqlite_path=str(tmp_path / "lookup.db"), user_id="u")
    try:
        old_id, = mm.write([{"category": "style_notes", "label": "brief"}], now=NOW)["belief_ids"]
        monkeypatch.setattr(mm.memory, "state", lambda **kwargs: pytest.fail("unexpected full scan"))
        assert mm.write(intentions=[{"action": "send report", "ttl_hours": 24}], now=NOW)["intentions"] == 1
        result = mm.write([{"category": "style_notes", "label": "detailed", "supersedes": old_id}],
                          now=NOW + timedelta(days=1))
        assert result["beliefs"] == 1
    finally:
        mm.close()


def test_collected_correction_never_returns_a_phantom_belief(tmp_path):
    mm = MergedMemory(sqlite_path=str(tmp_path / "collected.db"), user_id="u")
    try:
        old_id, = mm.write([{"category": "style_notes", "label": "brief"}], now=NOW)["belief_ids"]
        correction = [{"category": "style_notes", "label": "detailed", "supersedes": old_id}]
        args = {"operation_id": "correction", "now": NOW + timedelta(days=1)}
        new_id, = mm.write(correction, **args)["belief_ids"]
        receipt_key = f"belief-deliveries:u:{new_id}"
        assert mm.memory.gc(threshold=1.01)["removed"] == 2
        assert not mm.memory.b.hgetall(receipt_key)
        # A database collected by older versions can retain just the delivery receipt.
        mm.memory.b.hset(receipt_key, {"operation:correction": "1"})
        result = mm.write(correction, **args)
        assert result["belief_ids"] == []
        assert result["dropped_beliefs"] == 1
    finally:
        mm.close()


def test_embedding_cache_eviction_preserves_all_vectors_for_this_recall():
    from personatrace.merged_memory import _VEC_CACHE_LIMIT

    batches = []

    def embed(texts):
        batches.append(list(texts))
        return [[float(len(text)), 1.0] for text in texts]

    mm = MergedMemory(sqlite_path=":memory:", embed_fn=embed)
    try:
        rows = [{"id": str(index), "label": f"label {index}"} for index in range(_VEC_CACHE_LIMIT + 2)]
        query, vectors = mm._embed_for("query", rows)
        assert query == [5.0, 1.0]
        assert len(vectors) == len(rows)
        assert len(mm._vec_cache) == _VEC_CACHE_LIMIT
        query, vectors = mm._embed_for("query", list(reversed(rows)))
        assert query == [5.0, 1.0] and len(vectors) == len(rows)
        assert len(batches[1]) == 3
    finally:
        mm.close()


def test_historical_context_uses_original_support_on_reinforced_belief():
    mm = make([])
    try:
        first = {"category": "likes", "label": "I prefer dark mode", "reasoning": "first reason",
                 "evidence_text": "the screen feels too bright"}
        later = {**first, "label": "My preference is dark mode", "reasoning": "another reason",
                 "evidence_text": "it makes the text easier to read"}
        result = mm.write(beliefs=[first], now=NOW)
        assert mm.write(beliefs=[later], now=NOW + timedelta(days=1))["belief_ids"] == result["belief_ids"]
        item, = mm.build_context("dark mode", now=NOW).related
        assert (item["hits"], item["reasoning"], item["evidence_texts"]) == (1, "first reason", [first["evidence_text"]])
    finally:
        mm.close()


def test_routine_evidence_cannot_appear_before_its_source_turn(tmp_path):
    path = str(tmp_path / "routine-evidence.db")
    mm = MergedMemory(user_id="u", sqlite_path=path, tz=TZ)
    activity = NOW - timedelta(days=1)
    try:
        eid = mm.record_turn("昨天十点游泳，以后每周这天还有课。", now=NOW)["episode_id"]
        with pytest.raises(ValueError, match="source turn"):
            mm.observe_routine("游泳", episode_id=eid, time="10:00", occurrence_date=activity.date(), now=activity)
        with pytest.raises(ValueError, match="source turn"):
            mm.label_routine("上课", episode_id=eid, weekdays=[activity.isoweekday()],
                             time="10:00", status="confirmed", now=activity)
        processed = NOW + timedelta(days=2)
        with pytest.raises(ValueError, match="after its source turn"):
            mm.observe_routine("未发生", episode_id=eid, occurrence_date=NOW.date(), time="23:00", now=processed)
        with pytest.raises(ValueError, match="future occurrence_date"):
            mm.observe_routine("次日计划", episode_id=eid, occurrence_date=(NOW + timedelta(days=1)).date(),
                               time="10:00", now=processed)
        assert mm.routines.list("u") == []
        # A later report may describe an earlier activity. The two times have
        # different jobs, even if the caller expresses the report time in UTC.
        observed = mm.observe_routine("游泳", episode_id=eid, occurrence_date=activity.date(),
                                      time="10:00", now=NOW.astimezone(ZoneInfo("UTC")))
        label = mm.label_routine("上课", episode_id=eid, weekdays=[activity.isoweekday()],
                                 time="10:00", status="confirmed", now=NOW)
    finally:
        mm.close()
    mm = MergedMemory(user_id="u", sqlite_path=path, tz=TZ)
    try:
        assert not mm.routine_probes(now=activity)
        assert not mm.build_context("", now=activity).routine_context
        later = activity + timedelta(days=7)
        assert mm.routine_probes(now=later)[0]["routine_id"] == observed["id"]
        assert mm.build_context("", now=later).routine_context[0]["routine_id"] == label["id"]
    finally:
        mm.close()


def test_routine_permissions_and_exact_label_scope():
    mm = make([])
    try:
        schedule = mm.label_routine("排练", time="10:00", status="confirmed", allow_probe=False, now=NOW)
        mm.label_routine("私人活动", time="10:00", status="confirmed", sensitivity="private", now=NOW)
        mm.label_routine("私人候选", time="10:00", status="candidate", sensitivity="private", now=NOW)
        general = {"category": "style_notes", "label": "先给摘要"}
        scoped = {**general, "routine_id": schedule["id"]}
        result = mm.write(beliefs=[general, scoped], now=NOW)
        general_id, scoped_id = result["belief_ids"]
        assert general_id != scoped_id
        context = mm.build_context("先给摘要", now=NOW)
        assert not context.routine_probes
        routine, = context.routine_context
        assert routine["action"] == "排练" and routine["preferences"][0]["id"] == scoped_id
        assert [item["id"] for item in context.related] == [general_id]
    finally:
        mm.close()


def test_write_dedups_possessive_variant():
    mm = make([])
    mm.write(beliefs=[{"category": "identity", "label": "名字叫小陌"}], now=NOW)
    mm.write(beliefs=[{"category": "identity", "label": "我的名字叫小陌"}], now=NOW)
    assert [row["label"] for row in mm.memory.state(as_of=NOW.timestamp())] == ["名字叫小陌"]


def test_write_does_not_merge_different_deadlines():
    mm = make([])
    mm.write(beliefs=[{"category": "goals", "label": "周五要演示", "due": "周五"}], now=NOW)
    mm.write(beliefs=[{"category": "goals", "label": "下周三演示", "due": "下周三"}], now=NOW)
    assert len(mm.memory.state(as_of=NOW.timestamp())) == 2


def test_write_does_not_merge_similar_but_different_labels():
    mm = make([])
    mm.write(beliefs=[{"category": "likes", "label": "喜欢猫"}], now=NOW)
    mm.write(beliefs=[{"category": "likes", "label": "喜欢猫毛"}], now=NOW)
    assert len(mm.memory.state(as_of=NOW.timestamp())) == 2


def test_write_does_not_merge_one_character_month_change():
    """Short labels need near-identity; 0.88 is not a paraphrase."""
    mm = make([])
    mm.write(beliefs=[{"category": "goals", "label": "计划明年三月去日本东京旅行"}], now=NOW)
    mm.write(beliefs=[{"category": "goals", "label": "计划明年四月去日本东京旅行"}], now=NOW)
    labels = {row["label"] for row in mm.memory.state(as_of=NOW.timestamp())}
    assert labels == {"计划明年三月去日本东京旅行", "计划明年四月去日本东京旅行"}


def test_write_does_not_merge_one_character_proper_noun():
    mm = make([])
    mm.write(beliefs=[{"category": "explicit_facts", "label": "项目代号是 Astra"}], now=NOW)
    mm.write(beliefs=[{"category": "explicit_facts", "label": "项目代号是 Atlas"}], now=NOW)
    labels = {row["label"] for row in mm.memory.state(as_of=NOW.timestamp())}
    assert labels == {"项目代号是 Astra", "项目代号是 Atlas"}


def test_write_does_not_merge_different_amounts():
    mm = make([])
    mm.write(beliefs=[{"category": "explicit_facts", "label": "预算是一万二千元"}], now=NOW)
    mm.write(beliefs=[{"category": "explicit_facts", "label": "预算是一万五千元"}], now=NOW)
    labels = {row["label"] for row in mm.memory.state(as_of=NOW.timestamp())}
    assert labels == {"预算是一万二千元", "预算是一万五千元"}

def test_remember_stores_episode_and_retrospective_context():
    mm = make([{
        "beliefs": [{"category": "identity", "label": "名字叫小陌"}],
        "intentions": [],
    }])
    result = mm.remember("我叫小陌", now=NOW, force=True, session_id="s1")
    assert result["episode_id"]
    hits = mm.episodes_search("小陌")
    assert hits and hits[0]["user_msg"] == "我叫小陌"
    assert hits[0]["belief_ids"] == result["belief_ids"]

    pack = mm.build_context("上次我们说了什么", now=NOW)
    assert pack.episodes and pack.episodes[0]["user_msg"] == "我叫小陌"


def test_record_turn_then_link_structured_beliefs():
    mm = make([])
    turn = mm.record_turn("每周二晚上去上课", session_id="s1", now=NOW)
    assert turn["episode_id"]
    written = mm.write(
        beliefs=[{"category": "goals", "label": "每周二晚上去上课"}],
        episode_id=turn["episode_id"], now=NOW,
    )
    assert written["episode_id"] == turn["episode_id"]
    episode = mm.episodes_search("上课")[0]
    assert written["belief_ids"][0] in episode["belief_ids"]


def test_label_routine_appears_in_context_probe():
    mm = make([])
    labeled = mm.label_routine(
        "attend class", time="10:00", weekdays=[5],
        anchor_date="2026-10-16", status="candidate", now=NOW,
    )
    assert labeled["weekdays"] == [5]
    pack = mm.build_context("随便", now=NOW)
    assert pack.routine_probes
    assert pack.routine_probes[0]["action"] == "attend class"
    confirmed = mm.routine_feedback(pack.routine_probes[0]["probe_id"], "confirmed", now=NOW)
    assert confirmed["status"] == "confirmed"


def test_sqlite_path_persists_episodes(tmp_path):
    path = str(tmp_path / "merged.db")
    first = MergedMemory(llm=FakeLLM([]), user_id="u", tz=TZ, sqlite_path=path)
    turn = first.record_turn("上次说要搬家", now=NOW)
    assert turn["episode_id"]

    second = MergedMemory(llm=FakeLLM([]), user_id="u", tz=TZ, sqlite_path=path)
    hits = second.episodes_search("搬家")
    assert hits and hits[0]["user_msg"] == "上次说要搬家"

def test_english_temporal_query_opens_episode_context():
    mm = make([])
    mm.record_turn("I met my aunt last week", now=NOW)
    pack = mm.build_context("How many weeks ago did I meet my aunt?", now=NOW)
    assert pack.episodes
    assert "aunt" in pack.episodes[0]["user_msg"]


def test_personal_query_recalls_relevant_turns_without_an_explicit_lookback():
    mm = make([])
    try:
        useful = mm.record_turn("I like watercolors and draw botanicals.", "Try a travel watercolor set.",
                                session_id="art", now=NOW)["episode_id"]
        mm.record_turn("I like hosting pizza parties.", session_id="food", now=NOW)
        mm.record_turn("I like opaque watercolors.", session_id="later", now=NOW + timedelta(days=2))
        query = "Can you recommend watercolors for me?"
        pack = mm.build_context(query, now=NOW + timedelta(days=1))
        assert [row["id"] for row in pack.episodes] == [useful]
        assert "travel watercolor set" in mm.inject(query, now=NOW + timedelta(days=1))
        assert mm.build_context("Can you recommend something for me?", now=NOW).episodes == []
        assert mm.build_context("How do I order a pizza?", now=NOW).episodes == []
    finally:
        mm.close()


def test_inject_preserves_a_late_matching_sentence_inside_a_long_turn():
    mm = make([])
    try:
        filler = "The rehearsal room was full of narrow folding chairs. " * 24
        mm.record_turn(filler + "My clarinet has a cracked mouthpiece.", now=NOW)
        injected = mm.inject("What did I say about my clarinet mouthpiece last time?",
                             now=NOW + timedelta(days=1), max_chars=200)
        assert len(injected) <= 200
        assert "My clarinet has a cracked mouthpiece." in injected
    finally:
        mm.close()


def test_linked_episode_distinguishes_an_obsolete_fact_from_the_current_value():
    mm = make([])
    try:
        old = mm.record_turn("My loan approval was 350000.", now=NOW)["episode_id"]
        old_id, = mm.write([{"category": "explicit_facts", "label": "loan approval 350000"}],
                           episode_id=old)["belief_ids"]
        later = NOW + timedelta(days=1)
        new = mm.record_turn("My loan approval is now 400000.", now=later)["episode_id"]
        new_id, = mm.write([{"category": "explicit_facts", "label": "loan approval 400000", "supersedes": old_id}],
                           episode_id=new)["belief_ids"]
        query = "How much is my loan approval?"
        historical, = mm.build_context(query, now=NOW).episodes
        assert historical["id"] == old
        assert not historical.get("belief_updates")
        episodes = {entry["id"]: entry for entry in mm.build_context(query, now=later).episodes}
        assert episodes[old]["belief_updates"][0]["replacement"] == {
            "id": new_id, "label": "loan approval 400000", "evidence": [new],
        }
        assert "已失效" in mm.inject(query, now=later)
        latest = later + timedelta(days=1)
        latest_id, = mm.write(
            [{"category": "explicit_facts", "label": "loan approval 450000", "supersedes": new_id}],
            now=latest,
        )["belief_ids"]
        updated = {entry["id"]: entry for entry in mm.build_context(query, now=latest).episodes}
        assert updated[old]["belief_updates"][0]["replacement"]["id"] == latest_id
    finally:
        mm.close()



def test_expand_returns_the_original_turn_through_the_episode():
    """主写入链路只记 evidence=episode_id，expand 必须能取回那轮原话。

    这是回归测试：没有第二跳解析时，belief 的原文在 episodes 表里，
    回表永远返回空数组，expand 等于形状好看但永远空转。
    """
    mm = make([])
    text = "我打算今年学 Rust，但是怕没时间"
    ep = mm.episodes.add("u", text, "", source="direct", ts=NOW.timestamp(), session_id="s1")
    mm._write_beliefs(
        [BeliefIn(category="goals", label="想学 Rust", confidence=0.8, reasoning="多次提到")],
        text, NOW, episode_id=ep.id,
    )
    row = mm.memory.state(as_of=NOW.timestamp(), expand=1)[0]
    assert row["evidence"] == [ep.id]              # 存的是指针，不是原文副本
    assert row["evidence_texts"] == [text]
    assert row["evidence_missing"] == 0


def test_evidence_resolver_refuses_another_users_episode():
    """跨用户命中是命名空间错误：必须拒绝，且不能当成"没有证据"悄悄吞掉。"""
    mm = make([])
    ep = mm.episodes.add("u", "我的原话", "", source="direct", ts=NOW.timestamp())
    assert mm._resolve_evidence("u", ep.id) == "我的原话"
    assert mm._resolve_evidence("someone_else", ep.id) == ""
    assert mm._resolve_evidence("u", "missing-id") == ""


def test_remember_timeout_does_not_break_clients_without_the_kwarg():
    """自定义 LLM 的 chat_json 没有 timeout 形参：传了也不能把抽取搞崩。"""
    mm = make([{
        "beliefs": [{"category": "identity", "label": "名字叫小陌"}],
        "intentions": [],
    }])
    result = mm.remember("我叫小陌", now=NOW, force=True, timeout=5.0)
    assert result["status"] == "success"
    assert result["beliefs"] == 1


def test_logic_dropped_beliefs_counts_write_failures():
    """通过校验但写盘失败必须计数：以前 dropped_beliefs 写死 0，会骗宿主。"""
    mm = make([])

    def boom(*args, **kwargs):
        raise RuntimeError("disk full")

    mm.memory.observe = boom
    result = mm.write(
        [{"category": "identity", "label": "名字叫小陌"}], source="direct", now=NOW,
    )
    assert result["beliefs"] == 0
    assert result["invalid_beliefs"] == 0
    assert result["dropped_beliefs"] == 1
    assert result["status"] == "no_change"


def test_invalid_beliefs_stay_separate_from_dropped():
    """类别不认识是 invalid（校验失败），不是 dropped（写盘失败），两者不能混。"""
    mm = make([])
    result = mm.write([{"category": "not_a_category", "label": "随便"}],
                      source="direct", now=NOW)
    assert result["invalid_beliefs"] == 1
    assert result["dropped_beliefs"] == 0


def test_remember_reports_dropped_beliefs_and_no_result_reason():
    # 没配 LLM：no_result 要能说清是"没配"还是"抽取失败"
    no_llm = MergedMemory(
        memory=MemoryV2(backend=MemoryBackend(), user_id="u"),
        intents=IntentStore(":memory:", default_tz=TZ),
        user_id="u", tz=TZ,
    )
    empty = no_llm.remember("你好", now=NOW, force=True)
    assert empty["status"] == "no_result"
    assert empty["reason"] == "llm_not_configured"

    # 配了 LLM 但抽不出来：理由必须不同
    barren = make([]).remember("你好", now=NOW, force=True)
    assert barren["status"] == "no_result"
    assert barren["reason"] == "extraction_failed"

    mm2 = make([{"beliefs": [{"category": "identity", "label": "名字叫小陌"}],
                 "intentions": []}])

    def boom(*args, **kwargs):
        raise RuntimeError("disk full")

    mm2.memory.observe = boom
    result = mm2.remember("我叫小陌", now=NOW, force=True)
    assert result["beliefs"] == 0
    assert result["dropped_beliefs"] == 1
    assert result["status"] == "no_change"
