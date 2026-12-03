"""Episode store tests: raw turns, provenance links, retrospective search."""

import sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from personatrace.episodes import EpisodeStore, has_retrospective

TZ = "Asia/Shanghai"
Z = ZoneInfo(TZ)
NOW = datetime(2026, 10, 27, 19, 5, tzinfo=Z)


NIGHT_SHIFT = {
    "action": "夜班", "phase": "end", "precision": "recent",
    "local_date": None, "local_time": None, "time_expression": "刚",
    "evidence": "刚下夜班", "timezone": TZ,
}


def test_activity_reports_upgrade_and_replay_keep_first_visibility(tmp_path):
    path = str(tmp_path / "episodes.db")
    previous = EpisodeStore(path)
    try:
        source = previous.add("u", "刚下夜班，昨天19:00开始值班，后来还清点了库存。今天还在整理，大概晚饭后开始。", ts=100)
        previous.conn.executescript(
            "DROP TRIGGER delete_episode_activity_reports; DROP TABLE episode_activity_reports;"
        )
    finally:
        previous.close()

    saved = EpisodeStore(path)
    minute = {
        **NIGHT_SHIFT, "phase": "start", "precision": "minute",
        "local_time": "19:00", "evidence": "昨天19:00开始值班", "time_expression": "昨天19:00",
    }
    unknown = {
        **NIGHT_SHIFT, "action": "库存清点", "phase": "occurrence", "precision": "unknown",
        "time_expression": None, "evidence": "清点了库存",
    }
    approximate = {
        **NIGHT_SHIFT, "action": "整理", "phase": "ongoing", "precision": "approximate",
        "local_date": "1970-01-01", "time_expression": "大概晚饭后", "evidence": "今天还在整理，大概晚饭后开始",
    }
    try:
        assert saved.activity_reports("u", source.id) == []
        saved.save_activity_reports("u", source.id, [NIGHT_SHIFT, minute], recorded_at=120)
        saved.save_activity_reports("u", source.id, [unknown, approximate], recorded_at=130)
    finally:
        saved.close()

    reopened = EpisodeStore(path)
    try:
        inverse_keys = dict(reversed(list(NIGHT_SHIFT.items())))
        reopened.save_activity_reports("u", source.id, [minute, inverse_keys, minute], recorded_at=110)
        reopened.save_activity_reports("u", source.id, [NIGHT_SHIFT], recorded_at=150)
        assert reopened.activity_reports("u", source.id, known_as_of=119.999) == []
        assert reopened.activity_reports("u", source.id, known_as_of=120) == [NIGHT_SHIFT, minute]
        assert reopened.activity_reports("u", source.id, known_as_of=130) == [NIGHT_SHIFT, minute, unknown, approximate]
        assert reopened.activity_reports("u", source.id) == [NIGHT_SHIFT, minute, unknown, approximate]
        assert reopened.activity_reports("other", source.id) == []
    finally:
        reopened.close()


def test_activity_reports_check_ownership_evidence_and_clock_before_storing():
    store = EpisodeStore()
    try:
        source = store.add("u", "刚下夜班", "已经完成巡检，19:00见", ts=100)
        for evidence_id in (source.id, "missing"):
            with pytest.raises(ValueError, match="belong to this user"):
                store.save_activity_reports("other", evidence_id, [NIGHT_SHIFT], recorded_at=100)
        for ts in (99.5, None, False, "100", float("inf"), float("nan")):
            with pytest.raises(ValueError, match="recorded_at"):
                store.save_activity_reports("u", source.id, [NIGHT_SHIFT], recorded_at=ts)
        for invalid, match in (
            ({"evidence": "已经完成巡检"}, "evidence"),
            ({"time_expression": "19:00"}, "time_expression"),
            ({"phase": "ended"}, "phase"),
            ({"precision": "undefined"}, "precision"),
            ({"precision": "day"}, "local_date"),
            ({"local_date": "2026-02-30"}, "local_date"),
            ({"precision": "minute"}, "local_time"),
            ({"precision": "minute", "local_time": "24:00"}, "local_time"),
            ({"local_time": "19:00"}, "local_time"),
            ({"timezone": "Invalid/Timezone"}, "timezone"),
        ):
            with pytest.raises(ValueError, match=match):
                store.save_activity_reports("u", source.id, [NIGHT_SHIFT, {**NIGHT_SHIFT, **invalid}], recorded_at=100)
            assert store.activity_reports("u", source.id) == []
    finally:
        store.close()


@pytest.mark.parametrize("query", ["", "夜班"])
def test_search_batches_only_final_hits_with_report_replay_boundary(query):
    store = EpisodeStore()
    try:
        ids = [store.add("u", f"第{i}次刚下夜班", ts=100 + i).id for i in range(3)]
        for episode_id in ids:
            store.save_activity_reports("u", episode_id, [NIGHT_SHIFT], recorded_at=120)
        past = store.search("u", query, before=119)
        assert len(past) == 3 and all("activity_reports" not in row for row in past)
        traced = []
        store.conn.set_trace_callback(traced.append)
        hits = store.search("u", query, before=120, limit=2)
        assert len(hits) == 2 and all(row["activity_reports"] == [NIGHT_SHIFT] for row in hits)
        report_query, = (sql for sql in traced if "FROM episode_activity_reports" in sql)
        for episode_id in ids:
            assert (episode_id in report_query) == any(row["id"] == episode_id for row in hits)
    finally:
        store.close()


def test_activity_reports_follow_episode_delete_prune_and_purge(tmp_path):
    path = str(tmp_path / "episodes.db")
    store = EpisodeStore(path)
    try:
        old, exact, new, external, foreign = [
            store.add(user, "刚下夜班", ts=timestamp)
            for user, timestamp in (("u", 100), ("u", 101), ("u", 102), ("u", 103), ("v", 100))
        ]
        for episode in (old, exact, new, external, foreign):
            store.save_activity_reports(episode.user_id, episode.id, [NIGHT_SHIFT], recorded_at=105)
        assert store.prune("u", max_age_days=1, now=86400 + 101) == 1
        assert store.delete(exact.id)
        # Another connection can delete an episode without going through EpisodeStore.
        with sqlite3.connect(path) as conn:
            conn.execute("DELETE FROM episodes WHERE id=?", (external.id,))
        conn.close()
        assert store.purge("u") == 1
        rows = store.conn.execute("SELECT episode_id FROM episode_activity_reports").fetchall()
        assert [row["episode_id"] for row in rows] == [foreign.id]
        assert store.activity_reports("v", foreign.id) == [NIGHT_SHIFT]
        assert store.activity_reports("u", new.id) == []
    finally:
        store.close()


def test_add_search_and_link():
    store = EpisodeStore(":memory:", default_tz=TZ)
    first = store.add(
        "u", "上周二晚上去上课", "好的", session_id="s1",
        ts=NOW.timestamp(), source="direct",
    )
    second = store.add(
        "u", "周末去爬山", "", session_id="s1",
        ts=NOW.timestamp() - 86400 * 3,
    )
    assert first and second
    assert store.link(first.id, belief_ids=["b1"], intention_ids=["i1"])

    hits = store.search("u", "上课")
    assert hits
    assert hits[0]["user_msg"] == "上周二晚上去上课"
    assert hits[0]["belief_ids"] == ["b1"]

    ranged = store.search("u", "爬山", after=NOW.timestamp() - 86400 * 4)
    assert [row["user_msg"] for row in ranged] == ["周末去爬山"]
    assert store.search("u", "爬山", before=NOW.timestamp() - 86400 * 4) == []


def test_source_gate_and_empty_turn():
    store = EpisodeStore(":memory:", default_tz=TZ)
    assert store.add("u", "") is None
    assert store.add("u", "hi", source="attention") is None
    assert store.add("u", "hi", source="bridge") is not None
    assert store.stats()["episodes"] == 1


def test_retrospective_markers():
    assert has_retrospective("上次说的那件事")
    assert has_retrospective("What did we discuss last time?")
    assert not has_retrospective("明天有什么安排")


def test_retrospective_markers_do_not_fire_on_ordinary_words():
    assert not has_retrospective("How do I order a pizza?")
    assert not has_retrospective("Tell me about Chicago")
    assert not has_retrospective("What's my first task?")
    assert not has_retrospective("I live before the station")
    assert not has_retrospective("The border is blue")
    assert has_retrospective("How many days ago did I move?")
    assert has_retrospective("What did I do before the trip?")

class FakeVectorIndex:
    def __init__(self):
        self.rows = {}
        self.deleted = []
        self.fail = False

    def upsert(self, episodes):
        for episode in episodes:
            self.rows[episode.id] = episode

    def query(self, text, *, user_id, limit=10, after=None, before=None):
        if self.fail:
            raise RuntimeError("vector down")
        return [{"id": episode_id, "score": 0.99} for episode_id in list(self.rows)[:limit]]

    def delete(self, episode_ids):
        for episode_id in episode_ids:
            self.rows.pop(episode_id, None)
            self.deleted.append(episode_id)

    def existing_ids(self, episode_ids):
        return {episode_id for episode_id in episode_ids if episode_id in self.rows}

    def count(self):
        return len(self.rows)

    def close(self):
        pass


def test_vector_index_is_optional_and_falls_back():
    index = FakeVectorIndex()
    store = EpisodeStore(":memory:", default_tz=TZ, vector_index=index)
    first = store.add("u", "alpha topic", ts=NOW.timestamp())
    second = store.add("u", "beta topic", ts=NOW.timestamp() - 100)
    assert first and second
    assert set(index.rows) == {first.id, second.id}

    # Vector candidate wins even when it does not share a lexical token.
    index.rows = {second.id: second}
    hits = store.search("u", "alpha topic")
    assert hits and hits[0]["id"] == second.id

    index.fail = True
    fallback = store.search("u", "alpha topic")
    assert fallback and fallback[0]["id"] == first.id

    store.delete(first.id)
    assert first.id in index.deleted


def test_prune_uses_the_retention_window():
    store = EpisodeStore(":memory:", default_tz=TZ)
    old = store.add("u", "old turn", ts=NOW.timestamp() - 100 * 86400)
    new = store.add("u", "new turn", ts=NOW.timestamp() - 10 * 86400)
    assert old and new
    assert store.prune("u", max_age_days=90, now=NOW) == 1
    assert [ep.id for ep in store.recent("u")] == [new.id]


def test_invalid_cleanup_keeps_every_user_and_delivery_receipt():
    store = EpisodeStore(":memory:", default_tz="UTC")
    ids = [store.add(uid, "keep", ts=1).id for uid in ("a", "b")]
    store.claim_write("a", "key", "first", 1)
    for value in ("bad-date", "", float("inf"), float("nan"), True):
        with pytest.raises(ValueError):
            store.purge(before=value)
        with pytest.raises(ValueError):
            store.prune("a", now=value)
    assert set(store.get_many(ids)) == set(ids)
    with pytest.raises(ValueError, match="different write"):
        store.claim_write("a", "key", "different", 1)
    assert store.purge("a", before="1970-01-01T00:00:02") == 1
    assert set(store.get_many(ids)) == {ids[1]}


def test_vector_deletion_retries_after_failure_or_disconnected_prune(tmp_path, monkeypatch):
    index = FakeVectorIndex()
    path = str(tmp_path / "episodes.db")
    store = EpisodeStore(path, vector_index=index)
    first = store.add("a", "first")
    second = store.add("b", "second")
    keep = store.add("c", "keep")
    with monkeypatch.context() as patch:
        def failed(ids):
            raise OSError("index unavailable")
        patch.setattr(index, "delete", failed)
        with pytest.raises(RuntimeError, match="Vector deletion pending"):
            store.delete(first.id)
    assert store.get(first.id) is None and first.id in index.rows
    store.close()
    offline = EpisodeStore(path)
    assert offline.purge("b") == 1 and offline.pending_vector_deletions("b") == 1
    offline.close()
    store = EpisodeStore(path, vector_index=index)
    try:
        assert store.purge("a") == 0 and set(index.rows) == {second.id, keep.id}
        store.reindex(user_id="b")
        assert store.pending_vector_deletions() == 0 and set(index.rows) == {keep.id}
    finally:
        store.close()


def test_search_reaches_episodes_older_than_500():
    store = EpisodeStore(":memory:", default_tz=TZ)
    base = NOW.timestamp()
    first = store.add("u", "needleword lives in the oldest turn", ts=base - 10_000)
    assert first is not None
    for index in range(600):
        store.add("u", f"haystack turn {index}", ts=base + index)

    hits = store.search("u", "needleword", limit=3)
    assert hits and hits[0]["id"] == first.id


def test_vector_hit_outside_recent_500_is_fetched_by_id():
    index = FakeVectorIndex()
    store = EpisodeStore(":memory:", default_tz=TZ, vector_index=index)
    base = NOW.timestamp()
    older = store.add("u", "vector-only early turn", ts=base - 10_000)
    assert older is not None
    for i in range(600):
        store.add("u", f"newer turn {i}", ts=base + i)

    # Keep only the old id in the vector index; lexical candidates are newer.
    index.rows = {older.id: older}
    hits = store.search("u", "something nobody wrote lexically", limit=3)
    assert hits and hits[0]["id"] == older.id


def test_chroma_episode_index_if_available(tmp_path):
    import pytest
    pytest.importorskip("chromadb")
    from personatrace.chroma_index import ChromaEpisodeIndex

    index = ChromaEpisodeIndex(
        tmp_path / "chroma",
        embed_fn=lambda texts: [[1.0, 0.0, 0.0] for _ in texts],
        collection_name=f"test_episodes_{tmp_path.name}",
    )
    store = EpisodeStore(":memory:", default_tz=TZ, vector_index=index)
    episode = store.add("u", "vector indexed turn", ts=NOW.timestamp())
    assert episode is not None
    hits = index.query(
        "vector", user_id="u", limit=3,
        after=NOW.timestamp() - 1000, before=NOW.timestamp() + 1000,
    )
    assert hits and hits[0]["id"] == episode.id
    assert store.prune("u", max_age_days=1, now=NOW.timestamp() + 2 * 86400) == 1
    assert index.count() == 0 and store.pending_vector_deletions() == 0

def test_english_temporal_questions_reach_the_episode_branch():
    assert has_retrospective("How many weeks ago did I meet my aunt?")
    assert has_retrospective("Which event happened first?")
    assert has_retrospective("How many months have passed since the move?")
    assert has_retrospective("What did I do before the trip?")
    assert has_retrospective("What is the order of the three trips?")
    assert has_retrospective("What was the airline I flew with last Saturday?")



def test_reindex_repairs_episodes_missing_from_the_index():
    """写索引失败只留 warning：必须有对账和修复路径，否则只会越来越差。"""
    index = FakeVectorIndex()
    store = EpisodeStore(":memory:", default_tz=TZ, vector_index=index)
    a = store.add("u", "alpha topic", ts=NOW.timestamp())
    store.add("u", "beta topic", ts=NOW.timestamp() - 10)
    assert store.stats()["episodes"] == 2

    # 模拟 upsert 失败：SQLite 有，索引里没有
    index.rows.pop(a.id, None)
    result = store.reindex()
    assert result["checked"] == 2
    assert result["repaired"] == 1
    assert a.id in index.rows

    # 幂等：再跑一次没有可修的
    again = store.reindex()
    assert again["repaired"] == 0


def test_reindex_without_index_is_a_noop():
    store = EpisodeStore(":memory:", default_tz=TZ)
    store.add("u", "alpha topic", ts=NOW.timestamp())
    assert store.stats()["indexed"] is None       # 没配索引时不假装知道条数
    assert store.reindex() == {"checked": 0, "repaired": 0}


def test_reindex_full_store_passes_already_indexed_batches_and_same_timestamp(monkeypatch):
    from personatrace import episodes

    monkeypatch.setattr(episodes, "REINDEX_BATCH_SIZE", 2)
    index = FakeVectorIndex()
    store = EpisodeStore(":memory:", default_tz=TZ)
    try:
        turns = [
            store.add(user_id, f"turn {number}", ts=NOW.timestamp())
            for number, user_id in enumerate(["alice", "bob", "alice", "bob", "alice"])
        ]
        index.upsert(turns[:2])
        store.vector_index = index
        assert store.reindex(limit=None) == {"checked": 5, "repaired": 3}
        assert set(index.rows) == {episode.id for episode in turns}
        assert store.reindex(limit=None, user_id="alice") == {"checked": 3, "repaired": 0}
    finally:
        store.close()


def test_reindex_tolerates_index_without_existing_ids():
    """自定义索引不认识 existing_ids 时全量重写，不能因此抛错。"""
    class TinyIndex:
        def __init__(self):
            self.rows = {}
        def upsert(self, episodes):
            for episode in episodes:
                self.rows[episode.id] = episode

    index = TinyIndex()
    store = EpisodeStore(":memory:", default_tz=TZ, vector_index=index)
    store.add("u", "alpha topic", ts=NOW.timestamp())
    assert store.reindex()["repaired"] == 1
