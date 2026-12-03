"""Weekly routine tests: recurrence, term/exceptions, probe state machine."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from personatrace.routines import RoutineStore

TZ = "Asia/Shanghai"
Z = ZoneInfo(TZ)
TUESDAY = datetime(2026, 10, 27, 19, 5, tzinfo=Z)


def make_store():
    return RoutineStore(":memory:", default_tz=TZ)


def test_weekly_occurrence_and_interval():
    store = make_store()
    routine = store.label(
        "u", "attend class", time="19:00", weekdays=[2],
        anchor_date="2026-10-20",
    )
    assert routine is not None
    assert store.next_occurrence(routine, TUESDAY).date().isoformat() == "2026-11-03"
    assert store.next_occurrence(routine, TUESDAY.replace(hour=18, minute=55)).date().isoformat() == "2026-10-27"

    biweekly = store.label(
        "u", "lab", time="19:00", weekdays=[2], interval=2,
        anchor_date="2026-10-20",
    )
    assert biweekly is not None
    # Week of 10/20 is the anchor; 10/27 is the off week; 11/03 is on.
    assert store.next_occurrence(biweekly, TUESDAY).date().isoformat() == "2026-11-03"


def test_probe_window_and_weekly_weekday():
    store = make_store()
    store.label("u", "attend class", time="19:00", weekdays=[2], anchor_date="2026-10-20", now=TUESDAY)

    assert len(store.probe("u", now=TUESDAY)) == 1
    assert store.probe("u", now=TUESDAY.replace(hour=20, minute=0)) == []
    assert store.probe("u", now=TUESDAY.replace(day=28)) == []  # Wednesday


def test_probe_questions_follow_action_language():
    store = make_store()
    store.label("u", "上课", time="19:00", weekdays=[2], anchor_date="2026-10-20", now=TUESDAY)
    probe = store.probe("u", now=TUESDAY)[0]
    assert any("上课" in question for question in probe["suggested_questions"])
    assert all(question.startswith(("你", "今天")) for question in probe["suggested_questions"])


def test_confirm_defaults_and_second_confirm_trusts():
    store = make_store()
    store.label("u", "attend class", time="19:00", weekdays=[2], anchor_date="2026-10-20", now=TUESDAY)
    probe = store.probe("u", now=TUESDAY)[0]
    first = store.feedback(probe["probe_id"], "confirmed", now=TUESDAY)
    assert first.status == "confirmed"
    assert store.probe("u", now=TUESDAY + timedelta(days=7)) == []

    # A stale confirmation can ask again; a second yes becomes trusted.
    assert store.probe("u", now=TUESDAY + timedelta(days=28)) == []
    later = TUESDAY + timedelta(days=35)  # a Tuesday, beyond the stale window
    stale = store.probe("u", now=later)
    assert stale
    second = store.feedback(stale[0]["probe_id"], "confirmed", now=later)
    assert second.status == "trusted"


def test_skipped_today_does_not_deny_routine():
    store = make_store()
    store.label("u", "attend class", time="19:00", weekdays=[2], anchor_date="2026-10-20", now=TUESDAY)
    probe = store.probe("u", now=TUESDAY)[0]
    current = store.feedback(probe["probe_id"], "skipped_today", now=TUESDAY)
    assert current.status == "candidate"
    assert "2026-10-27" in current.exdates
    assert store.probe("u", now=TUESDAY) == []
    # Next week is still a valid occurrence.
    assert store.next_occurrence(current, TUESDAY + timedelta(days=1)).date().isoformat() == "2026-11-03"


def test_denied_pauses_and_two_silences_dormant():
    store = make_store()
    store.label("u", "gym", time="08:00", weekdays=[2], anchor_date="2026-10-20", now=TUESDAY - timedelta(days=1))
    probe = store.probe("u", now=TUESDAY.replace(hour=8, minute=0))[0]
    denied = store.feedback(probe["probe_id"], "denied", now=TUESDAY.replace(hour=8, minute=0))
    assert denied.status == "paused"

    store.label("u", "read", time="06:00", weekdays=[2], anchor_date="2026-10-20", now=TUESDAY - timedelta(days=1))
    t = TUESDAY.replace(hour=6, minute=0)
    p1 = store.probe("u", now=t)[0]
    store.feedback(p1["probe_id"], "unanswered", now=t)
    t2 = t + timedelta(days=7)
    p2 = store.probe("u", now=t2)[0]
    after = store.feedback(p2["probe_id"], "unanswered", now=t2)
    assert after.status == "dormant"


def test_valid_until_and_exdate():
    store = make_store()
    routine = store.label(
        "u", "seminar", time="19:00", weekdays=[2],
        anchor_date="2026-10-20", valid_until="2026-10-27", now=TUESDAY,
    )
    assert routine is not None
    assert store.probe("u", now=TUESDAY)

    store.label(
        "u", "holiday class", time="19:00", weekdays=[2],
        anchor_date="2026-10-20", exdates=["2026-10-27"], now=TUESDAY,
    )
    assert not any(p["action"] == "holiday class" for p in store.probe("u", now=TUESDAY))

def test_single_observation_is_only_candidate():
    store = make_store()
    routine = store.observe(
        "u", "attend class", occurrence_date="2026-10-27", time="19:00", occurred_at=TUESDAY,
    )
    assert routine is not None
    assert routine.status == "candidate"
    assert not store.probe("u", now=TUESDAY)
    next_week = TUESDAY + timedelta(weeks=1)
    probe = store.probe("u", now=next_week)[0]
    confirmed = store.feedback(probe["probe_id"], "confirmed", now=next_week)
    assert confirmed.status == "confirmed"


def test_observations_group_nearby_times_and_count_independent_dates(tmp_path):
    path = str(tmp_path / "observations.db")
    a = RoutineStore(path)
    b = RoutineStore(path)
    try:
        first = a.observe("u", "排练", occurred_at=TUESDAY, time="18:54", episode_id="first")
        second_week = TUESDAY + timedelta(days=7)
        retry = b.observe("u", "排练", occurred_at=TUESDAY, time="18:54", episode_id="first")
        same_day = b.observe("u", "排练", occurred_at=TUESDAY, time="19:02", episode_id="same-day")
        assert first.confidence == retry.confidence == same_day.confidence
        assert first.observations == retry.observations == same_day.observations == 1
        second = a.observe("u", "排练", occurred_at=second_week, time="19:06", episode_id="second")
        morning = b.observe("u", "排练", occurred_at=second_week, time="08:00", episode_id="morning")
        assert second.id == first.id != morning.id
        assert second.status == "candidate" and second.observations == 2
        assert second.evidence_episode_ids == ["first", "same-day", "second"]
        assert a.observe("u", "排练", occurred_at=second_week, time="19:06").observations == 2
        repeated, = b.probe("u", now=second_week)
        assert repeated["ask_style"] == "pattern" and "周二" in repeated["suggested_questions"][0]
        assert not b.context("u", now=second_week)
        assert not b.probe("u", now=second_week + timedelta(weeks=5))
        manual = a.label("u", "课程", time="19:00", weekdays=[2], status="trusted", now=TUESDAY)
        separate = b.observe("u", "课程", time="19:12", occurred_at=TUESDAY)
        assert separate.id != manual.id and b.get(manual.id).local_time == "19:00"
        exact = b.observe("u", "课程", time="19:00", occurred_at=TUESDAY)
        assert exact.id == manual.id and exact.origin == "manual" and exact.status == "trusted"
        assert a.purge("u") == 4
        assert not a.conn.execute("SELECT 1 FROM routine_observed_days").fetchone()
    finally:
        b.close()
        a.close()


def test_observation_retry_stays_in_original_slot_after_a_new_neighbour(tmp_path, monkeypatch):
    path = str(tmp_path / "observation-retry.db")
    store = RoutineStore(path)
    try:
        for week, clock, episode in [(0, "19:00", "first"), (1, "19:25", "shared"), (2, "19:40", "third")]:
            store.observe("u", "swim", time=clock, occurred_at=TUESDAY + timedelta(weeks=week), episode_id=episode)
        original, later = store.list("u")
        assert (original.observations, later.observations) == (2, 1)
    finally:
        store.close()
    store = RoutineStore(path)
    try:
        retry = store.observe("u", "Swim", time="19:25", occurrence_date=(TUESDAY + timedelta(weeks=1)).date(),
                              occurred_at=TUESDAY + timedelta(weeks=3), episode_id="shared")
        assert retry.id == original.id
        assert [r.to_dict() for r in store.list("u")] == [original.to_dict(), later.to_dict()]
        # One message can describe another activity or another distinct slot.
        morning = store.observe("u", "swim", time="07:00", occurred_at=TUESDAY, episode_id="shared")
        assert morning.id not in (original.id, later.id)
        store.observe("v", "swim", time="19:25", occurred_at=TUESDAY, episode_id="shared")
        with monkeypatch.context() as patch:
            def fail(*args):
                raise RuntimeError("write interrupted")
            patch.setattr(store, "_save", fail)
            with pytest.raises(RuntimeError, match="interrupted"):
                store.observe("u", "run", time="09:00", occurred_at=TUESDAY, episode_id="interrupted")
        assert store.observe("u", "run", time="09:00", occurred_at=TUESDAY, episode_id="interrupted").observations == 1
        store.purge("u")
        assert store.conn.execute("SELECT DISTINCT user_id FROM routine_observation_receipts").fetchall()[0][0] == "v"
        assert store.conn.execute("SELECT COUNT(*) FROM routine_observation_receipts").fetchone()[0] == 1
    finally:
        store.close()


def test_nearby_unicode_observation_keeps_legacy_id_and_decodes_only_matching_action(tmp_path, monkeypatch):
    path = str(tmp_path / "legacy_observations.db")
    old_store = RoutineStore(path)
    try:
        original = old_store.observe("u", "KÖR", time="18:30", occurred_at=TUESDAY)
        old_store.observe("u", "other activity", time="19:00", occurred_at=TUESDAY)
        old_store.observe("v", "KÖR", time="18:59", occurred_at=TUESDAY)
        old_store.conn.executescript(
            "DROP INDEX IF EXISTS i_routines_observed_slot; DROP TABLE routine_observed_days;"
        )
    finally:
        old_store.close()

    store = RoutineStore(path)
    try:
        decoded_ids = []
        decode = store._from_row

        def record_decoded_id(row):
            decoded_ids.append(row["id"])
            return decode(row)

        monkeypatch.setattr(store, "_from_row", record_decoded_id)
        result = store.observe("u", "kör", time="19:00", occurred_at=TUESDAY + timedelta(weeks=1))
        assert result.id == original.id and result.local_time == "18:30"
        assert result.observations == 2 and decoded_ids == [original.id]
    finally:
        store.close()


def test_nearby_observations_keep_timezone_weekday_and_fortnight_separate():
    store = make_store()
    try:
        first = store.observe("u", "practice", time="19:00", interval=2, occurred_at=TUESDAY)
        second = store.observe("u", "practice", time="19:00", interval=2, occurred_at=TUESDAY + timedelta(weeks=1))
        tokyo = store.observe("u", "practice", time="19:00", interval=2, occurred_at=TUESDAY, timezone="Asia/Tokyo")
        weekly = store.observe("u", "practice", time="19:00", occurred_at=TUESDAY)
        wed = store.observe("u", "practice", time="19:00", interval=2, occurred_at=TUESDAY + timedelta(days=1))
        assert len({first.id, second.id, tokyo.id, weekly.id, wed.id}) == 5
        for original, date, timezone, interval in (
            (first, TUESDAY + timedelta(weeks=2), TZ, 2),
            (second, TUESDAY + timedelta(weeks=3), TZ, 2),
            (tokyo, TUESDAY + timedelta(weeks=2), "Asia/Tokyo", 2),
            (weekly, TUESDAY + timedelta(weeks=2), TZ, 1),
            (wed, TUESDAY + timedelta(weeks=2, days=1), TZ, 2),
        ):
            matched = store.observe("u", "practice", time="19:10", interval=interval,
                                    occurred_at=date, timezone=timezone)
            assert matched.id == original.id and matched.observations == 2
    finally:
        store.close()


def test_nearby_observations_only_merge_into_a_unique_nearest_slot():
    store = make_store()
    try:
        early = store.observe("u", "practice", time="18:30", occurred_at=TUESDAY)
        late = store.observe("u", "practice", time="19:30", occurred_at=TUESDAY)
        between = store.observe("u", "practice", time="19:00", occurred_at=TUESDAY)
        assert len({early.id, late.id, between.id}) == 3
        near_between = store.observe("u", "practice", time="18:50", occurred_at=TUESDAY + timedelta(weeks=1))
        assert near_between.id == between.id and near_between.observations == 2
    finally:
        store.close()


def test_silence_does_not_erase_confirmed():
    store = make_store()
    store.label(
        "u", "attend class", time="19:00", weekdays=[2],
        anchor_date="2026-10-20", status="confirmed",
        # 确认时间必须是 TUESDAY，否则它取墙钟：一个"锚定在 10-27 的已确认
        # 作息"会被盖成"今天刚确认"，35 天后还落在 28 天 stale 窗口内，
        # probe 不该问、也确实不问 —— 这在真实时钟上是条必然失败的用例。
        now=TUESDAY,
    )
    # 35 days later the stale check is allowed; two silences must not demote it.
    later = TUESDAY + timedelta(days=35)
    p1 = store.probe("u", now=later)[0]
    store.feedback(p1["probe_id"], "unanswered", now=later)
    p2 = store.probe("u", now=later + timedelta(days=7))[0]
    after = store.feedback(p2["probe_id"], "unanswered", now=later + timedelta(days=7))
    assert after.status == "confirmed"


def test_one_off_answer_waits_for_new_evidence_after_the_answer():
    store = make_store()
    try:
        first = store.observe("u", "夜班", occurred_at=TUESDAY, phase="end", episode_id="first")
        later = TUESDAY + timedelta(weeks=1)
        probe, = store.probe("u", now=later)
        store.feedback(probe["probe_id"], "asked", now=later)
        once = store.feedback(probe["probe_id"], "one_off", now=later + timedelta(minutes=2))
        assert once.status == "dormant" and once.denies == once.confirms == 0
        replay = store.observe("u", "夜班", phase="end", occurred_at=later + timedelta(days=2),
                               occurrence_date=TUESDAY.date(), time="19:05", episode_id="retelling")
        assert replay.id == first.id and replay.status == "dormant"
        assert not store.probe("u", now=later + timedelta(weeks=1))
        fresh = store.observe("u", "夜班", phase="end", occurred_at=later + timedelta(weeks=2), episode_id="fresh")
        assert fresh.id == first.id and fresh.status == "candidate" and fresh.confirms == 0
    finally:
        store.close()


def test_feedback_retry_and_revision_across_connections(tmp_path):
    path = str(tmp_path / "routines.db")
    writer = RoutineStore(path)
    reopened = RoutineStore(path)
    try:
        routine = writer.label("u", "排练", time="19:00", weekdays=[2], now=TUESDAY)
        occurrence = writer.probe("u", now=TUESDAY)[0]["probe_id"]
        first = writer.feedback(occurrence, "confirmed", now=TUESDAY, user_id="u")
        assert reopened.feedback(occurrence, "confirmed", now=TUESDAY, user_id="u").to_dict() == first.to_dict()
        assert reopened.feedback(occurrence, "confirmed", now=TUESDAY, user_id="someone-else") is None
        with pytest.raises(ValueError, match="revision"):
            reopened.feedback(occurrence, "skipped_today", now=TUESDAY, user_id="u")
        revised = reopened.feedback(occurrence, "skipped_today", revises="confirmed", note="用户说明今天取消",
                                    now=TUESDAY + timedelta(minutes=1), user_id="u")
        assert revised.confirms == 0
        assert revised.confidence == routine.confidence
        assert revised.status == "candidate"
        assert writer.feedback(occurrence, "confirmed", now=TUESDAY).to_dict() == first.to_dict()
        assert writer.get(routine.id).to_dict() == revised.to_dict()
        assert writer.context("u", now=TUESDAY)[0]["confirmed_days"] == 1
        assert writer.context("u", now=TUESDAY + timedelta(minutes=1)) == []
    finally:
        reopened.close()
        writer.close()


def test_context_uses_local_occurrence_date_across_midnight_and_dst():
    store = RoutineStore(default_tz="UTC")
    try:
        scheduled = store.label("u", "排练", time="23:55", weekdays=[2], timezone=TZ, status="trusted", now=TUESDAY)
        turn = datetime.fromisoformat("2026-10-27T16:05:00+00:00")
        context = store.context("u", now=turn)
        assert context[0]["occurrence_id"] == f"{scheduled.id}@2026-10-27"
        assert context[0]["starts_at"] == "2026-10-27T23:55:00+08:00"
        assert store.context("u", now=turn.replace(minute=26)) == []

        enabled = datetime.fromisoformat("2026-03-01T00:00:00+00:00")
        store.label("u", "class", time="02:15", weekdays=[7], timezone="America/New_York",
                    status="confirmed", now=enabled)
        assert store.context("u", now="2026-03-08T07:15:00+00:00") == []
        with pytest.raises(ValueError, match="does not exist"):
            store.observe("u", "class", occurrence_date="2026-03-08", time="02:15",
                          occurred_at="2026-03-08T15:00:00Z", timezone="America/New_York")
        assert store.context("u", now="2026-03-15T06:15:00+00:00")[0]["action"] == "class"
    finally:
        store.close()


def test_legacy_routines_keep_ids_and_gain_history_on_update(tmp_path):
    db = str(tmp_path / "legacy_routine.db")
    store = RoutineStore(db)
    old = store.label("u", "排练", time="19:00", weekdays=[2], status="trusted", now=TUESDAY)
    store.conn.executescript("DROP TABLE routine_history; DROP TABLE routine_feedback;")
    store.close()
    for _ in range(2):
        store = RoutineStore(db)
        try:
            context = store.context("u", now=TUESDAY)
            assert context[0]["routine_id"] == old.id
            later = TUESDAY + timedelta(days=7)
            occurrence = f"{old.id}@{later.date()}"
            assert store.feedback(occurrence, "skipped_today", now=later).exdates == (later.date().isoformat(),)
            assert store.context("u", now=later) == []
            assert store.context("u", now=TUESDAY) == context
        finally:
            store.close()


def test_trusted_schedule_can_be_rescheduled_and_ended_without_probe():
    store = make_store()
    try:
        routine = store.label("u", "排练", time="19:00", weekdays=[2], status="trusted", now=TUESDAY)
        assert not store.probe("u", now=TUESDAY)
        occ = store.context("u", now=TUESDAY)[0]["occurrence_id"]
        assert store.feedback(occ, "unanswered", now=TUESDAY) is None
        store.feedback(occ, "rescheduled", replacement_date="2026-10-28", now=TUESDAY)
        assert not store.context("u", now=TUESDAY)
        wednesday = TUESDAY + timedelta(days=1)
        shifted = store.context("u", now=wednesday)[0]["occurrence_id"]
        assert shifted == f"{routine.id}@2026-10-28"
        assert store.feedback(shifted, "ended", now=wednesday).status == "ended"
        assert not store.context("u", now=wednesday)
        assert not store.context("u", now=TUESDAY + timedelta(days=7))
        assert not store.context("u", now=TUESDAY - timedelta(days=7))
    finally:
        store.close()

