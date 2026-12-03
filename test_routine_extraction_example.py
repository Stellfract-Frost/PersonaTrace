from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from personatrace import MergedMemory
from personatrace.activity_extraction import analyze_episode
from personatrace.structured import StructuredOutputError
from scripts.demo_routine_extraction import observe_episode


REPORTED_AT = datetime.fromisoformat("2026-11-03T17:30:00+00:00")
REHEARSAL = {
    "action": "排练", "evidence": "昨晚七点我开始排练", "phase": "start", "precision": "minute",
    "time_expression": "昨晚七点", "local_date": "2026-11-03", "local_time": "19:00",
}


@pytest.fixture
def memory(tmp_path):
    store = MergedMemory(user_id="owner", sqlite_path=str(tmp_path / "memory.db"), tz="Asia/Shanghai")
    try:
        yield store
    finally:
        store.close()


def client_for(*items):
    return SimpleNamespace(chat_json=Mock(return_value={"observations": list(items)}))


@pytest.mark.parametrize("date_quote", ["Today", "2026-11-04"])
def test_multiple_observations_use_owned_turn_as_evidence_and_need_confirmation(memory, date_quote):
    swim = {
        "action": "swimming", "evidence": f"{date_quote}, I started swimming at 00:30",
        "phase": "start", "precision": "minute", "time_expression": "00:30",
        "local_date": "2026-11-04", "local_time": "00:30",
    }
    source = f"{REHEARSAL['evidence']}，晚些时候才离开。{swim['evidence']}."
    episode_id = memory.record_turn(source, "ASSISTANT_REPLY", now=REPORTED_AT)["episode_id"]
    llm = client_for(REHEARSAL, swim)
    rehearsal, swimming = observe_episode(memory, episode_id, llm=llm, processed_at=REPORTED_AT)
    assert (rehearsal["anchor_date"], rehearsal["weekdays"], rehearsal["local_time"]) == ("2026-11-03", [2], "19:00")
    assert (swimming["anchor_date"], swimming["weekdays"], swimming["local_time"]) == ("2026-11-04", [3], "00:30")
    for row in (rehearsal, swimming):
        assert row["status"] == "candidate"
        assert row["evidence_episode_ids"] == [episode_id]
        assert row["observations"] == 1
    assert observe_episode(memory, episode_id, llm=llm, processed_at=REPORTED_AT) == [rehearsal, swimming]
    assert llm.chat_json.call_count == 2
    prompt = llm.chat_json.call_args.args[0][0]["content"]
    assert source in prompt and "2026-11-04T01:30:00+08:00" in prompt
    assert "Asia/Shanghai" in prompt and "ASSISTANT_REPLY" not in prompt

    next_tuesday = datetime.fromisoformat("2026-11-10T19:05:00+08:00")
    before = memory.build_context("帮我看看这份方案", now=next_tuesday)
    assert before.routine_context == []
    probe, = before.routine_probes
    assert probe["routine_id"] == rehearsal["id"]
    memory.routine_feedback(probe["probe_id"], "confirmed", now=next_tuesday)
    context, = memory.build_context("帮我看看这份方案", now=next_tuesday).routine_context
    assert context["routine_id"] == rehearsal["id"] and context["applicability"] == "possible"
    assert context["evidence_episode_ids"] == [episode_id]


def test_processing_a_backlog_uses_source_date_and_later_visibility(memory):
    eid = memory.record_turn(REHEARSAL["evidence"], now=REPORTED_AT)["episode_id"]
    before_analysis = datetime.fromisoformat("2026-11-10T19:00:00+08:00")
    processed = datetime.fromisoformat("2026-11-11T09:00:00+08:00")
    observed, = observe_episode(memory, eid, llm=client_for(REHEARSAL), processed_at=processed)
    assert observed["anchor_date"] == "2026-11-03"
    assert memory.routine_probes(now=before_analysis) == []
    next_turn = datetime.fromisoformat("2026-11-17T19:00:00+08:00")
    assert memory.routine_probes(now=next_turn)[0]["routine_id"] == observed["id"]


@pytest.mark.parametrize(("phrase", "phase", "precision", "expression", "local_date", "clock"), [
    ("刚下夜班", "end", "recent", "刚", None, None),
    ("昨晚七点半才收工", "end", "minute", "昨晚七点半", "2026-11-03", "19:30"),
    ("昨晚开始值班", "start", "approximate", "昨晚", "2026-11-03", None),
    ("昨天值了一班", "occurrence", "day", "昨天", "2026-11-03", None),
    ("忙着值班呢", "ongoing", "unknown", None, None, None),
    ("I started the night shift at seven pm, forget which day", "start", "minute", "at seven pm", None, "19:00"),
])
def test_activity_survives_restart_and_only_grounded_windows_can_be_probed(
    tmp_path, phrase, phase, precision, expression, local_date, clock,
):
    path = str(tmp_path / "night.db")
    memory = MergedMemory(user_id="owner", sqlite_path=path, tz="Asia/Shanghai")
    item = {"action": "夜班", "evidence": phrase, "phase": phase, "precision": precision,
            "time_expression": expression, "local_date": local_date, "local_time": clock}
    try:
        eid = memory.record_turn(phrase, now=REPORTED_AT)["episode_id"]
        result = analyze_episode(memory, eid, llm=client_for(item), processed_at=REPORTED_AT)
        assert result.reports == [{**item, "timezone": "Asia/Shanghai"}]
        if phase == "end":
            routine, = result.routines
            assert routine["phase"] == "end" and routine["status"] == "candidate"
            assert routine["window_basis"] == ("report_time" if precision == "recent" else "event_time")
        else:
            assert result.routines == []
    finally:
        memory.close()
    reopened = MergedMemory(user_id="owner", sqlite_path=path, tz="Asia/Shanghai")
    try:
        hit, = reopened.episodes_search(before=REPORTED_AT.timestamp())
        assert hit["id"] == eid and hit["activity_reports"] == result.reports
        assert [r.to_dict() for r in reopened.routines.list("owner")] == result.routines
    finally:
        reopened.close()


def test_two_reports_for_the_same_local_day_count_one_observation(memory):
    second = {
        **REHEARSAL,
        "evidence": "昨天19:12我开始排练", "time_expression": "昨天19:12", "local_time": "19:12",
    }
    first_id = memory.record_turn(REHEARSAL["evidence"], now=REPORTED_AT)["episode_id"]
    second_id = memory.record_turn(second["evidence"], now=REPORTED_AT)["episode_id"]
    first, = observe_episode(memory, first_id, llm=client_for(REHEARSAL), processed_at=REPORTED_AT)
    match, = observe_episode(memory, second_id, llm=client_for(second), processed_at=REPORTED_AT)
    assert first_id != second_id
    assert match["id"] == first["id"] and match["observations"] == 1
    assert match["evidence_episode_ids"] == [first_id, second_id]
    assert observe_episode(memory, second_id, llm=client_for(second), processed_at=REPORTED_AT) == [match]


def test_one_turn_can_attest_two_dates_without_double_counting_a_retry(memory):
    reported = datetime.fromisoformat("2026-11-11T08:00:00+08:00")
    phrases = ["11月3日17点下课", "11月10日17点下课"]
    eid = memory.record_turn("，".join(phrases), now=reported)["episode_id"]
    items = [{"action": "课程", "phase": "end", "precision": "minute", "evidence": phrase,
              "time_expression": "17点", "local_time": "17:00", "local_date": day}
             for phrase, day in zip(phrases, ["2026-11-03", "2026-11-10"])]
    analysis = analyze_episode(memory, eid, llm=client_for(*items), processed_at=reported)
    candidate, = analysis.routines
    assert candidate["observations"] == 2 and candidate["evidence_episode_ids"] == [eid]
    assert candidate["status"] == "candidate" and candidate["confirms"] == 0
    assert analyze_episode(memory, eid, llm=client_for(*reversed(items)), processed_at=reported).routines == [candidate]


def test_missing_or_foreign_episode_is_rejected_before_model_call(memory):
    foreign = memory.episodes.add("another_user", REHEARSAL["evidence"], "", ts=REPORTED_AT.timestamp())
    llm = client_for(REHEARSAL)
    for episode_id in (foreign.id, "missing"):
        with pytest.raises(ValueError, match="belong to this user"):
            observe_episode(memory, episode_id, llm=llm)
    llm.chat_json.assert_not_called()
    assert memory.routines.list("owner") == []


@pytest.mark.parametrize("user_text", [
    "明天19:00我打算排练。",
    "昨天19:00他开始排练。",
    "如果我昨天19:00去排练就好了。",
    "昨天19:00的排练取消了。",
    "我每周二19:00排练。",
])
def test_recorded_abstention_has_no_side_effect(memory, user_text):
    episode_id = memory.record_turn(user_text, now=REPORTED_AT)["episode_id"]
    assert observe_episode(memory, episode_id, llm=client_for()) == []
    assert memory.routines.list("owner") == []


@pytest.mark.parametrize(("changes", "error", "match"), [
    ({"time_expression": "早上七点"}, ValueError, "quoted"),
    ({"evidence": "下周一起游泳"}, ValueError, "quoted"),
    ({"precision": "recent"}, ValueError, "local_time"),
    ({"local_date": "2026-11-04", "local_time": "03:30"}, ValueError, "after the source turn"),
    ({"local_date": "2026-02-30"}, ValueError, "local_date"),
    ({"phase": "fictional"}, StructuredOutputError, "failed after"),
])
def test_invalid_second_observation_leaves_entire_batch_unwritten(memory, changes, error, match):
    item = {**REHEARSAL, **changes}
    episode_id = memory.record_turn(REHEARSAL["evidence"], now=REPORTED_AT)["episode_id"]
    with pytest.raises(error, match=match):
        observe_episode(memory, episode_id, llm=client_for(REHEARSAL, item))
    assert memory.routines.list("owner") == []
    assert memory.episodes.activity_reports("owner", episode_id) == []


def test_wrong_normalization_of_an_explicit_clock_is_rejected(memory):
    phrase = "昨天19:00开始值班"
    episode_id = memory.record_turn(phrase, now=REPORTED_AT)["episode_id"]
    wrong = {**REHEARSAL, "action": "值班", "evidence": phrase, "time_expression": "19:00", "local_time": "19:01"}
    with pytest.raises(ValueError, match="contradicts the quoted clock"):
        analyze_episode(memory, episode_id, llm=client_for(wrong))
    assert memory.episodes.activity_reports("owner", episode_id) == []


def test_in_chat_end_probe_confirmation_and_silence(tmp_path):
    path = str(tmp_path / "conversation.db")
    first = datetime.fromisoformat("2026-11-03T17:10:00+08:00")  # Tuesday
    week = timedelta(weeks=1)
    report = {"action": "课程", "phase": "end", "precision": "recent", "time_expression": "刚",
              "local_date": None, "local_time": None, "evidence": "刚下课"}
    def open_memory():
        return MergedMemory(user_id="owner", sqlite_path=path, tz="Asia/Shanghai")

    memory = open_memory()
    try:
        eid = memory.record_turn("刚下课", now=first)["episode_id"]
        result = analyze_episode(memory, eid, llm=client_for(report), processed_at=first)
        assert result.reports[0]["local_time"] is None
        assert not memory.routine_probes(now=first)
        assert not memory.routine_probes(now=first + timedelta(days=1))
        assert not memory.routine_probes(now=first + timedelta(days=4))
        assert not memory.routine_probes(now=first + week + timedelta(hours=1))
        offer, = memory.routine_probes(now=first + week)
        assert "结束" in memory.inject("回来了", now=first + week)
        assert "可选追问" not in memory.inject("回来了", now=first + week, include_probes=False)
        assert memory.routine_probes(now=first + 2*week)[0]["probe_weight"] < offer["probe_weight"]
        assert memory.routines.get(offer["routine_id"]).unanswered == 0
        marked = memory.routine_feedback(offer["probe_id"], "asked", now=first + week)
        assert marked["unanswered"] == marked["denies"] == 0
    finally:
        memory.close()
    memory = open_memory()
    try:
        assert not memory.routine_probes(now=first + week)
        passed = memory.routine_feedback(offer["probe_id"], "unanswered", now=first + week)
        assert passed["status"] == "candidate" and passed["unanswered"] == 1 and passed["denies"] == 0
        assert passed["confidence"] == result.routines[0]["confidence"]
        assert not memory.routine_probes(now=first + 2*week)
        assert not memory.routine_probes(now=first + 5*week)
        assert memory.episodes.activity_reports("owner", eid)[0]["evidence"] == "刚下课"
        later, = memory.routine_probes(now=first + 3*week)
        memory.routine_feedback(later["probe_id"], "asked", now=first + 3*week)
        yes = memory.routine_feedback(later["probe_id"], "confirmed", now=first + 3*week)
        assert yes["confirms"] == 1 and yes["status"] == "confirmed"
        assert memory.routine_feedback(later["probe_id"], "confirmed", now=first + 3*week) == yes
        context, = memory.build_context("回来了", now=first + 4*week).routine_context
        assert context["phase"] == "end" and "starts_at" not in context
        assert "可能刚结束课程" in memory.inject("回来了", now=first + 4*week)
        assert not memory.build_context("回来了", now=first + 3*week - timedelta(minutes=1)).routine_context
    finally:
        memory.close()


@pytest.mark.parametrize(("first", "phrase", "days", "interval", "next_days", "off_days"), [
    ("2026-11-06", "周一到周五", [1,2,3,4,5], 1, 3, 1),
    ("2026-11-07", "每个周末", [6,7], 1, 1, 2),
    ("2026-11-03", "隔周周二", [2], 2, 14, 7),
])
def test_explicit_calendar_scopes_end_probe(memory, first, phrase, days, interval, next_days, off_days):
    source = datetime.fromisoformat(first + "T18:00:00+08:00")
    item = {"action": "课程", "phase": "end", "evidence": "刚下课", "precision": "recent",
            "time_expression": "刚", "local_date": None, "local_time": None,
            "recurrence": {"evidence": phrase, "weekdays": days, "interval": interval}}
    eid = memory.record_turn(f"{phrase}都是这个点，刚下课。", now=source)["episode_id"]
    result = analyze_episode(memory, eid, llm=client_for(item), processed_at=source)
    assert result.routines[0]["weekdays"] == days
    assert memory.routine_probes(now=source + timedelta(days=next_days))
    assert not memory.routine_probes(now=source + timedelta(days=off_days))


def test_same_action_distinct_end_and_start_windows_and_late_processing(memory):
    source = datetime.fromisoformat("2026-11-03T18:00:00+08:00")
    processed = source + timedelta(days=2)
    text = "排练刚结束，18:00又开始排练。"
    eid = memory.record_turn(text, now=source)["episode_id"]
    start = {**REHEARSAL, "evidence": "18:00又开始排练", "time_expression": "18:00",
             "local_date": "2026-11-03", "local_time": "18:00"}
    end = {**start, "evidence": "排练刚结束", "time_expression": "刚", "local_time": None,
           "phase": "end", "precision": "recent"}
    analysis = analyze_episode(memory, eid, llm=client_for(start, end), processed_at=processed)
    assert len({r["id"] for r in analysis.routines}) == 2
    assert {(r["phase"], r["anchor_date"], tuple(r["weekdays"])) for r in analysis.routines} == {
        ("start", "2026-11-03", (2,)), ("end", "2026-11-03", (2,)),
    }
    assert analyze_episode(memory, eid, llm=client_for(start, end), processed_at=processed).routines == analysis.routines
    assert not memory.routine_probes(now=processed)
    assert len(memory.routine_probes(now=source + timedelta(days=7))) == 2


def test_calendar_requires_quoted_evidence_and_applicable_weekday(memory):
    eid = memory.record_turn(REHEARSAL["evidence"], now=REPORTED_AT)["episode_id"]
    for calendar, error in [
        ({"evidence": "每天", "weekdays": [1,2,3,4,5,6,7], "interval": 1}, "quoted"),
        ({"evidence": "昨晚", "weekdays": [6,7], "interval": 1}, "weekday"),
    ]:
        with pytest.raises(ValueError, match=error):
            analyze_episode(memory, eid, llm=client_for(REHEARSAL, {**REHEARSAL, "recurrence": calendar}))
        assert not memory.episodes.activity_reports("owner", eid)
        assert not memory.routines.list("owner")


def test_only_this_once_is_remembered_without_seeding_a_routine(memory):
    raw = "刚下课，今天是临时替同事代课。"
    eid = memory.record_turn(raw, now=REPORTED_AT)["episode_id"]
    item = {"action": "课", "phase": "end", "precision": "recent", "evidence": "刚下课", "time_expression": "刚",
            "local_time": None, "local_date": None, "one_off_evidence": "临时替同事代课"}
    with pytest.raises(ValueError, match="one-off evidence"):
        analyze_episode(memory, eid, llm=client_for({**item, "one_off_evidence": "固定课表"}), processed_at=REPORTED_AT)
    result = analyze_episode(memory, eid, llm=client_for(item), processed_at=REPORTED_AT)
    assert result.routines == []
    assert memory.episodes.activity_reports("owner", eid)[0]["one_off_evidence"] == "临时替同事代课"
    assert not memory.routine_probes(now=REPORTED_AT + timedelta(days=7))


def test_chat_chooses_one_attributable_question_and_does_not_switch_after_delivery(memory):
    source = datetime.fromisoformat("2026-11-03T18:00:00+08:00")
    next_week = source + timedelta(days=7)
    for name in ("课程", "排练"):
        eid = memory.record_turn("刚结束" + name, now=source)["episode_id"]
        memory.observe_routine(name, phase="end", window_basis="report_time", episode_id=eid, now=source)
    choices = memory.routine_probes(now=next_week)
    assert len(choices) == 2
    assert not memory.build_context("回来了", now=next_week).routine_probes
    assert "可选追问" not in memory.inject("回来了", now=next_week)
    # The host has conversational context and explicitly picks one of the two.
    memory.routine_feedback(choices[0]["probe_id"], "asked", now=next_week)
    assert not memory.routine_probes(now=next_week + timedelta(minutes=1))
    assert len(memory.routine_probes(now=next_week - timedelta(seconds=1))) == 2
    assert memory.routine_probes(now=next_week + timedelta(minutes=30))[0]["probe_id"] == choices[1]["probe_id"]


@pytest.mark.parametrize(("date_quote", "clock"), [("2026-03-08", "02:30"), ("2026-11-01", "01:30")])
def test_dst_gap_and_repeated_local_clock_are_rejected(tmp_path, date_quote, clock):
    memory = MergedMemory(user_id="owner", sqlite_path=str(tmp_path / "ny.db"), tz="America/New_York")
    try:
        text = f"I started rehearsal at {clock} on {date_quote}"
        episode_id = memory.record_turn(text, now=REPORTED_AT)["episode_id"]
        llm = client_for({**REHEARSAL, "action": "rehearsal", "evidence": text, "time_expression": clock,
                          "local_date": date_quote, "local_time": clock})
        with pytest.raises(ValueError, match="ambiguous or nonexistent"):
            observe_episode(memory, episode_id, llm=llm)
        assert memory.routines.list("owner") == []
    finally:
        memory.close()


def test_default_turn_and_context_do_not_add_an_extraction_call(memory):
    llm = SimpleNamespace(chat_json=Mock(return_value={"beliefs": [], "intentions": []}))
    memory.llm = llm
    memory.record_turn(REHEARSAL["evidence"], now=REPORTED_AT)
    memory.build_context(REHEARSAL["evidence"], now=REPORTED_AT)
    llm.chat_json.assert_not_called()
    assert memory.remember(REHEARSAL["evidence"], now=REPORTED_AT, force=True)["status"] == "no_change"
    llm.chat_json.assert_called_once()
    assert "observations" not in llm.chat_json.call_args.args[0][0]["content"]
    assert memory.routines.list("owner") == []
