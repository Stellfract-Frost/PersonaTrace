"""安装基础包后运行 python -m scripts.demo_correction。演示只使用临时 SQLite 文件。"""

from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from personatrace import MergedMemory


def main():
    monday = datetime(2026, 1, 5, 10, tzinfo=timezone.utc)
    rehearsal = monday + timedelta(days=1, hours=9)
    cancelled = rehearsal + timedelta(weeks=1)
    changed_at = cancelled + timedelta(days=1)
    original = "每周二晚七点排练，那时看方案请先给摘要。"
    correction = "我改主意了，以后排练时也请先给详细分析。"
    # These structured labels and the explicit correction come from the host.
    query = "帮我看一下方案"

    with TemporaryDirectory() as folder:
        db = str(Path(folder) / "memory.db")
        with closing(MergedMemory(user_id="demo", sqlite_path=db, tz="UTC")) as memory:
            first = memory.record_turn(original, operation_id="message-1", now=monday)
            routine = memory.label_routine("排练", weekdays=[2], time="19:00", status="trusted",
                                          episode_id=first["episode_id"], now=monday)
            brief = {"category": "style_notes", "label": "先给摘要", "routine_id": routine["id"]}
            detailed = {**brief, "label": "先给详细分析"}
            brief_id, = memory.write([brief], episode_id=first["episode_id"])["belief_ids"]
            occurrence, = memory.build_context(query, now=cancelled).routine_context
            memory.routine_feedback(occurrence["occurrence_id"], "skipped_today", now=cancelled)
            second = memory.record_turn(correction, operation_id="message-2", now=changed_at)
            memory.write([{**detailed, "supersedes": brief_id}], episode_id=second["episode_id"])

        # Reopen the file and redeliver the original message after the correction.
        with closing(MergedMemory(user_id="demo", sqlite_path=db, tz="UTC")) as memory:
            retry = memory.record_turn(original, operation_id="message-1", now=monday)
            memory.write([brief], episode_id=retry["episode_id"])
            for title, when, expected, quote in (
                ("回看第一次排练", rehearsal, brief, original),
                ("普通周三", rehearsal + timedelta(days=1), None, None),
                ("当天排练取消", cancelled, None, None),
                ("改口并重放旧消息后的下一次排练", rehearsal + timedelta(weeks=2), detailed, correction),
            ):
                pack = memory.build_context(query, now=when)
                assert not (pack.pinned or pack.related or pack.cross)
                if expected is None:
                    assert not pack.routine_context
                    print(f"{title}  不附加排练偏好")
                    continue
                context, = pack.routine_context
                row, = context["preferences"]
                assert (row["label"], row["evidence_texts"]) == (expected["label"], [quote])
                print(f"{title}  {row['label']}（依据：{row['evidence_texts'][0]}）")


if __name__ == "__main__":
    main()
