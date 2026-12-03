"""Offline example of an opt-in host. Run with python -m scripts.demo_routine_extraction."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from personatrace import MergedMemory
from personatrace.activity_extraction import ChatJSONClient, analyze_episode


def observe_episode(memory: MergedMemory, episode_id: str, *, llm: ChatJSONClient,
                    processed_at: datetime | None = None) -> list[dict]:
    """Compatibility entry point for hosts consuming only the routine candidates."""
    return analyze_episode(memory, episode_id, llm=llm, processed_at=processed_at).routines


def main() -> None:
    user_text = "刚下夜班。昨晚七点开始排练，后来把两段都练完了。"
    reported_at = datetime.fromisoformat("2026-11-04T09:00:00+08:00")

    class RecordedResponse:
        def chat_json(self, messages, *, max_tokens):
            return {"observations": [{
                "action": "夜班", "evidence": "刚下夜班", "phase": "end", "precision": "recent",
                "time_expression": "刚", "local_date": None, "local_time": None,
            }, {
                "action": "排练", "evidence": "昨晚七点开始排练", "phase": "start", "precision": "minute",
                "time_expression": "昨晚七点", "local_date": "2026-11-03", "local_time": "19:00",
            }]}

    with TemporaryDirectory() as folder, closing(
        MergedMemory(user_id="demo", sqlite_path=str(Path(folder) / "memory.db"), tz="Asia/Shanghai")
    ) as memory:
        episode_id = memory.record_turn(user_text, now=reported_at)["episode_id"]
        client = RecordedResponse()
        analysis = analyze_episode(memory, episode_id, llm=client, processed_at=reported_at)
        night, routine = analysis.routines
        assert night["phase"] == "end" and night["window_basis"] == "report_time"
        assert observe_episode(memory, episode_id, llm=client, processed_at=reported_at) == analysis.routines
        next_tuesday = datetime.fromisoformat("2026-11-10T19:00:00+08:00")
        before = memory.build_context("帮我看一下方案", now=next_tuesday)
        assert not before.routine_context
        probe, = before.routine_probes
        memory.routine_feedback(probe["probe_id"], "asked", now=next_tuesday)
        memory.routine_feedback(probe["probe_id"], "confirmed", now=next_tuesday)
        context, = memory.build_context("帮我看一下方案", now=next_tuesday).routine_context
        print("使用录制的提取结果，未调用模型服务")
        print("刚下夜班 → 夜班刚结束，具体分钟未知。原话与结束记录已保存。")
        print(f"{routine['anchor_date']} {routine['local_time']} {routine['action']} → {routine['status']}")
        print(f"重放后观察次数 {routine['observations']}")
        print(f"确认前无节律情境，确认后显示「可能在{context['action']}」")
        next_wednesday = datetime.fromisoformat("2026-11-11T09:00:00+08:00")
        end_probe, = memory.routine_probes(now=next_wednesday)
        print(f"下周三聊天时可问「{end_probe['suggested_questions'][0]}」")
        memory.routine_feedback(end_probe["probe_id"], "asked", now=next_wednesday)
        silence = memory.routine_feedback(end_probe["probe_id"], "unanswered", now=next_wednesday)
        print(f"用户略过 → 保留候选，否认次数 {silence['denies']}")


if __name__ == "__main__":
    main()
