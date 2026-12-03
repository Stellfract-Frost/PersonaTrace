"""Merged memory facade: v1 retrieval + v2 beliefs + short-term intentions.

A belief is a long-lived proposition; an intention is a one-off commitment with
a lifecycle. They share one prompt but not one table:

    MemoryV2     beliefs      retention / as_of / evidence
    IntentStore  intentions   importance / due / status / grace

The split is deliberate. A one-off "后天要上课" must not be merged into a generic
"上课" belief by label, and must not live for 45 days just because it landed in
``goals``. Conversely, a long-term preference must not disappear one day after
a deadline.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

from .episodes import (
    DEFAULT_EPISODE_TTL_DAYS, Episode, EpisodeStore, clip_episode_text, has_personal_query, has_retrospective,
)
from .facet import has_time_intent, humanize_due, render_time_line, time_bucket
from .intentions import IntentStore
from .routines import RoutineStore
from .recall import rank
from .schema import (
    ALL_CATEGORIES, DEFAULT_TZ, BeliefIn, coerce_in,
    due_for_write, parse_due, track_for,
)
from .structured import call_structured

logger = logging.getLogger(__name__)

WRITE_SOURCES = frozenset({"direct", "bridge", "console"})
DEFAULT_TTL_S = 86400
DEFAULT_LEAD_S = 2 * 86400
_VEC_CACHE_LIMIT = 2048
_ROUTINE_POLICY = (
    "优先遵循用户本轮明确的要求与活动纠正。节律仅供参考，不要断言用户正在做该活动。"
    "仅在情境仍适用时参考该情境下的偏好。"
)


def _zone(tz: str):
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo(tz or DEFAULT_TZ)
    except Exception:
        from zoneinfo import ZoneInfo
        return ZoneInfo(DEFAULT_TZ)


def _aware(now: Optional[datetime], tz: str) -> datetime:
    # Use the same wall-clock primitive as MemoryV2.observe (time.time()).
    # datetime.now() and time.time() can differ by a few milliseconds on
    # Windows/Python 3.10; a write at time.time() then a context snapshot at
    # datetime.now() could be a few ms older and hide the just-written belief.
    now = now or datetime.fromtimestamp(time.time(), _zone(tz))
    if now.tzinfo is None:
        return now.replace(tzinfo=_zone(tz))
    return now.astimezone(_zone(tz))


def _check_operation_id(value: str) -> None:
    if not isinstance(value, str) or len(value) > 128:
        raise ValueError("operation_id must be a string of at most 128 characters")


def _normalize_label(label: str) -> str:
    """Recognize a small set of equivalent wordings for model-free dedup."""
    text = re.sub(r"\s+", " ", label.strip().lower()).rstrip("。.!！").rstrip()
    text = re.sub(r"(?<=[\u3400-\u9fff]) (?=[\u3400-\u9fff])", "", text)
    text = re.sub(r"^我的(?=名字)", "", text)
    text = re.sub(r"^我?(?:偏好|喜欢)", "喜欢", text)
    return re.sub(r"^(?:my preference is|i prefer|i like)\s+", "i prefer ", text)


def _time_compatible(
    a_due: Optional[float],
    a_kind: str,
    b_due: Optional[float],
    b_kind: str,
) -> bool:
    """A paraphrase may merge only when it points at the same time slot."""
    a_kind = a_kind or "none"
    b_kind = b_kind or "none"
    if a_kind != b_kind:
        return False
    if a_kind == "none":
        return True
    if a_due is None or b_due is None:
        return False
    return float(a_due) == float(b_due)


def _clamp(value: Any, default: float = 0.5) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number > 1.0:
        number = number / 5.0 if number <= 5.0 else (number / 100.0 if number <= 100.0 else 1.0)
    return max(0.0, min(1.0, number))


class IntentIn(BaseModel):
    """One short-term intention as extracted from a turn."""

    model_config = ConfigDict(extra="forbid")

    action: str = Field(min_length=2, max_length=120)
    detail: str = Field(default="", max_length=300)
    due: Optional[str] = Field(default=None, max_length=80)
    ttl_hours: Optional[float] = Field(default=None, gt=0, le=24 * 30)
    importance: float = Field(default=0.6, ge=0.0, le=5.0)
    confidence: float = Field(default=0.6, ge=0.0, le=5.0)
    needs_confirmation: bool = False
    recurrence: Optional[str] = Field(default=None, max_length=200)


class MemoryExtraction(BaseModel):
    """One LLM write response: long-term beliefs + short-term intentions."""

    model_config = ConfigDict(extra="forbid")
    beliefs: List[BeliefIn] = Field(default_factory=list)
    intentions: List[IntentIn] = Field(default_factory=list)


@dataclass
class ContextPack:
    """Structured read result. Rendering is a separate, optional adapter."""

    now: datetime
    query: str
    pinned: List[Dict[str, Any]] = field(default_factory=list)
    dated: List[Dict[str, Any]] = field(default_factory=list)
    related: List[Dict[str, Any]] = field(default_factory=list)
    cross: List[Dict[str, Any]] = field(default_factory=list)
    due_review: List[Dict[str, Any]] = field(default_factory=list)
    agenda_lines: List[str] = field(default_factory=list)
    episodes: List[Dict[str, Any]] = field(default_factory=list)
    routine_probes: List[Dict[str, Any]] = field(default_factory=list)
    hidden_count: int = 0
    routine_context: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "now": self.now.isoformat(),
            "query": self.query,
            "pinned": self.pinned,
            "dated": self.dated,
            "related": self.related,
            "cross": self.cross,
            "due_review": self.due_review,
            "agenda_lines": self.agenda_lines,
            "episodes": self.episodes,
            "routine_probes": self.routine_probes,
            "routine_context": self.routine_context,
            "routine_policy": _ROUTINE_POLICY if self.routine_context else "",
            "hidden_count": self.hidden_count,
        }


class MergedMemory:
    """Facade over MemoryV2 + IntentStore.

    ``remember`` writes both types; ``build_context`` returns structured data;
    ``inject`` is an optional prompt adapter. The host still owns tone, tool
    policy and when to call.
    """

    def __init__(
        self,
        memory: Any = None,
        *,
        llm: Any = None,
        embed_fn: Any = None,
        intents: Optional[IntentStore] = None,
        episodes: Optional[EpisodeStore] = None,
        routines: Optional[RoutineStore] = None,
        vector_index: Any = None,
        user_id: Optional[str] = None,
        redis_url: Optional[str] = None,
        sqlite_path: Optional[str] = None,
        intents_path: Optional[str] = None,
        episodes_path: Optional[str] = None,
        routines_path: Optional[str] = None,
        reranker: Any = None,
        tz: str = DEFAULT_TZ,
        default_ttl_s: int = DEFAULT_TTL_S,
        write_sources: Iterable[str] = WRITE_SOURCES,
    ) -> None:
        kernel_user = getattr(memory, "user_id", None)
        self.user_id = (user_id if user_id is not None else (kernel_user or "default")).strip()
        if not self.user_id or (kernel_user is not None and self.user_id != kernel_user):
            raise ValueError("user_id must be non-empty and match the supplied memory's user_id")
        self.tz = tz or DEFAULT_TZ
        self.llm = llm
        self.embed_fn = embed_fn
        self.default_ttl_s = max(1, int(default_ttl_s))
        self.write_sources = frozenset(write_sources)
        self.memory = memory or self._build_memory(self.user_id, redis_url, sqlite_path)
        # Keep every subsystem in the same durable file by default. The old
        # code used sqlite_path only when the caller supplied it explicitly;
        # MemoryV2's own default (~/.personatrace/memory.db) left intentions,
        # episodes and routines in :memory:, so a restart kept beliefs but
        # silently lost everything else.
        backend = getattr(self.memory, "b", None)
        backend_path = getattr(backend, "path", None)
        if not isinstance(backend_path, str) or backend_path == ":memory:":
            backend_path = None
        durable_path = sqlite_path or backend_path
        resolved_intents_path = intents_path or durable_path or ":memory:"
        self.intents = intents or IntentStore(resolved_intents_path, default_tz=self.tz)
        resolved_episodes_path = episodes_path or durable_path or ":memory:"
        resolved_routines_path = routines_path or durable_path or ":memory:"
        self.episodes = episodes or EpisodeStore(
            resolved_episodes_path, default_tz=self.tz, vector_index=vector_index,
        )
        self.routines = routines or RoutineStore(resolved_routines_path, default_tz=self.tz)
        # 回表第二跳：belief.evidence 里存的是 episode id（原文只存一份），
        # 内核不该知道 episodes 的存在，所以由合并层把解析器注入进去。
        # 不注入的 MemoryV2（HTTP 层、doctor、测试）行为完全不变。
        if getattr(self.memory, "evidence_resolver", None) is None:
            try:
                self.memory.evidence_resolver = self._resolve_evidence
            except Exception:  # 只读属性之类的外来实现，降级为"没有第二跳"
                logger.debug("could not wire evidence resolver", exc_info=True)
        # Optional cross-encoder for retrospective search. None keeps the
        # lexical + vector order untouched, so nothing changes by default.
        self.reranker = reranker
        self._vec_cache: Dict[str, Sequence[float]] = {}

    @staticmethod
    def _build_memory(user_id: str, redis_url: Optional[str], sqlite_path: Optional[str] = None):
        from .memory_v2 import MemoryV2, build_backend

        # An explicit redis_url opts into Redis; otherwise SQLite is used even
        # if the redis package happens to be installed.
        backend, _mode = build_backend(url=redis_url, db_path=sqlite_path)
        return MemoryV2(backend=backend, user_id=user_id)

    def close(self) -> None:
        """Release belief, intention, episode and routine connections."""
        for component in (self.memory, self.intents, self.episodes, self.routines):
            close = getattr(component, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    logger.debug("component close failed", exc_info=True)

    # ---------------------------------------------------------------- write
    def _resolve_evidence(self, user_id: str, evidence_id: str) -> str:
        """Turn a belief's evidence id back into the verbatim turn.

        The merged write path links ``evidence_id=episode_id`` instead of
        copying the turn into L0, so without this hop ``expand`` could never
        return the user's own words on the primary write path — the raw text
        exists, but only in the episode table.

        Returns "" when the episode is gone; that surfaces as
        ``evidence_missing`` rather than as an empty list with no explanation.
        """
        episode = self.episodes.get(evidence_id)
        if episode is None:
            return ""
        if episode.user_id != user_id:
            # 跨用户命中是命名空间错误，不是"没有证据"：必须留痕。
            logger.warning(
                "evidence %s belongs to %s, not %s", evidence_id,
                episode.user_id, user_id,
            )
            return ""
        return episode.user_msg or ""


    def remember(
        self,
        user_msg: str,
        reply: str = "",
        *,
        source: str = "direct",
        now: Optional[datetime] = None,
        force: bool = False,
        session_id: str = "",
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Extract and store one turn.

        ``timeout`` bounds each extraction attempt. The default keeps the
        client's own 120s; a host with a tighter budget (a synchronous chat
        handler, say) passes its remaining deadline so a slow provider fails
        on the host's terms instead of stalling the conversation.
        """
        text = (user_msg or "").strip()
        if not text:
            return {"status": "skipped", "reason": "empty_user_message"}
        if source not in self.write_sources:
            return {"status": "skipped", "reason": "source_not_allowed", "source": source}

        now_dt = _aware(now, self.tz)
        # Store the raw turn even if extraction is throttled or returns nothing:
        # the turn is provenance for later retrospective search.
        episode = self.episodes.add(
            self.user_id, text, reply,
            session_id=session_id, source=source,
            ts=now_dt.timestamp(),
        )
        episode_id = episode.id if episode else ""

        if not force:
            cold = int(self.memory.stats().get("beliefs", 0)) < 10
            if not self.memory.allow("merged_extract", 120 if cold else 600):
                return {"status": "skipped", "reason": "throttled", "episode_id": episode_id}

        extraction = self._extract(text, reply, now_dt, timeout=timeout)
        if extraction is None:
            # 区分"没配 LLM"和"抽取失败"：以前两者都只是 no_result，
            # 宿主无法判断该去配 key 还是该重试，用户则只会觉得"它没记住"。
            reason = "llm_not_configured" if self.llm is None else "extraction_failed"
            return {"status": "no_result", "reason": reason, "episode_id": episode_id}

        beliefs = self._write_beliefs(extraction.beliefs, text, now_dt, episode_id=episode_id)
        intents, dropped_intents = self._write_intentions(
            extraction.intentions, text, now_dt,
            delivery_id=f"episode:{episode_id}" if episode_id else "",
            linked_intention_ids=episode.intention_ids if episode else (),
        )
        if episode_id and (beliefs or intents):
            self.episodes.link(
                episode_id,
                belief_ids=[item.id for item in beliefs],
                intention_ids=[item.id for item in intents],
                user_id=self.user_id,
            )
        return {
            "status": "success" if (beliefs or intents) else "no_change",
            "beliefs": len(beliefs),
            "intentions": len(intents),
            # 和 dropped_intentions 对齐：抽取成功但写盘失败的条目必须能被
            # 宿主看见，否则"这轮它什么都没记住"和"记住了一半"长得一样。
            "dropped_beliefs": max(0, len(extraction.beliefs) - len(beliefs)),
            "dropped_intentions": dropped_intents,
            "episode_id": episode_id,
            "belief_ids": [item.id for item in beliefs],
            "intent_ids": [item.id for item in intents],
        }

    def record_turn(
        self,
        user_msg: str,
        reply: str = "",
        *,
        source: str = "direct",
        session_id: str = "",
        now: Optional[datetime] = None,
        operation_id: str = "",
    ) -> Dict[str, Any]:
        """Store a raw turn only; extraction/decisions stay on the host side."""
        text = (user_msg or "").strip()
        if not text:
            return {"status": "skipped", "reason": "empty_user_message"}
        if source not in self.write_sources:
            return {"status": "skipped", "reason": "source_not_allowed", "source": source}
        _check_operation_id(operation_id)
        episode = self.episodes.add(
            self.user_id, text, reply,
            session_id=session_id, source=source,
            ts=_aware(now, self.tz).timestamp(),
            operation_id=operation_id,
        )
        return {"status": "success" if episode else "skipped",
                "episode_id": episode.id if episode else ""}

    def write(
        self,
        beliefs: Iterable[Any] = (),
        intentions: Iterable[Any] = (),
        *,
        source: str = "direct",
        now: Optional[datetime] = None,
        episode_id: str = "",
        operation_id: str = "",
    ) -> Dict[str, Any]:
        """Write already-structured items (MCP / host-side extraction).

        This does not call an LLM and does not require a user message; the
        caller is responsible for only passing items extracted from a user
        turn. The source whitelist still applies.
        """
        if source not in self.write_sources:
            return {"status": "skipped", "reason": "source_not_allowed", "source": source}
        _check_operation_id(operation_id)
        episode = self._owned_episode(episode_id) if episode_id else None
        now_dt = _aware(now, self.tz)
        if episode is not None and now is None:
            now_dt = datetime.fromtimestamp(episode.ts, _zone(self.tz))
        belief_items = list(beliefs or [])
        intent_items = list(intentions or [])
        if operation_id:
            payload = json.dumps(
                [source, episode_id, _aware(now, self.tz).timestamp() if now is not None else None,
                 belief_items, intent_items],
                sort_keys=True, ensure_ascii=False,
                default=lambda item: item.model_dump(mode="json") if isinstance(item, BaseModel) else str(item),
            )
            fingerprint = hashlib.sha256(payload.encode("utf-8")).hexdigest()
            effective_at = self.episodes.claim_write(self.user_id, operation_id, fingerprint, now_dt.timestamp())
            now_dt = datetime.fromtimestamp(effective_at, _zone(self.tz))
        delivery_id = f"episode:{episode_id}" if episode_id else (f"operation:{operation_id}" if operation_id else "")
        valid_beliefs: List[BeliefIn] = []
        invalid_beliefs = 0
        for raw in belief_items:
            item = coerce_in(raw)
            if item is None:
                invalid_beliefs += 1
            else:
                valid_beliefs.append(item)

        valid_intents: List[IntentIn] = []
        invalid_intents = 0
        for raw in intent_items:
            try:
                valid_intents.append(raw if isinstance(raw, IntentIn) else IntentIn.model_validate(raw))
            except Exception:
                invalid_intents += 1

        written_beliefs = self._write_beliefs(
            valid_beliefs, "", now_dt, episode_id=episode_id, delivery_id=delivery_id,
        )
        written_intents, dropped_intents = self._write_intentions(
            valid_intents, "", now_dt, delivery_id=delivery_id,
            linked_intention_ids=episode.intention_ids if episode is not None else (),
        )
        belief_ids = [item.id for item in written_beliefs]
        intent_ids = [item.id for item in written_intents]
        # ``_write_beliefs`` 只返回成功的那些；以前这里写死 0，于是"通过校验
        # 但写盘抛异常"的条目对宿主完全不可见——看 dropped_beliefs 永远是 0。
        # 逐条失败日志仍在 _write_beliefs 里，这里补上可被程序判断的计数。
        dropped_beliefs = max(0, len(valid_beliefs) - len(written_beliefs))
        if episode_id and (written_beliefs or written_intents):
            self.episodes.link(
                episode_id,
                belief_ids=belief_ids,
                intention_ids=intent_ids,
                user_id=self.user_id,
            )
        return {
            "episode_id": episode_id,
            "status": "success" if (written_beliefs or written_intents) else "no_change",
            "requested_beliefs": len(belief_items),
            "requested_intentions": len(intent_items),
            "beliefs": len(written_beliefs),
            "intentions": len(written_intents),
            # Multiple inputs (including delivery replays) can resolve to the same ID.
            "distinct_beliefs": len(set(belief_ids)),
            "distinct_intentions": len(set(intent_ids)),
            "dropped_beliefs": dropped_beliefs,
            "dropped_intentions": dropped_intents,
            "invalid_beliefs": invalid_beliefs,
            "invalid_intentions": invalid_intents,
            "belief_ids": belief_ids,
            "intent_ids": intent_ids,
        }

    def agenda(self, *, now: Optional[datetime] = None, max_lines: int = 6) -> Dict[str, Any]:
        """Structured short-term agenda. No prompt wording, no side effects."""
        now_dt = _aware(now, self.tz)
        return self.intents.select_agenda(self.user_id, now=now_dt, max_lines=max_lines)

    def _owned_episode(self, episode_id: str, *, known_at: Optional[datetime] = None) -> Episode:
        episode = self.episodes.get(episode_id)
        if episode is None or episode.user_id != self.user_id:
            raise ValueError("episode_id must belong to this user")
        if known_at is not None and round(episode.ts, 6) > _aware(known_at, self.tz).timestamp():
            raise ValueError("A routine cannot be recorded before its source turn")
        return episode

    def label_routine(
        self,
        action: str,
        *,
        time: str = "09:00",
        phase: str = "start",
        weekdays: Iterable[int] = (),
        interval: int = 1,
        anchor_date: Any = None,
        valid_from: Any = None,
        valid_until: Any = None,
        exdates: Iterable[Any] = (),
        rdates: Iterable[Any] = (),
        status: str = "candidate",
        confidence: float = 0.55,
        allow_probe: bool = True,
        sensitivity: str = "",
        note: str = "",
        episode_id: str = "",
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Explicit user label for a weekly routine; no keyword action list."""
        now_dt = _aware(now, self.tz)
        if episode_id:
            self._owned_episode(episode_id, known_at=now_dt)
        routine = self.routines.label(
            self.user_id, action,
            time=time, phase=phase, weekdays=weekdays, interval=interval,
            anchor_date=anchor_date or now_dt.date(),
            timezone=self.tz, valid_from=valid_from, valid_until=valid_until,
            exdates=exdates, rdates=rdates, status=status,
            confidence=confidence, allow_probe=allow_probe,
            sensitivity=sensitivity, note=note,
            episode_id=episode_id,
            now=now_dt,
        )
        return routine.to_dict() if routine else {"status": "skipped"}

    def observe_routine(
        self,
        action: str,
        *,
        occurrence_date: Any = None,
        time: Optional[str] = None,
        phase: str = "start",
        window_basis: str = "event_time",
        weekdays: Optional[Iterable[int]] = None,
        interval: int = 1,
        episode_id: str = "",
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        episode = None
        if episode_id:
            episode = self._owned_episode(episode_id, known_at=now)
            if now is None:
                now = datetime.fromtimestamp(episode.ts, _zone(self.tz))
        now_dt = _aware(now, self.tz)
        routine = self.routines.observe(
            self.user_id, action, occurred_at=now_dt, source_ts=episode.ts if episode else None,
            occurrence_date=occurrence_date, time=time, phase=phase, window_basis=window_basis, weekdays=weekdays,
            interval=interval, timezone=self.tz, episode_id=episode_id,
        )
        if routine is None and occurrence_date is not None and time is None:
            return {"status": "skipped", "reason": "occurrence_time_unknown", "episode_id": episode_id}
        return routine.to_dict() if routine else {"status": "skipped"}

    def routine_probes(self, *, now: Optional[datetime] = None, limit: int = 3) -> List[Dict[str, Any]]:
        return self.routines.probe(self.user_id, now=_aware(now, self.tz), limit=limit)

    def routine_feedback(
        self,
        probe_id: str,
        result: str,
        *,
        now: Optional[datetime] = None,
        note: str = "",
        replacement_date: str = "",
        revises: str = "",
    ) -> Dict[str, Any]:
        routine = self.routines.feedback(
            probe_id, result, now=_aware(now, self.tz), note=note,
            user_id=self.user_id, replacement_date=replacement_date, revises=revises,
        )
        return routine.to_dict() if routine else {"status": "skipped"}

    def episodes_search(
        self,
        query: str = "",
        *,
        after: Any = None,
        before: Any = None,
        limit: int = 3,
        reranker: Any = None,
        topic_only: bool = False,
    ) -> List[Dict[str, Any]]:
        return self.episodes.search(
            self.user_id, query, after=after, before=before, limit=limit,
            reranker=reranker if reranker is not None else self.reranker,
            topic_only=topic_only,
        )

    def prune_episodes(
        self,
        *,
        max_age_days: float = DEFAULT_EPISODE_TTL_DAYS,
        now: Optional[datetime] = None,
    ) -> int:
        """Explicit retention sweep; no background scheduler is involved."""
        return self.episodes.prune(
            self.user_id, max_age_days=max_age_days,
            now=_aware(now, self.tz).timestamp(),
        )

    def reindex_episodes(self, *, limit: Optional[int] = 2000) -> Dict[str, int]:
        """Repair the vector index after a failed upsert (see EpisodeStore.reindex)."""
        return self.episodes.reindex(limit=limit, user_id=self.user_id)

    def _extract(self, user_msg: str, reply: str, now: datetime,
                 timeout: Optional[float] = None) -> Optional[MemoryExtraction]:
        if self.llm is None:
            return None
        prompt = self._build_prompt(user_msg, reply, now)
        try:
            return call_structured(
                self.llm, prompt, MemoryExtraction, retries=2, max_tokens=1600,
                timeout=timeout,
            )
        except Exception:
            logger.warning("memory extraction failed; turn skipped", exc_info=True)
            return None

    def _build_prompt(self, user_msg: str, reply: str, now: datetime) -> str:
        categories = ", ".join(ALL_CATEGORIES)
        return f"""You extract memory from one conversation turn.
Current local time: {now.strftime('%Y-%m-%d %H:%M:%S %Z')} (timezone {self.tz})

Return TWO kinds of records:

1. beliefs: stable facts/preferences about the user, one of 17 categories:
   {categories}
   Beliefs have NO due date. Do not put a one-off task here.

2. intentions: one-off future actions/events/deadlines. Each intention may
   have a due expression. importance means consequence if missed, NOT how often
   it was mentioned. If there is no due date, set ttl_hours (default 24).
   Do not turn a recurring habit ("每天十点睡") into an intention.

Rules:
- Skip past events, third-party plans, hypotheticals, and assistant actions.
- Do not calculate dates. Return the user's surface expression in due.
- If the user only said it once but it is a commitment, keep it; frequency is
  irrelevant.
- If ambiguous, set needs_confirmation true rather than inventing details.
- Empty lists are valid.

User: {user_msg}
Assistant: {(reply or '')[:400]}

Return JSON only:
{{
  "beliefs": [
    {{"category": "goals", "label": "...", "confidence": 0.0,
      "reasoning": "...", "evidence_text": "..."}}
  ],
  "intentions": [
    {{"action": "...", "detail": "...", "due": "后天",
      "ttl_hours": null, "importance": 0.0, "confidence": 0.0,
      "needs_confirmation": false, "recurrence": null}}
  ]
}}"""

    def _existing_belief_index(self, now: datetime) -> Dict[tuple, List[Dict[str, Any]]]:
        index: Dict[tuple, List[Dict[str, Any]]] = {}
        for row in self.memory.state(
            as_of=now.timestamp(), include_archived=True, include_invalidated=True, expand=0,
        ):
            if row.get("invalid_at_ts") is not None and not row.get("superseded_by"):
                continue
            key = (row.get("track", "work"), row.get("category", ""))
            index.setdefault(key, []).append(row)
        return index

    def _find_dedup(
        self,
        index: Dict[tuple, List[Dict[str, Any]]],
        item: BeliefIn,
        track: str,
        due_ts: Optional[float],
        time_kind: str,
    ) -> Optional[Dict[str, Any]]:
        """Return an existing belief that is the same proposition, if any."""
        normalized = _normalize_label(item.label)
        superseded = None
        for row in index.get((track, item.category), []):
            if row.get("routine_id", "") != item.routine_id:
                continue
            if not _time_compatible(
                due_ts, time_kind,
                row.get("due_at_ts"), row.get("time_kind", "none"),
            ):
                continue
            if normalized == _normalize_label(row.get("label", "")):
                if not row.get("superseded_by"):
                    return row
                if superseded is None:
                    superseded = row
        return superseded

    def _write_beliefs(
        self,
        beliefs: List[BeliefIn],
        user_msg: str,
        now: datetime,
        *,
        episode_id: str = "",
        delivery_id: str = "",
    ) -> List[Any]:
        from .memory_v2 import SupersededBelief

        delivery_id = delivery_id or (f"episode:{episode_id}" if episode_id else "")
        written = []
        # Only an untargeted belief needs a search for equivalent labels.
        index = self._existing_belief_index(now) if any(not item.supersedes for item in beliefs) else {}
        for draft in beliefs:
            item = coerce_in(draft)
            if item is None:
                continue
            typed = due_for_write(item, now, self.tz)
            due_ts = typed.due_ts if typed else None
            time_kind = typed.kind if typed else "none"
            time_raw = typed.raw if typed else (item.due or "")
            track = item.track or track_for(item.category)
            match = None if item.supersedes else self._find_dedup(index, item, track, due_ts, time_kind)
            label = match["label"] if match else item.label
            try:
                if item.routine_id:
                    routine = self.routines.get(item.routine_id)
                    if routine is None or routine.user_id != self.user_id:
                        raise ValueError("routine_id must reference a routine owned by this user")
                attributes = {}
                if item.routine_id:
                    attributes["routine_id"] = item.routine_id
                if item.supersedes:
                    attributes["supersedes"] = item.supersedes
                if delivery_id:
                    attributes["observation_id"] = delivery_id
                belief = self.memory.observe(
                    item.category, label,
                    track=track,
                    confidence=item.confidence,
                    reasoning=item.reasoning,
                    evidence_id=episode_id or None,
                    evidence_text="" if episode_id else (item.evidence_text or user_msg[:4000]),
                    due_at_ts=due_ts,
                    time_kind=time_kind,
                    time_raw=time_raw,
                    ts=now.timestamp(),
                    **attributes,
                )
                written.append(belief)
                if match is None:
                    bucket = index.setdefault((track, item.category), [])
                    if item.supersedes and not belief.superseded_by:
                        for row in bucket:
                            if row["id"] == item.supersedes:
                                row["superseded_by"] = belief.id
                    bucket[:] = [row for row in bucket if row.get("id") != belief.id]
                    bucket.append({
                        "id": belief.id,
                        "label": belief.label,
                        "track": belief.track,
                        "category": belief.category,
                        "due_at_ts": belief.due_at_ts,
                        "time_kind": belief.time_kind,
                        "routine_id": item.routine_id,
                        "superseded_by": belief.superseded_by,
                    })
            except SupersededBelief:
                logger.info("ignored a replaced belief: %s", item.label)
            except Exception:
                logger.warning("belief write failed: %s", item.label, exc_info=True)
        return written

    def _write_intentions(
        self, intentions: List[IntentIn], user_msg: str, now: datetime, *,
        delivery_id: str = "", linked_intention_ids: Iterable[str] = (),
    ):
        """Return (written, dropped).

        A surface due we cannot parse used to disappear without a trace, so a
        caller could not tell "nothing to remember" from "everything was
        dropped". The count is now returned and each drop is logged.
        """
        written = []
        dropped = 0
        for draft in intentions:
            title = (draft.action or "").strip()
            if len(title) < 2:
                dropped += 1
                continue
            receipt = ""
            if delivery_id:
                digest = hashlib.sha256(draft.model_dump_json().encode("utf-8")).hexdigest()
                receipt = f"{delivery_id}:{digest}"
                try:
                    applied = self.intents.get_delivery(self.user_id, receipt)
                except Exception:
                    dropped += 1
                    logger.warning("intention delivery lookup failed: %s", title, exc_info=True)
                    continue
                if applied is not None:
                    written.append(applied)
                    continue
            due = parse_due(draft.due, now, self.tz) if draft.due else None
            if due is not None and due.kind == "past":
                dropped += 1
                logger.info("intention dropped (past due): %s", title)
                continue
            if due is not None and due.kind == "recurring":
                dropped += 1
                logger.info("intention dropped (recurring): %s", title)
                continue
            # A surface due we cannot parse must not silently become a 24h TTL.
            if draft.due and due is None and not draft.ttl_hours:
                dropped += 1
                logger.warning(
                    "intention dropped (unparsed due %r): %s", draft.due, title,
                )
                continue

            if due is not None and due.due_ts is not None:
                due_at = due.due_ts
                granularity = _granularity(due.due_ts, self.tz)
                due_kind = _due_kind(title)
                grace_s = 86400 if due.kind != "range" else 0
                lead_s = _lead_seconds(title)
            else:
                ttl_s = int((draft.ttl_hours or 0) * 3600) if draft.ttl_hours else self.default_ttl_s
                due_at = now.timestamp() + max(1, ttl_s)
                granularity = "datetime"
                due_kind = "end"
                grace_s = 0                 # TTL task disappears at its TTL
                lead_s = min(DEFAULT_LEAD_S, max(3600, ttl_s))

            try:
                written.append(self.intents.upsert(
                    self.user_id, title,
                    due_at=due_at,
                    due_kind=due_kind,
                    tz=self.tz,
                    granularity=granularity,
                    kind="event" if due_kind == "start" else "task",
                    detail=draft.detail,
                    importance=_clamp(draft.importance),
                    confidence=_clamp(draft.confidence),
                    rrule=_rrule(draft.recurrence),
                    lead_s=lead_s,
                    grace_s=grace_s,
                    needs_confirmation=draft.needs_confirmation,
                    source_turn=now.isoformat(),
                    source_text=user_msg[:500],
                    now=now,
                    delivery_id=receipt,
                    linked_intention_ids=linked_intention_ids,
                ))
            except Exception:
                dropped += 1
                logger.warning("intention write failed: %s", title, exc_info=True)
        return written, dropped

    # ---------------------------------------------------------------- read
    def build_context(
        self,
        query: str,
        *,
        now: Optional[datetime] = None,
        k: int = 4,
        max_agenda_lines: int = 6,
        mark_agenda: bool = False,
        include_probes: bool = True,
        skip_occurrences: Iterable[str] = (),
    ) -> ContextPack:
        now_dt = _aware(now, self.tz)
        now_ts = now_dt.timestamp()
        # Rank on the index layer first; evidence/reasoning is loaded only for
        # the rows that survive pinned/shown/cross selection. Expanding every
        # belief here turned a 1k-belief context into 1k L0 reads.
        rows = self.memory.state(as_of=now_ts, expand=0)
        skip_occurrences = tuple(skip_occurrences)
        routine_context = self.routines.context(self.user_id, now=now_dt, skip_occurrences=skip_occurrences)
        enrich = getattr(self.memory, "enrich", None)
        for routine in routine_context:
            scoped = [row for row in rows if row.get("routine_id") == routine["routine_id"]]
            selection = rank(scoped, query, k=min(2, max(0, k)), cross_limit=0)
            preferences = selection["pinned"] + selection["shown"]
            routine["preferences"] = enrich(preferences, expand=1) if callable(enrich) else preferences
        rows = [row for row in rows if not row.get("routine_id")]
        query_vec, vectors = self._embed_for(query, rows)
        ranked = rank(
            rows, query, query_vec=query_vec, vectors=vectors, k=k,
        )
        if callable(enrich):
            ranked["pinned"] = enrich(ranked["pinned"], expand=1)
            ranked["shown"] = enrich(ranked["shown"], expand=1)
            ranked["cross"] = enrich(ranked["cross"], expand=1)
        dated = time_bucket(rows, now=now_dt, tz=self.tz) if has_time_intent(query) else []
        agenda_lines: List[str] = []
        try:
            agenda_text = self.intents.render_agenda(
                self.user_id, now=now_dt, max_lines=max_agenda_lines, commit=mark_agenda,
            )
            agenda_lines = [line for line in agenda_text.splitlines() if line.startswith("- ")]
        except Exception:
            logger.debug("agenda render failed", exc_info=True)

        dated_ids = {str(row.get("id")) for row in dated}
        due_review = []
        for row in rows:
            if str(row.get("id")) in dated_ids:
                continue
            if row.get("needs_review") or (row.get("due_in") is not None and row["due_in"] < 3):
                due_review.append(row)
        due_review = due_review[:3]

        episodes = self._context_episodes(query, now_ts, {routine["routine_id"] for routine in routine_context})
        probes: List[Dict[str, Any]] = []
        if include_probes:
            try:
                probes = self.routines.probe(
                    self.user_id, now=now_dt, limit=2, skip_occurrences=skip_occurrences,
                )
                if len(probes) == 2:
                    first, second = probes
                    tied = (first["probe_weight"] == second["probe_weight"]
                            and first["distance_minutes"] == second["distance_minutes"])
                    # The chat host needs one attributable question. Equally
                    # supported alternatives remain visible in routine_probes().
                    probes = [] if tied else [first]
            except Exception:
                logger.debug("routine probe failed", exc_info=True)

        return ContextPack(
            now=now_dt, query=query,
            pinned=ranked["pinned"], dated=dated, related=ranked["shown"],
            cross=ranked["cross"], due_review=due_review,
            agenda_lines=agenda_lines, episodes=episodes,
            routine_probes=probes, hidden_count=ranked["hidden_count"],
            routine_context=routine_context,
        )

    def _context_episodes(self, query: str, now_ts: float, active_routines: set[str]) -> List[Dict[str, Any]]:
        retrospective = has_retrospective(query)
        if not retrospective and not has_personal_query(query):
            return []
        try:
            candidates = self.episodes_search(query, before=now_ts, limit=16, topic_only=not retrospective)
            linked_ids = {bid for episode in candidates for bid in episode["belief_ids"]}
            snapshots = {}
            if linked_ids:
                snapshots = {
                    row["id"]: row for row in self.memory.state(
                        as_of=now_ts, include_archived=True, include_invalidated=True, belief_ids=linked_ids,
                    )
                }
            visited = set(linked_ids)
            pending = {row["superseded_by"] for row in snapshots.values() if row.get("superseded_by")} - visited
            while pending:
                visited.update(pending)
                batch = self.memory.state(
                    as_of=now_ts, include_archived=True, include_invalidated=True, belief_ids=pending,
                )
                snapshots.update((row["id"], row) for row in batch)
                pending = {row["superseded_by"] for row in batch if row.get("superseded_by")} - visited
            selected = []
            repeats = []
            sessions = set()
            for episode in candidates:
                linked = [snapshots[bid] for bid in episode["belief_ids"] if bid in snapshots]
                if any(row.get("routine_id") and row["routine_id"] not in active_routines for row in linked):
                    continue
                updates = []
                for row in linked:
                    if row["invalid_at_ts"] is None or row["invalid_at_ts"] > now_ts:
                        continue
                    update = {"belief_id": row["id"], "label": row["label"], "invalid_at_ts": row["invalid_at_ts"]}
                    replacement_id = row.get("superseded_by")
                    seen = {row["id"]}
                    while replacement_id in snapshots and replacement_id not in seen:
                        seen.add(replacement_id)
                        replacement = snapshots[replacement_id]
                        if replacement["invalid_at_ts"] is None or replacement["invalid_at_ts"] > now_ts:
                            update["replacement"] = {key: replacement[key] for key in ("id", "label", "evidence")}
                            break
                        replacement_id = replacement.get("superseded_by")
                    updates.append(update)
                if updates:
                    episode["belief_updates"] = updates
                session = episode["session_id"] or episode["id"]
                bucket = repeats if session in sessions else selected
                bucket.append(episode)
                sessions.add(session)
            return (selected + repeats)[:4]
        except Exception:
            logger.debug("episode search failed", exc_info=True)
            return []

    def inject(
        self,
        query: str,
        *,
        now: Optional[datetime] = None,
        k: int = 4,
        max_chars: int = 640,
        tool_hint: str = "memory_recall / memory_state",
        skip_occurrences: Iterable[str] = (),
        mark_agenda: bool = True,
        include_probes: bool = True,
    ) -> str:
        max_chars = max(0, int(max_chars))
        if not max_chars:
            return ""
        pack = self.build_context(query, now=now, k=k, mark_agenda=mark_agenda, skip_occurrences=skip_occurrences,
                                  include_probes=include_probes)
        hint = ""
        if pack.hidden_count:
            hint = (
                f"（另有 {pack.hidden_count} 条没展开。问到日期、期限、承诺、进度这类事，"
                f"先调 {tool_hint} 看全再答。）"
            )
        body_budget = max_chars - len(hint) - 1 if hint and max_chars > len(hint) else max_chars
        lines: List[str] = []

        if pack.pinned:
            lines.append("【底线/身份】")
            for row in pack.pinned:
                lines.append(_belief_line(row, pack.now, self.tz))
        if pack.dated:
            lines.append("【和日期有关的】")
            for row in pack.dated:
                line = _dated_line(row, pack.now, self.tz)
                if line:
                    lines.append(line)
        # Short-term tasks go before the long related tail: truncation must not
        # cut the one section whose absence is a commitment failure.
        if pack.agenda_lines:
            lines.append("【短期任务】")
            lines.extend(pack.agenda_lines)
        if pack.routine_context:
            routine_lines = ["【当前情境参考】", _ROUTINE_POLICY]
            for routine in pack.routine_context:
                state = "可能刚结束" if routine["phase"] == "end" else "此时可能在"
                routine_lines.append(f"- {state}{routine['action']}（{routine['window_at'][11:16]}附近）")
                routine_lines.extend(f"  - {row['label']}" for row in routine["preferences"])
            if len("\n".join(lines + routine_lines)) <= body_budget:
                lines.extend(routine_lines)
        if pack.episodes:
            heading = "【历史对话证据】"
            room = body_budget - len("\n".join(lines + [heading])) - 1
            if pack.related or pack.cross:
                room -= min(160, body_budget // 4)
            if room >= 80:
                lines.append(heading)
                count = min(len(pack.episodes), 4, max(1, room // 110))
                for index, episode in enumerate(pack.episodes[:count]):
                    line = _episode_line(episode, query, min(360, (room - 1) // (count - index)))
                    if line:
                        lines.append(line)
                        room -= len(line) + 1
        if pack.related:
            lines.append("【相关】")
            for index, row in enumerate(pack.related):
                lines.append(_belief_line(row, pack.now, self.tz))
                if index < 2:
                    expansion = _expansion_line(row)
                    if expansion:
                        lines.append(expansion)
        if pack.cross:
            lines.append("【顺带想起来】")
            for row in pack.cross:
                lines.append(_belief_line(row, pack.now, self.tz))
        if pack.due_review:
            lines.append("【到期/待复核】")
            for row in pack.due_review:
                lines.append(_due_review_line(row, pack.now, self.tz))

        if pack.routine_probes and include_probes:
            question = pack.routine_probes[0]["suggested_questions"][0]
            suggestion = f"【可选追问】先回应本轮话题，合适时顺口问一句：{question}"
            if len("\n".join([*lines, suggestion])) <= body_budget:
                lines.append(suggestion)
        body = "\n".join(lines).strip()
        if hint and len(hint) <= max_chars:
            limit = max(0, max_chars - len(hint) - 1)
            return f"{body[:limit].rstrip()}\n{hint}".strip()
        return body[:max_chars]

    # ---------------------------------------------------------------- helpers
    def _embed_for(self, query: str, rows: List[Dict[str, Any]]):
        if self.embed_fn is None:
            return None, None
        try:
            texts = dict.fromkeys([query] + [str(row.get("label", "")) for row in rows])
            current = {text: self._vec_cache[text] for text in texts if text in self._vec_cache}
            missing = [text for text in texts if text not in current]
            if missing:
                loaded = dict(zip(missing, self.embed_fn(missing)))
                current.update(loaded)
                self._vec_cache.update(loaded)
                if len(self._vec_cache) > _VEC_CACHE_LIMIT:
                    for stale in list(self._vec_cache)[: len(self._vec_cache) - _VEC_CACHE_LIMIT]:
                        self._vec_cache.pop(stale, None)
            query_vec = current.get(query)
            vectors = {
                str(row.get("id")): current[str(row.get("label", ""))]
                for row in rows
                if str(row.get("label", "")) in current
            }
            return query_vec, vectors
        except Exception:
            logger.debug("embedding failed; falling back to lexical only", exc_info=True)
            return None, None


def _granularity(due_ts: float, tz: str) -> str:
    local = datetime.fromtimestamp(due_ts, _zone(tz))
    return "day" if (local.hour, local.minute, local.second) == (23, 59, 59) else "datetime"


def _due_kind(title: str) -> str:
    if any(word in title for word in ("交", "提交", "截止", "报名", "付款", "还款", "缴费")):
        return "end"
    return "start"


def _lead_seconds(title: str) -> int:
    if any(word in title for word in ("考试", "面试", "答辩", "机票", "签约")):
        return 14 * 86400
    if _due_kind(title) == "end":
        return 7 * 86400
    return DEFAULT_LEAD_S


def _rrule(value: Optional[str]) -> Optional[str]:
    value = (value or "").strip()
    if value.upper().startswith("FREQ="):
        return value
    return None


def _belief_line(row: Dict[str, Any], now: datetime, tz: str) -> str:
    label = str(row.get("label", "")).strip()
    due = row.get("due_at_ts")
    if due:
        human = humanize_due(
            due, now=now, tz=tz,
            kind=str(row.get("time_kind") or "due"),
            raw=str(row.get("time_raw") or ""),
        )
        return f"- {label} — {human}" if human else f"- {label}"
    return f"- {label}"


def _dated_line(row: Dict[str, Any], now: datetime, tz: str) -> str:
    return render_time_line(row, now=now, tz=tz)


def _episode_line(episode: Dict[str, Any], query: str, max_chars: int) -> str:
    text = str(episode.get("user_msg") or "").strip().replace("\n", " ")
    if not text:
        return ""
    stamp = str(episode.get("time") or "")[:16].replace("T", " ")
    prefix = f"- {stamp} 你："
    updates = episode.get("belief_updates", [])
    suffix = ""
    if updates:
        notes = []
        for update in updates:
            replacement = update.get("replacement")
            note = f"「{update['label'][:40]}」已失效"
            if replacement:
                note += f"，当前：{replacement['label'][:50]}"
            notes.append(note)
        suffix = "（" + "；".join(notes) + "）"
    # Keep validity next to the original quote even under a tight budget.
    if len(prefix) + len(suffix) + 20 > max_chars:
        if updates:
            suffix = "（含已失效的旧记忆）"
        if len(prefix) + len(suffix) + 20 > max_chars:
            return ""
    reply = str(episode.get("ai_reply") or "").strip().replace("\n", " ")
    remaining = max_chars - len(prefix) - len(suffix)
    tail = ""
    if reply and remaining >= 80:
        reply_budget = min(len(reply), remaining - len("｜助手：") - min(len(text), remaining * 2 // 3))
        tail = "｜助手：" + clip_episode_text(reply, query, reply_budget)
    return prefix + clip_episode_text(text, query, remaining - len(tail)) + tail + suffix


def _expansion_line(row: Dict[str, Any]) -> str:
    reasoning = str(row.get("reasoning") or "").strip()
    evidence = row.get("evidence_texts") or []
    if not reasoning and not evidence:
        return ""
    text = reasoning[:80]
    if evidence:
        text = f"{text}｜原话：{str(evidence[0])[:80]}" if text else f"原话：{str(evidence[0])[:80]}"
    return f"  ↳ {text}"


def _due_review_line(row: Dict[str, Any], now: datetime, tz: str) -> str:
    label = str(row.get("label", "")).strip()
    due = row.get("due_at_ts")
    if due:
        human = humanize_due(due, now=now, tz=tz, kind=str(row.get("time_kind") or "due"),
                             raw=str(row.get("time_raw") or ""))
        return f"- {label} — {human}"
    retention = row.get("retention")
    if retention is not None:
        return f"- {label}（保持率 {float(retention) * 100:.0f}%，需复核）"
    return f"- {label}"
