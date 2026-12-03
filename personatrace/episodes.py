"""Episode store: raw conversation turns with provenance.

Beliefs are conclusions; episodes are the turns they came from. The same store
also keeps episode links to beliefs and intentions so a retrospective query can
show both "what was said" and "what we concluded".

SQLite is the source of truth. A vector index may be added later as a candidate
generator; this module deliberately starts with lexical + time filtering.
"""

from __future__ import annotations

import json
import logging
import math
import re
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, time as dtime
from typing import Any, Dict, Iterable, List, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

DEFAULT_TZ = "Asia/Shanghai"
DEFAULT_EPISODE_TTL_DAYS = 90
MAX_EPISODE_CANDIDATES = 5000
REINDEX_BATCH_SIZE = 128
# Reciprocal rank fusion constant, matching the usual 60. Kept for callers that
# still ask for rank fusion; the store's own merge uses scaled weights below.
RRF_K = 60
# Relative weight of each retrieval arm when the two are blended. The vector arm
# leads because episode text is a whole exchange; lexical only rescues exact
# names and numbers the embedder blurs.
VECTOR_WEIGHT = 1.0
LEXICAL_WEIGHT = 0.5
ALLOWED_SOURCES = frozenset({"direct", "bridge", "console"})
_ACTIVITY_REPORT_FIELDS = frozenset({
    "action", "phase", "precision", "local_date", "local_time", "time_expression", "evidence", "timezone",
})
_ACTIVITY_PHASES = frozenset({"start", "end", "ongoing", "occurrence"})
_ACTIVITY_PRECISIONS = frozenset({"minute", "recent", "approximate", "day", "unknown"})
logger = logging.getLogger(__name__)

_CJK = re.compile(r"[\u4e00-\u9fff]")
_WORD = re.compile(r"[a-zA-Z0-9_]+")
RETROSPECTIVE_MARKERS = (
    "上次", "之前", "那天", "上周", "昨天", "还记得", "聊过", "说过",
    "以前", "当时",
)

# English must use phrases/word boundaries. Substring matching made
# "Chicago" match "ago", "order a pizza" match "order", and "my first task"
# match "first", which replayed transcripts for ordinary queries.
_RETROSPECTIVE_PATTERNS = tuple(re.compile(pattern) for pattern in (
    r"\b(?:last|previous|prior)\s+(?:time|week|month|year|weekend|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
    r"\b(?:remember|recall)\b",
    r"\bremind me\b",
    r"\b(?:last|previous|earlier)\s+(?:chat|conversation|discussion)\b",
    r"\byou\s+(?:suggested|recommended|mentioned|told me)\b",
    r"\b(?:back then|used to|earlier|previously)\b",
    r"\b(?:yesterday|overnight|ago)\b",
    r"\bhow many\s+(?:days?|weeks?|months?|years?|hours?|minutes?)\b",
    r"\bwhen did\b",
    r"\bwhat (?:date|day|year)\b",
    r"\bwhich (?:day|event|month|year)\b",
    r"\bhappened first\b",
    r"\border of\b",
    r"\bin order\b",
    r"\bmore recently\b|\bmost recent\b",
    r"\bpast (?:week|month|weekend|few|two|three)\b",
    r"\bwhat was the date\b",
    r"\bhow old\b",
    r"\bwhat did\b.*\bbefore\b",
))

_PERSONAL_QUERY_PATTERNS = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    r"\b(?:recommend|suggest)\b.*\b(?:me|my|i|i'd)\b",
    r"\bany (?:\w+ ){0,2}(?:tips|advice|ideas|suggestions|recommendations)\b",
    r"\bwhat should i\b",
    r"\bdo you think\b.*\b(?:i|my)\b|\b(?:i|my)\b.*\bwhat do you think\b",
    r"\b(?:how (?:often|much|many)|what|where|which)\b.*\b(?:i|my)\b",
    r"(?:给我|帮我|适合我).{0,16}(?:推荐|建议|选)",
    r"(?:推荐|建议).{0,16}(?:给我|我|适合)",
    r"我.{0,30}(?:现在|目前|最近|一共|总共|加起来|多少|几次|哪[个里儿])",
))
_QUERY_STOP_WORDS = frozenset("""
    a an and are as at be been can could did do does for from had has have how i
    in is it me my of on or our should some than that the their them they this to
    was we were what when where which who will with would you your
    advice any ideas interesting much many often recent recommend recommendations
    suggest suggestions tips find give get like best need know total time
    helpful might something think
""".split())
_QUERY_FILLER = re.compile(
    r"能不能|可不可以|能帮我|可以|有没有|有什么|什么|帮我|给我|适合我|推荐|建议|一下|"
    r"现在|目前|最近|之前|以前|一共|总共|加起来|多少|几次|哪个|哪里|哪儿|想知道"
)


def has_retrospective(query: str) -> bool:
    text = (query or "").lower()
    if any(marker in text for marker in RETROSPECTIVE_MARKERS):
        return True
    return any(pattern.search(text) for pattern in _RETROSPECTIVE_PATTERNS)


def has_personal_query(query: str) -> bool:
    return any(pattern.search(query or "") for pattern in _PERSONAL_QUERY_PATTERNS)


def _topic_tokens(query: str) -> List[str]:
    text = _QUERY_FILLER.sub(" ", query.lower())
    words = [word for word in _WORD.findall(text) if len(word) > 1 and word not in _QUERY_STOP_WORDS]
    for group in re.findall(r"[\u4e00-\u9fff]+", text):
        words.extend(group[index:index + 2] for index in range(len(group) - 1))
    return words


def clip_episode_text(text: str, query: str, limit: int) -> str:
    """Fit a quote into the budget, keeping its most topical sentence in view."""
    if len(text) <= limit:
        return text
    if limit < 6:
        return text[:limit]
    terms = set(_topic_tokens(query))
    starts = [0] + [match.end() for match in re.finditer(r"[。！？]|[.!?]\s+", text)]
    ends = starts[1:] + [len(text)]
    spans = zip(starts, ends)
    start, end = max(spans, key=lambda span: len(terms.intersection(_tokens(text[span[0]:span[1]]))))
    if end - start > limit:
        # A long unbroken paragraph can still contain a late exact match.
        lowered = text.lower()
        offsets = [lowered.find(term, start, end) for term in terms]
        hit = min((offset for offset in offsets if offset >= start), default=start)
        start = max(start, hit - limit // 3)
    prefix = "…" if start else ""
    excerpt = text[start:start + limit - len(prefix)]
    if start + len(excerpt) < len(text):
        excerpt = excerpt[:-1].rstrip() + "…"
    return prefix + excerpt.lstrip()


def _zone(tz: str) -> ZoneInfo:
    try:
        return ZoneInfo(tz or DEFAULT_TZ)
    except Exception:
        return ZoneInfo(DEFAULT_TZ)


def _epoch(value: Any, tz: str) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, bool) or not math.isfinite(value):
            raise ValueError("Expected a finite timestamp")
        return float(value)
    if isinstance(value, date) and not isinstance(value, datetime):
        value = datetime.combine(value, dtime.min)
    parsed = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=_zone(tz))
    return parsed.timestamp()


def _like_escape(text: str) -> str:
    return text.replace("~", "~~").replace("%", "~%").replace("_", "~_")


def _activity_report_payload(report: dict, user_msg: str, source_ts: float) -> str:
    if not isinstance(report, dict) or (report.keys() - {"recurrence", "one_off_evidence"}) != _ACTIVITY_REPORT_FIELDS:
        raise ValueError("Activity report fields do not match the store schema")
    for key in ("action", "phase", "precision", "evidence", "timezone"):
        if not isinstance(report[key], str) or not report[key].strip():
            raise ValueError(f"Activity report {key} must be nonempty text")
    for key in ("local_date", "local_time", "time_expression"):
        if report[key] is not None and (not isinstance(report[key], str) or not report[key].strip()):
            raise ValueError(f"Activity report {key} must be nonempty text or null")
    if report["phase"] not in _ACTIVITY_PHASES:
        raise ValueError("Activity report phase is invalid")
    precision = report["precision"]
    if precision not in _ACTIVITY_PRECISIONS:
        raise ValueError("Activity report precision is invalid")
    if report["evidence"] not in user_msg:
        raise ValueError("Activity report evidence must be quoted from the source user message")
    if "one_off_evidence" in report:
        quote = report["one_off_evidence"]
        if not isinstance(quote, str) or not quote.strip() or quote not in user_msg:
            raise ValueError("Activity one-off evidence must be quoted from the source user message")
    expression = report["time_expression"]
    if expression is not None and expression not in report["evidence"]:
        raise ValueError("Activity report time_expression must be quoted from the activity evidence")
    if precision != "unknown" and expression is None:
        raise ValueError("Activity report time_expression is required for a temporal interpretation")
    try:
        zone = ZoneInfo(report["timezone"])
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError("Activity report timezone is invalid") from exc
    day = report["local_date"]
    if precision == "day" and day is None:
        raise ValueError("Activity report day precision requires local_date")
    if precision == "unknown" and day is not None:
        raise ValueError("Activity report unknown precision cannot claim local_date")
    if day is not None:
        try:
            parsed_day = date.fromisoformat(day)
        except ValueError as exc:
            raise ValueError("Activity report local_date must be YYYY-MM-DD") from exc
        if parsed_day.isoformat() != day:
            raise ValueError("Activity report local_date must be YYYY-MM-DD")
        if parsed_day > datetime.fromtimestamp(source_ts, zone).date():
            raise ValueError("Activity report local_date is after the source turn")
    if "recurrence" in report:
        calendar = report["recurrence"]
        if not isinstance(calendar, dict) or calendar.keys() != {"evidence", "weekdays", "interval"}:
            raise ValueError("Activity recurrence needs evidence, weekdays and interval")
        evidence, days, interval = calendar["evidence"], calendar["weekdays"], calendar["interval"]
        if not isinstance(evidence, str) or not evidence.strip() or evidence not in user_msg:
            raise ValueError("Activity recurrence evidence must be quoted from the user message")
        if (not isinstance(days, list) or not days or any(type(d) is not int or not 1 <= d <= 7 for d in days)
                or type(interval) is not int or interval not in (1, 2)):
            raise ValueError("Invalid activity recurrence weekdays or interval")
        anchor_day = parsed_day if day else None
        if anchor_day is None and precision == "recent":
            anchor_day = datetime.fromtimestamp(source_ts, zone).date()
        if anchor_day is not None and anchor_day.isoweekday() not in days:
            raise ValueError("Activity recurrence does not cover this observation's weekday")
    clock = report["local_time"]
    if (precision == "minute") != (clock is not None):
        raise ValueError("Activity report local_time is required exactly for minute precision")
    if clock is not None:
        literal_clock = r"(?:[01][0-9]|2[0-3]):[0-5][0-9]"
        if not re.fullmatch(literal_clock, clock):
            raise ValueError("Activity report local_time must be HH:MM")
        if re.fullmatch(literal_clock, expression) and expression != clock:
            raise ValueError("Activity report local_time contradicts the quoted clock")
        if day is not None:
            moment = datetime.combine(parsed_day, dtime.fromisoformat(clock), zone)
            if moment.utcoffset() != moment.replace(fold=1).utcoffset():
                raise ValueError("The local clock is ambiguous or nonexistent in this timezone")
            if moment.timestamp() > source_ts:
                raise ValueError("The reported clock is after the source turn")
    return json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _episode_doc(episode: Episode, limit: int = 1500) -> str:
    """Text handed to a reranker. Cross-encoders cap at 512 tokens anyway."""
    text = f"{episode.user_msg}\n{episode.ai_reply}".strip()
    return text[:limit] or " "


def _tokens(text: str) -> List[str]:
    text = (text or "").lower()
    words = _WORD.findall(text)
    # Character bigrams are the useful unit for Chinese; single characters add
    # recall for very short labels.
    cjk_chars = "".join(_CJK.findall(text))
    grams = [cjk_chars[i:i + 2] for i in range(max(0, len(cjk_chars) - 1))]
    return words + grams + list(cjk_chars)


@dataclass
class Episode:
    id: str
    user_id: str
    session_id: str
    ts: float
    user_msg: str
    ai_reply: str
    source: str = "direct"
    belief_ids: List[str] = field(default_factory=list)
    intention_ids: List[str] = field(default_factory=list)

    def to_dict(self, include_reply: bool = True, tz: Optional[str] = None) -> Dict[str, Any]:
        return {
            "id": self.id,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "ts": self.ts,
            "time": datetime.fromtimestamp(self.ts, _zone(tz or DEFAULT_TZ)).isoformat(),
            "user_msg": self.user_msg,
            "ai_reply": self.ai_reply if include_reply else "",
            "source": self.source,
            "belief_ids": list(self.belief_ids),
            "intention_ids": list(self.intention_ids),
        }


class EpisodeStore:
    """Append-only turn log with lexical + time-window retrieval."""

    def __init__(
        self,
        path: str = ":memory:",
        default_tz: str = DEFAULT_TZ,
        *,
        vector_index: Any = None,
    ) -> None:
        self.path = str(path)
        self.tz = default_tz or DEFAULT_TZ
        self.vector_index = vector_index
        if self.path != ":memory:":
            import os
            parent = os.path.dirname(os.path.abspath(self.path))
            if parent:
                os.makedirs(parent, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False, timeout=10.0)
        self.conn.row_factory = sqlite3.Row
        try:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL DEFAULT '',
                    ts REAL NOT NULL,
                    user_msg TEXT NOT NULL,
                    ai_reply TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT 'direct',
                    belief_ids TEXT NOT NULL DEFAULT '[]',
                    intention_ids TEXT NOT NULL DEFAULT '[]'
                );
                CREATE INDEX IF NOT EXISTS i_episodes_user_ts
                    ON episodes(user_id, ts);
                CREATE TABLE IF NOT EXISTS episode_activity_reports (
                    episode_id TEXT NOT NULL,
                    recorded_at REAL NOT NULL,
                    report TEXT NOT NULL,
                    PRIMARY KEY (episode_id, report)
                );
                CREATE TRIGGER IF NOT EXISTS delete_episode_activity_reports
                    AFTER DELETE ON episodes
                    BEGIN
                        DELETE FROM episode_activity_reports WHERE episode_id = OLD.id;
                    END;
                CREATE TABLE IF NOT EXISTS write_deliveries (
                    user_id TEXT NOT NULL,
                    operation_id TEXT NOT NULL,
                    fingerprint TEXT NOT NULL,
                    effective_at REAL NOT NULL,
                    PRIMARY KEY (user_id, operation_id)
                );
                """
            )
            if vector_index is not None:
                self._enable_vector_cleanup()
            self.conn.commit()
        except Exception:
            self.conn.close()
            raise

    def _enable_vector_cleanup(self) -> None:
        # The table's existence also tells later SQLite-only connections
        # that this database has been used with a vector index.
        self.conn.execute("""CREATE TABLE IF NOT EXISTS episode_vector_deletions (
            id TEXT PRIMARY KEY, user_id TEXT NOT NULL
        )""")

    def add(
        self,
        user_id: str,
        user_msg: str,
        ai_reply: str = "",
        *,
        session_id: str = "",
        source: str = "direct",
        ts: Optional[float] = None,
        belief_ids: Iterable[str] = (),
        intention_ids: Iterable[str] = (),
        operation_id: str = "",
    ) -> Optional[Episode]:
        user_id = (user_id or "").strip()
        user_msg = (user_msg or "").strip()
        ai_reply = (ai_reply or "").strip()
        if not user_id or not user_msg:
            return None
        source = (source or "direct").strip()
        if source not in ALLOWED_SOURCES:
            return None
        ts = float(ts if ts is not None else datetime.now(_zone(self.tz)).timestamp())
        session_id = (session_id or "").strip()
        seed = f"{user_id}:{session_id}:{ts:.3f}:{user_msg}"
        if operation_id:
            seed = json.dumps(["turn", user_id, operation_id])
        elif any(":" in field for field in (user_id, session_id, user_msg)):
            # Keep pre-upgrade evidence links, but only reuse a legacy ID
            # when all the original identity fields match.
            legacy = self.get(str(uuid.uuid5(uuid.NAMESPACE_URL, seed)))
            if not (legacy and (legacy.user_id, legacy.session_id, f"{legacy.ts:.3f}", legacy.user_msg)
                    == (user_id, session_id, f"{ts:.3f}", user_msg)):
                seed = json.dumps(["episode", user_id, session_id, f"{ts:.3f}", user_msg])
        episode = Episode(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, seed)),
            user_id=user_id,
            session_id=session_id,
            ts=ts,
            user_msg=user_msg,
            ai_reply=ai_reply,
            source=source,
            belief_ids=list(dict.fromkeys(str(x) for x in belief_ids if x)),
            intention_ids=list(dict.fromkeys(str(x) for x in intention_ids if x)),
        )
        with self._lock:
            self.conn.execute(
                """INSERT OR IGNORE INTO episodes
                   (id, user_id, session_id, ts, user_msg, ai_reply, source,
                    belief_ids, intention_ids)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    episode.id, episode.user_id, episode.session_id, episode.ts,
                    episode.user_msg, episode.ai_reply, episode.source,
                    json.dumps(episode.belief_ids, ensure_ascii=False),
                    json.dumps(episode.intention_ids, ensure_ascii=False),
                ),
            )
            self.conn.commit()
        stored = self.get(episode.id) or episode
        if operation_id and (
            stored.user_id, stored.user_msg, stored.ai_reply, stored.session_id, stored.source
        ) != (episode.user_id, episode.user_msg, episode.ai_reply, episode.session_id, episode.source):
            raise ValueError("operation_id already belongs to a different turn")
        if self.vector_index is not None:
            try:
                self._index_episodes([stored])
            except Exception:
                logger.warning("episode vector upsert failed", exc_info=True)
        return stored

    def claim_write(self, user_id: str, operation_id: str, fingerprint: str, now: float) -> float:
        with self._lock, self.conn:
            self.conn.execute(
                """INSERT OR IGNORE INTO write_deliveries (user_id, operation_id, fingerprint, effective_at)
                   VALUES (?, ?, ?, ?)""",
                (user_id, operation_id, fingerprint, now),
            )
            receipt = self.conn.execute(
                "SELECT fingerprint, effective_at FROM write_deliveries WHERE user_id=? AND operation_id=?",
                (user_id, operation_id),
            ).fetchone()
            if receipt["fingerprint"] != fingerprint:
                raise ValueError("operation_id already belongs to a different write")
            return float(receipt["effective_at"])

    def link(
        self,
        episode_id: str,
        *,
        belief_ids: Iterable[str] = (),
        intention_ids: Iterable[str] = (),
        user_id: Optional[str] = None,
    ) -> Optional[Episode]:
        with self._lock, self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            row = self.conn.execute(
                "SELECT * FROM episodes WHERE id = ?",
                (episode_id,),
            ).fetchone()
            if row is None or (user_id is not None and row["user_id"] != user_id):
                return None
            beliefs = json.loads(row["belief_ids"] or "[]")
            intentions = json.loads(row["intention_ids"] or "[]")
            beliefs.extend(str(x) for x in belief_ids if x)
            intentions.extend(str(x) for x in intention_ids if x)
            beliefs = list(dict.fromkeys(beliefs))
            intentions = list(dict.fromkeys(intentions))
            self.conn.execute(
                "UPDATE episodes SET belief_ids = ?, intention_ids = ? WHERE id = ?",
                (json.dumps(beliefs, ensure_ascii=False),
                 json.dumps(intentions, ensure_ascii=False), episode_id),
            )
            return self.get(episode_id)

    @staticmethod
    def _from_row(row: sqlite3.Row) -> Episode:
        return Episode(
            id=row["id"], user_id=row["user_id"], session_id=row["session_id"],
            ts=float(row["ts"]), user_msg=row["user_msg"], ai_reply=row["ai_reply"],
            source=row["source"],
            belief_ids=json.loads(row["belief_ids"] or "[]"),
            intention_ids=json.loads(row["intention_ids"] or "[]"),
        )

    def get(self, episode_id: str) -> Optional[Episode]:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM episodes WHERE id = ?", (episode_id,)
            ).fetchone()
        return self._from_row(row) if row else None

    def get_many(self, episode_ids: Iterable[str]) -> Dict[str, Episode]:
        ids = [str(x) for x in episode_ids if x]
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        with self._lock:
            rows = self.conn.execute(
                f"SELECT * FROM episodes WHERE id IN ({placeholders})", ids,
            ).fetchall()
        return {row["id"]: self._from_row(row) for row in rows}

    def save_activity_reports(
        self, user_id: str, episode_id: str, reports: list[dict], *, recorded_at: float,
    ) -> None:
        """Store evidence-level reports atomically, retaining first visibility on retry."""
        if isinstance(recorded_at, bool) or not isinstance(recorded_at, (int, float)) or not math.isfinite(recorded_at):
            raise ValueError("recorded_at must be a finite timestamp")
        with self._lock, self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            source = self.conn.execute(
                "SELECT ts, user_msg FROM episodes WHERE user_id=? AND id=?", (user_id, episode_id),
            ).fetchone()
            if source is None:
                raise ValueError("episode_id must belong to this user")
            if recorded_at < source["ts"]:
                raise ValueError("recorded_at must be at or after the source episode")
            payloads = [_activity_report_payload(report, source["user_msg"], source["ts"]) for report in reports]
            self.conn.executemany(
                """INSERT INTO episode_activity_reports (episode_id, recorded_at, report)
                   VALUES (?, ?, ?) ON CONFLICT (episode_id, report) DO NOTHING""",
                ((episode_id, recorded_at, payload) for payload in payloads),
            )

    def activity_reports(
        self, user_id: str, episode_id: str, *, known_as_of: float | None = None,
    ) -> list[dict]:
        """Read a user's reports that were known by the optional replay boundary."""
        before = _epoch(known_as_of, self.tz)
        return self._activity_reports_for(user_id, [episode_id], before).get(episode_id, [])

    def _activity_reports_for(
        self, user_id: str, ids: list[str], before: float | None,
    ) -> dict[str, list[dict]]:
        grouped: dict[str, list[dict]] = {}
        with self._lock:
            # Keep searches with unusually large result limits under SQLite's bind limit.
            for start in range(0, len(ids), 500):
                batch = ids[start:start + 500]
                placeholders = ",".join("?" for _ in batch)
                sql = (
                    "SELECT r.episode_id, r.report FROM episode_activity_reports r "
                    "JOIN episodes e ON e.id=r.episode_id "
                    f"WHERE e.user_id=? AND r.episode_id IN ({placeholders})"
                )
                params: list[Any] = [user_id, *batch]
                if before is not None:
                    sql += " AND r.recorded_at<=?"
                    params.append(before)
                for row in self.conn.execute(sql + " ORDER BY r.recorded_at, r.rowid", params):
                    grouped.setdefault(row["episode_id"], []).append(json.loads(row["report"]))
        return grouped

    def _with_activity_reports(self, user_id: str, hits: list[dict], before: float | None) -> list[dict]:
        reports = self._activity_reports_for(user_id, [hit["id"] for hit in hits], before)
        for hit in hits:
            if hit["id"] in reports:
                hit["activity_reports"] = reports[hit["id"]]
        return hits

    def recent(self, user_id: str, limit: int = 5) -> List[Episode]:
        with self._lock:
            rows = self.conn.execute(
                """SELECT * FROM episodes WHERE user_id = ?
                   ORDER BY ts DESC LIMIT ?""",
                (user_id, max(1, int(limit))),
            ).fetchall()
        return [self._from_row(row) for row in rows]

    def search(
        self,
        user_id: str,
        query: str = "",
        *,
        after: Any = None,
        before: Any = None,
        limit: int = 3,
        include_reply: bool = True,
        reranker: Any = None,
        rerank_top: int = 30,
        topic_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """Lexical + recency retrieval inside an optional time window.

        ``reranker`` is an optional cross-encoder-like object exposing
        ``predict([(query, doc), ...]) -> scores``. When given, the head of the
        fused list is re-scored and the tail keeps the fused order, so recall at
        larger k is unchanged. Passing ``None`` (the default) leaves behaviour
        exactly as it was.
        """
        after_ts = _epoch(after, self.tz)
        before_ts = _epoch(before, self.tz)
        q = (query or "").strip()
        if topic_only and not q:
            return []
        base = "SELECT * FROM episodes WHERE user_id = ?"
        base_params: List[Any] = [user_id]
        if after_ts is not None:
            base += " AND ts >= ?"
            base_params.append(after_ts)
        if before_ts is not None:
            base += " AND ts <= ?"
            base_params.append(before_ts)

        if not q:
            sql = base + " ORDER BY ts DESC LIMIT 500"
            with self._lock:
                rows = self.conn.execute(sql, base_params).fetchall()
            episodes = [self._from_row(row) for row in rows]
            hits = [e.to_dict(include_reply, self.tz) for e in episodes[:max(1, int(limit))]]
            return self._with_activity_reports(user_id, hits, before_ts)

        # Do not rank only the newest 500 rows: with >500 episodes the oldest
        # ones become permanently unsearchable, and a vector id outside that
        # window is dropped. Build a lexical candidate set with SQL LIKE
        # (bounded) and fetch vector hits by id independently.
        tokens = _topic_tokens(q) if topic_only else _tokens(q)
        q_tokens = list(dict.fromkeys(tokens))[:24]
        candidates: List[Episode] = []
        if q_tokens:
            clauses = []
            candidate_params = list(base_params)
            for token in q_tokens:
                escaped = _like_escape(token)
                clauses.append("(user_msg LIKE ? ESCAPE '~' OR ai_reply LIKE ? ESCAPE '~')")
                candidate_params.extend([f"%{escaped}%", f"%{escaped}%"])
            sql = base + " AND (" + " OR ".join(clauses) + ")"
            sql += f" ORDER BY ts DESC LIMIT {MAX_EPISODE_CANDIDATES}"
            with self._lock:
                rows = self.conn.execute(sql, candidate_params).fetchall()
            candidates = [self._from_row(row) for row in rows]

        vector_hits: List[tuple[float, Episode]] = []
        if self.vector_index is not None:
            try:
                hits = self.vector_index.query(
                    q, user_id=user_id, limit=max(10, int(limit) * 3),
                    after=after_ts, before=before_ts,
                )
                ids = [str(hit.get("id")) for hit in hits if hit.get("id")]
                fetched = self.get_many(ids)
                for hit in hits:
                    score = float(hit.get("score", 0.0))
                    # Implicit recall needs a relevance floor. Some indices
                    # return their nearest hit even for an unrelated query.
                    if topic_only and score < 0.45:
                        continue
                    episode = fetched.get(str(hit.get("id")))
                    if episode is None:
                        continue
                    if episode.user_id != user_id:
                        continue
                    if after_ts is not None and episode.ts < after_ts:
                        continue
                    if before_ts is not None and episode.ts > before_ts:
                        continue
                    vector_hits.append((score, episode))
            except Exception:
                logger.warning("episode vector query failed; using lexical fallback", exc_info=True)

        q_set = set(q_tokens if topic_only else tokens)
        lexical_hits: List[tuple[float, Episode]] = []
        if q_set and candidates:
            docs = [(e, _tokens(e.user_msg + " " + e.ai_reply)) for e in candidates]
            df = {tok: 0 for tok in q_set}
            for _ep, toks in docs:
                tok_set = set(toks)
                for tok in q_set & tok_set:
                    df[tok] += 1
            total = len(docs)
            for ep, toks in docs:
                tok_set = set(toks)
                lexical = 0.0
                for tok in q_set & tok_set:
                    lexical += math.log(1.0 + total / max(1, df[tok]))
                if q in ep.user_msg:
                    lexical += 2.0
                if lexical <= 0:
                    continue
                age_days = max(0.0, (datetime.now(_zone(self.tz)).timestamp() - ep.ts) / 86400.0)
                lexical_hits.append((lexical + 0.25 / (1.0 + age_days / 30.0), ep))
            lexical_hits.sort(key=lambda item: (-item[0], -item[1].ts))

        # Merge the two arms on one scale instead of concatenating: appending
        # lexical hits after every vector hit meant lexical contributed nothing
        # once the vector arm filled the limit, so "hybrid" was really
        # vector-only. Pure rank fusion (RRF) was measured separately and lost
        # 15 points of recall@3 here, because the caller aggregates episode
        # scores per session with max() and rank-only scores destroy the
        # magnitude information that aggregation relies on. Min-max scaling per
        # arm keeps both the scale and the contribution.
        by_id: Dict[str, Episode] = {}
        blended: Dict[str, float] = {}
        for weight, hits in ((VECTOR_WEIGHT, vector_hits), (LEXICAL_WEIGHT, lexical_hits)):
            if not hits:
                continue
            top = max(score for score, _ in hits) or 1.0
            for score, episode in hits:
                by_id.setdefault(episode.id, episode)
                blended[episode.id] = blended.get(episode.id, 0.0) + (
                    weight * max(0.0, score) / top
                )
        ordered = sorted(blended.items(), key=lambda item: (-item[1], item[0]))
        reranked = False
        if reranker is not None and q and ordered:
            head = ordered[:max(1, int(rerank_top))]
            try:
                pairs = [(q, _episode_doc(by_id[eid])) for eid, _ in head]
                scores = reranker.predict(pairs, batch_size=32, show_progress_bar=False)
                by_score = sorted(
                    ((eid, float(score)) for (eid, _), score in zip(head, scores)),
                    key=lambda kv: (-kv[1], kv[0]),
                )
                ordered = by_score + ordered[len(head):]
                reranked = True
            except Exception:
                logger.warning("episode rerank failed; keeping fused order", exc_info=True)
        rows = []
        for rank, (episode_id, score) in enumerate(ordered[:max(1, int(limit))], 1):
            # A cross-encoder returns logits on a different scale from the fused
            # fused score (roughly -11..+11 vs 0..2). Mixing the two and letting a
            # caller re-sort by score silently inverted the head and the tail.
            # Emit a rank-monotone score instead so any downstream max/order
            # aggregation sees one consistent scale.
            value = 1.0 / rank if reranked else score
            rows.append({
                **by_id[episode_id].to_dict(include_reply, self.tz),
                "score": round(value, 6),
            })
        return self._with_activity_reports(user_id, rows, before_ts)

    def delete(self, episode_id: str) -> bool:
        return self._delete_matching(" WHERE id=?", [episode_id]) > 0

    def prune(
        self,
        user_id: Optional[str] = None,
        *,
        max_age_days: float = DEFAULT_EPISODE_TTL_DAYS,
        now: Any = None,
    ) -> int:
        """Delete episodes older than the configured retention window.

        There is no background scheduler; the host calls this explicitly.
        """
        if max_age_days is None or float(max_age_days) <= 0:
            return 0
        if isinstance(max_age_days, bool) or not math.isfinite(float(max_age_days)):
            raise ValueError("max_age_days must be a finite number")
        now_ts = _epoch(now, self.tz) if now is not None else datetime.now(_zone(self.tz)).timestamp()
        cutoff = now_ts - float(max_age_days) * 86400.0
        return self.purge(user_id=user_id, before=cutoff)

    def purge(self, user_id: Optional[str] = None, before: Any = None) -> int:
        clauses, params = [], []
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        before_ts = _epoch(before, self.tz)
        if before_ts is not None:
            clauses.append("ts < ?")
            params.append(before_ts)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        return self._delete_matching(where, params, user_id=user_id, clear_deliveries=before_ts is None)

    def _delete_matching(self, where: str, params: List[Any], *, user_id: Optional[str] = None,
                         clear_deliveries: bool = False) -> int:
        with self._lock, self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            if self.vector_index is not None:
                self._enable_vector_cleanup()
            if self.conn.execute("SELECT 1 FROM sqlite_master WHERE name='episode_vector_deletions'").fetchone():
                self.conn.execute(
                    "INSERT OR IGNORE INTO episode_vector_deletions SELECT id, user_id FROM episodes" + where, params,
                )
            cur = self.conn.execute("DELETE FROM episodes" + where, params)
            if clear_deliveries:
                if user_id is None:
                    self.conn.execute("DELETE FROM write_deliveries")
                else:
                    self.conn.execute("DELETE FROM write_deliveries WHERE user_id=?", (user_id,))
        if self.vector_index is not None:
            self._flush_vector_deletions(user_id)
        return cur.rowcount

    def _flush_vector_deletions(self, user_id: Optional[str]) -> None:
        where = " WHERE user_id=?" if user_id is not None else ""
        params = (user_id,) if user_id is not None else ()
        while True:
            with self._lock, self.conn:
                self.conn.execute("BEGIN IMMEDIATE")
                self._enable_vector_cleanup()
                rows = self.conn.execute(
                    "SELECT id FROM episode_vector_deletions" + where + " LIMIT ?", (*params, REINDEX_BATCH_SIZE),
                ).fetchall()
                if not rows:
                    return
                ids = [row["id"] for row in rows]
                live = self._live_ids(ids)
                removed = [eid for eid in ids if eid not in live]
                if removed:
                    try:
                        self.vector_index.delete(removed)
                    except Exception as exc:
                        raise RuntimeError("Vector deletion pending; retry deletion or reindex with the index attached") from exc
                self.conn.executemany("DELETE FROM episode_vector_deletions WHERE id=?", [(eid,) for eid in ids])

    def _live_ids(self, ids: List[str]) -> set[str]:
        params = ",".join("?" for _ in ids)
        return {row["id"] for row in self.conn.execute(f"SELECT id FROM episodes WHERE id IN ({params})", ids)}

    def _index_episodes(self, episodes: Iterable[Episode]) -> None:
        batch = list(episodes)
        self.vector_index.upsert(batch)
        # Embedding runs outside the SQLite write lock. A concurrent prune
        # can finish during embedding, so reconcile after publishing vectors.
        with self._lock, self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            live = self._live_ids([ep.id for ep in batch])
            gone = [(ep.id, ep.user_id) for ep in batch if ep.id not in live]
            if gone:
                self._enable_vector_cleanup()
                self.conn.executemany("INSERT OR IGNORE INTO episode_vector_deletions VALUES (?, ?)", gone)
        if gone:
            self._flush_vector_deletions(None)

    def pending_vector_deletions(self, user_id: Optional[str] = None) -> int:
        with self._lock:
            if not self.conn.execute("SELECT 1 FROM sqlite_master WHERE name='episode_vector_deletions'").fetchone():
                return 0
            where = " WHERE user_id=?" if user_id is not None else ""
            params = (user_id,) if user_id is not None else ()
            return self.conn.execute("SELECT COUNT(*) FROM episode_vector_deletions" + where, params).fetchone()[0]

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            count = self.conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
        return {
            "episodes": int(count), "path": self.path, "pending_vector_deletions": self.pending_vector_deletions(),
            # SQLite 与向量库的条数要能对账：写索引失败只留 warning，宿主看不到，
            # 跑久了会退化成纯词法检索。None = 没配索引或索引不报数。
            "indexed": self.indexed_count(),
            "vector_index": type(self.vector_index).__name__ if self.vector_index else None,
        }

    def indexed_count(self) -> Optional[int]:
        """Rows currently in the vector index, or None when there is none."""
        if self.vector_index is None:
            return None
        counter = getattr(self.vector_index, "count", None)
        if not callable(counter):
            return None
        try:
            return int(counter())
        except Exception:
            logger.debug("vector index count failed", exc_info=True)
            return None

    def reindex(self, *, limit: Optional[int] = 2000, user_id: Optional[str] = None) -> Dict[str, int]:
        """Re-upsert episodes that exist in SQLite but not in the vector index.

        This is the repair path for a failed ``upsert`` at write time: that
        failure only logs a warning, so without this a store loses vector
        recall one episode at a time. A bounded repair scans the newest
        episodes. Pass ``limit=None`` to cover the full store in primary-key
        order. Upsert is keyed by episode id.
        """
        if self.vector_index is None:
            return {"checked": 0, "repaired": 0}
        self._flush_vector_deletions(user_id)

        budget = None if limit is None else max(1, int(limit))
        order = "id DESC" if budget is None else "ts DESC, id DESC"
        checked = repaired = 0
        cursor = None
        while budget is None or checked < budget:
            conditions = []
            params: List[Any] = []
            if user_id is not None:
                conditions.append("user_id = ?")
                params.append(user_id)
            if cursor is not None:
                conditions.append("id < ?" if budget is None else "(ts, id) < (?, ?)")
                params.extend(cursor)
            size = REINDEX_BATCH_SIZE if budget is None else min(REINDEX_BATCH_SIZE, budget - checked)
            clause = " WHERE " + " AND ".join(conditions) if conditions else ""
            with self._lock:
                rows = self.conn.execute(
                    "SELECT id, ts FROM episodes" + clause + f" ORDER BY {order} LIMIT ?",
                    (*params, size),
                ).fetchall()
            if not rows:
                break
            checked += len(rows)
            repaired += self._repair_episode_batch([row["id"] for row in rows])
            last = rows[-1]
            cursor = (last["id"],) if budget is None else (last["ts"], last["id"])
            if len(rows) < size:
                break
        return {"checked": checked, "repaired": repaired}

    def _repair_episode_batch(self, ids: List[str]) -> int:
        existing = getattr(self.vector_index, "existing_ids", None)
        indexed = set()
        if callable(existing):
            try:
                indexed = set(existing(ids))
            except Exception:
                logger.warning("vector index lookup failed; re-upserting all", exc_info=True)
        episodes = self.get_many(episode_id for episode_id in ids if episode_id not in indexed)
        if not episodes:
            return 0
        try:
            self._index_episodes(episodes.values())
        except Exception:
            logger.warning("episode vector reindex failed", exc_info=True)
            return 0
        return len(episodes)

    def close(self) -> None:
        with self._lock:
            self.conn.close()
        if self.vector_index is not None:
            try:
                self.vector_index.close()
            except Exception:
                pass
