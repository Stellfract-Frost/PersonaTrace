"""Weekly routine memory and in-turn probe state.

A routine is not a belief and not a one-off intention. It is a recurring local
schedule: action + weekday(s) + local time + interval + optional term/validity.

The engine never sends messages. It returns a ``Probe`` candidate when the host
is already handling a user turn; the host decides whether to ask. Confirmation,
denial, today-only skip and silence are explicit feedback events.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time as dtime, timedelta
from typing import Any, Dict, Iterable, List, Optional, Sequence
from zoneinfo import ZoneInfo

DEFAULT_TZ = "Asia/Shanghai"
ALLOWED_STATUSES = frozenset(
    {"candidate", "confirmed", "trusted", "paused", "dormant", "ended"}
)
ALLOWED_FEEDBACK = frozenset(
    {"asked", "confirmed", "one_off", "denied", "skipped_today", "rescheduled", "unanswered", "ended"}
)
PROBE_WINDOW_MIN = 30
PAUSE_DAYS = 14
DORMANT_DAYS = 30
STALE_CONFIRM_DAYS = 28


def _zone(tz: str) -> ZoneInfo:
    try:
        return ZoneInfo(tz or DEFAULT_TZ)
    except Exception:
        return ZoneInfo(DEFAULT_TZ)


def _as_datetime(value: Any, tz: str) -> datetime:
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, date):
        dt = datetime.combine(value, dtime.min)
    elif isinstance(value, (int, float)):
        dt = datetime.fromtimestamp(float(value), _zone(tz))
    elif value:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    else:
        dt = datetime.now(_zone(tz))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_zone(tz))
    return dt.astimezone(_zone(tz))


def _as_date(value: Any, tz: str) -> Optional[date]:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return _as_datetime(value, tz).date()
    if isinstance(value, date):
        return value
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value), _zone(tz)).date()
    try:
        return _as_datetime(datetime.fromisoformat(str(value)), tz).date()
    except ValueError:
        return None


def _parse_time(value: Any, default: str = "09:00") -> dtime:
    text = str(default if value is None else value).strip()
    hour, minute = text.split(":")[:2]
    return dtime(hour=int(hour), minute=int(minute))


def _norm_weekdays(values: Iterable[Any]) -> tuple[int, ...]:
    out = []
    for value in values or ():
        try:
            day = int(value)
        except (TypeError, ValueError):
            continue
        if 1 <= day <= 7 and day not in out:
            out.append(day)
    return tuple(sorted(out))


def _week_start(day: date) -> date:
    return day - timedelta(days=day.weekday())


def _snapshot(routine: Routine) -> str:
    return json.dumps(asdict(routine), ensure_ascii=False)


def _restore(snapshot: str) -> Routine:
    data = json.loads(snapshot)
    for key in ("weekdays", "exdates", "rdates"):
        data[key] = tuple(data[key])
    return Routine(**data)


@dataclass
class Routine:
    id: str
    user_id: str
    action: str
    local_time: str = "09:00"
    weekdays: tuple[int, ...] = ()
    interval: int = 1
    anchor_date: str = ""
    timezone: str = DEFAULT_TZ
    valid_from: str = ""
    valid_until: str = ""
    exdates: tuple[str, ...] = ()
    rdates: tuple[str, ...] = ()
    status: str = "candidate"
    confidence: float = 0.55
    observations: int = 0
    confirms: int = 0
    denies: int = 0
    unanswered: int = 0
    last_observed_at: float = 0.0
    last_asked_at: float = 0.0
    last_asked_date: str = ""
    last_confirmed_at: float = 0.0
    paused_until: float = 0.0
    dormant_until: float = 0.0
    evidence_episode_ids: List[str] = field(default_factory=list)
    origin: str = "manual"
    allow_probe: bool = True
    sensitivity: str = ""
    note: str = ""
    phase: str = "start"
    window_basis: str = "event_time"
    first_report_date: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "action": self.action,
            "local_time": self.local_time,
            "weekdays": list(self.weekdays),
            "interval": self.interval,
            "anchor_date": self.anchor_date,
            "timezone": self.timezone,
            "valid_from": self.valid_from,
            "valid_until": self.valid_until,
            "exdates": list(self.exdates),
            "rdates": list(self.rdates),
            "status": self.status,
            "confidence": round(self.confidence, 3),
            "observations": self.observations,
            "confirms": self.confirms,
            "denies": self.denies,
            "unanswered": self.unanswered,
            "last_observed_at": self.last_observed_at,
            "last_asked_at": self.last_asked_at,
            "last_asked_date": self.last_asked_date,
            "last_confirmed_at": self.last_confirmed_at,
            "evidence_episode_ids": list(self.evidence_episode_ids),
            "origin": self.origin,
            "allow_probe": self.allow_probe,
            "sensitivity": self.sensitivity,
            "note": self.note,
            "phase": self.phase,
            "window_basis": self.window_basis,
        }


class RoutineStore:
    """SQLite-backed weekly routine and probe state machine."""

    def __init__(self, path: str = ":memory:", default_tz: str = DEFAULT_TZ) -> None:
        self.path = str(path)
        self.tz = default_tz or DEFAULT_TZ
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
                CREATE TABLE IF NOT EXISTS routines (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    local_time TEXT NOT NULL,
                    weekdays TEXT NOT NULL,
                    interval INTEGER NOT NULL DEFAULT 1,
                    anchor_date TEXT NOT NULL,
                    timezone TEXT NOT NULL,
                    valid_from TEXT NOT NULL DEFAULT '',
                    valid_until TEXT NOT NULL DEFAULT '',
                    exdates TEXT NOT NULL DEFAULT '[]',
                    rdates TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL DEFAULT 'candidate',
                    confidence REAL NOT NULL DEFAULT 0.55,
                    observations INTEGER NOT NULL DEFAULT 0,
                    confirms INTEGER NOT NULL DEFAULT 0,
                    denies INTEGER NOT NULL DEFAULT 0,
                    unanswered INTEGER NOT NULL DEFAULT 0,
                    last_observed_at REAL NOT NULL DEFAULT 0,
                    last_asked_at REAL NOT NULL DEFAULT 0,
                    last_asked_date TEXT NOT NULL DEFAULT '',
                    last_confirmed_at REAL NOT NULL DEFAULT 0,
                    paused_until REAL NOT NULL DEFAULT 0,
                    dormant_until REAL NOT NULL DEFAULT 0,
                    evidence_episode_ids TEXT NOT NULL DEFAULT '[]',
                    origin TEXT NOT NULL DEFAULT 'manual',
                    allow_probe INTEGER NOT NULL DEFAULT 1,
                    sensitivity TEXT NOT NULL DEFAULT '',
                    note TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    phase TEXT NOT NULL DEFAULT 'start',
                    window_basis TEXT NOT NULL DEFAULT 'event_time',
                    first_report_date TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS i_routines_user
                    ON routines(user_id, status);
                CREATE INDEX IF NOT EXISTS i_routines_observed_slot
                    ON routines(user_id, timezone, interval, local_time)
                    WHERE origin = 'observed';
                CREATE TABLE IF NOT EXISTS routine_history (
                    seq INTEGER PRIMARY KEY,
                    routine_id TEXT NOT NULL,
                    recorded_at REAL NOT NULL,
                    snapshot TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS i_routine_history
                    ON routine_history(routine_id, recorded_at DESC, seq DESC);
                CREATE TABLE IF NOT EXISTS routine_observed_days (
                    routine_id TEXT NOT NULL,
                    occurrence_date TEXT NOT NULL,
                    PRIMARY KEY (routine_id, occurrence_date)
                );
                CREATE TABLE IF NOT EXISTS routine_observation_receipts (
                    user_id TEXT NOT NULL,
                    episode_id TEXT NOT NULL,
                    observation_key TEXT NOT NULL,
                    routine_id TEXT NOT NULL,
                    PRIMARY KEY (user_id, episode_id, observation_key)
                ) WITHOUT ROWID;
                CREATE TABLE IF NOT EXISTS routine_feedback (
                    seq INTEGER PRIMARY KEY,
                    routine_id TEXT NOT NULL,
                    occurrence_date TEXT NOT NULL,
                    result TEXT NOT NULL,
                    replacement_date TEXT NOT NULL,
                    revises TEXT NOT NULL,
                    recorded_at REAL NOT NULL,
                    before_snapshot TEXT NOT NULL,
                    after_snapshot TEXT NOT NULL,
                    UNIQUE (routine_id, occurrence_date, result, replacement_date, revises)
                );
                CREATE INDEX IF NOT EXISTS i_routine_asked_time ON routine_feedback(recorded_at, routine_id)
                    WHERE result='asked';
                """
            )
            columns = {row["name"] for row in self.conn.execute("PRAGMA table_info(routines)")}
            defaults = {"phase": "start", "window_basis": "event_time", "first_report_date": ""}
            if defaults.keys() - columns:
                # Recheck under the write lock if two hosts open an older store together.
                self.conn.execute("BEGIN IMMEDIATE")
                columns = {row["name"] for row in self.conn.execute("PRAGMA table_info(routines)")}
                for name, default in defaults.items():
                    if name not in columns:
                        self.conn.execute(f"ALTER TABLE routines ADD COLUMN {name} TEXT NOT NULL DEFAULT '{default}'")
            self.conn.commit()
        except Exception:
            self.conn.close()
            raise

    @staticmethod
    def _routine_id(user_id: str, action: str, local_time: str, weekdays: Sequence[int], interval: int) -> str:
        seed = f"{user_id}:{action.strip().lower()}:{local_time}:{','.join(str(x) for x in weekdays)}:{interval}"
        return str(uuid.uuid5(uuid.NAMESPACE_URL, seed))

    def _resolve_id(self, user_id: str, action: str, local_time: str, days: Sequence[int], interval: int,
                    phase: str = "start") -> str:
        if phase == "end":
            seed = json.dumps(["routine-end", user_id, action.lower(), local_time, list(days), interval])
            return str(uuid.uuid5(uuid.NAMESPACE_URL, seed))
        if phase != "start":
            raise ValueError("phase must be start or end")
        legacy_id = self._routine_id(user_id, action, local_time, days, interval)
        if ":" not in user_id and ":" not in action:
            return legacy_id
        legacy = self.get(legacy_id)
        if legacy and legacy.user_id == user_id and legacy.action.lower() == action.lower():
            return legacy_id
        seed = json.dumps(["routine", user_id, action.lower(), local_time, list(days), interval])
        return str(uuid.uuid5(uuid.NAMESPACE_URL, seed))

    @staticmethod
    def _from_row(row: sqlite3.Row) -> Routine:
        return Routine(
            id=row["id"], user_id=row["user_id"], action=row["action"],
            local_time=row["local_time"],
            weekdays=tuple(int(x) for x in json.loads(row["weekdays"] or "[]")),
            interval=int(row["interval"]), anchor_date=row["anchor_date"],
            timezone=row["timezone"], valid_from=row["valid_from"],
            valid_until=row["valid_until"],
            exdates=tuple(json.loads(row["exdates"] or "[]")),
            rdates=tuple(json.loads(row["rdates"] or "[]")),
            status=row["status"], confidence=float(row["confidence"]),
            observations=int(row["observations"]), confirms=int(row["confirms"]),
            denies=int(row["denies"]), unanswered=int(row["unanswered"]),
            last_observed_at=float(row["last_observed_at"]),
            last_asked_at=float(row["last_asked_at"]),
            last_asked_date=row["last_asked_date"],
            last_confirmed_at=float(row["last_confirmed_at"]),
            paused_until=float(row["paused_until"]),
            dormant_until=float(row["dormant_until"]),
            evidence_episode_ids=json.loads(row["evidence_episode_ids"] or "[]"),
            origin=row["origin"], allow_probe=bool(row["allow_probe"]),
            sensitivity=row["sensitivity"], note=row["note"],
            phase=row["phase"], window_basis=row["window_basis"], first_report_date=row["first_report_date"],
        )

    @contextmanager
    def _write(self):
        with self._lock, self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            yield

    def _save(self, routine: Routine, now: float) -> Routine:
        previous = self.conn.execute("SELECT * FROM routines WHERE id=?", (routine.id,)).fetchone()
        if previous:
            # This cumulative snapshot includes all earlier writes. An older
            # report arriving late must not publish later facts into the past.
            now = max(now, previous["updated_at"])
        if previous is not None and not self.conn.execute(
            "SELECT 1 FROM routine_history WHERE routine_id=? LIMIT 1", (routine.id,),
        ).fetchone():
            self.conn.execute(
                "INSERT INTO routine_history(routine_id, recorded_at, snapshot) VALUES (?, ?, ?)",
                (routine.id, previous["created_at"], _snapshot(self._from_row(previous))),
            )
        self.conn.execute(
            """INSERT OR REPLACE INTO routines
            (id, user_id, action, local_time, weekdays, interval, anchor_date,
             timezone, valid_from, valid_until, exdates, rdates, status,
             confidence, observations, confirms, denies, unanswered,
             last_observed_at, last_asked_at, last_asked_date,
             last_confirmed_at, paused_until, dormant_until,
             evidence_episode_ids, origin, allow_probe, sensitivity, note,
             created_at, updated_at, phase, window_basis, first_report_date)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                routine.id, routine.user_id, routine.action, routine.local_time,
                json.dumps(list(routine.weekdays)), routine.interval,
                routine.anchor_date, routine.timezone, routine.valid_from,
                routine.valid_until, json.dumps(list(routine.exdates)),
                json.dumps(list(routine.rdates)), routine.status,
                routine.confidence, routine.observations, routine.confirms,
                routine.denies, routine.unanswered, routine.last_observed_at,
                routine.last_asked_at, routine.last_asked_date,
                routine.last_confirmed_at, routine.paused_until,
                routine.dormant_until,
                json.dumps(list(routine.evidence_episode_ids), ensure_ascii=False),
                routine.origin, int(routine.allow_probe), routine.sensitivity,
                routine.note, previous["created_at"] if previous else now, now, routine.phase, routine.window_basis,
                routine.first_report_date,
            ),
        )
        self.conn.execute(
            "INSERT INTO routine_history(routine_id, recorded_at, snapshot) VALUES (?, ?, ?)",
            (routine.id, now, _snapshot(routine)),
        )
        return routine

    def _observed_slot(self, user_id: str, action: str, clock: dtime, days: tuple[int, ...],
                       interval: int, timezone: str, day: date, event_phase: str = "start") -> tuple[str, Optional[Routine]]:
        local_time = clock.strftime("%H:%M")
        rid = self._resolve_id(user_id, action, local_time, days, interval, event_phase)
        phase = (_week_start(day).toordinal() // 7) % interval

        def same_slot(routine: Routine) -> bool:
            anchor = date.fromisoformat(routine.anchor_date)
            return routine.timezone == timezone and (_week_start(anchor).toordinal() // 7) % interval == phase

        exact = self.get(rid)
        if exact:
            if same_slot(exact):
                return rid, exact
            # Another timezone or the opposite week of a fortnight can have
            # the same weekday/time. Keep both observations independent.
            rid = str(uuid.uuid5(uuid.NAMESPACE_URL, json.dumps([rid, timezone, phase])))
            exact = self.get(rid)
            if exact:
                return rid, exact
        # Both label() and observe() have always stored times as HH:MM.
        minute = clock.hour * 60 + clock.minute
        first = dtime(*divmod(max(0, minute - PROBE_WINDOW_MIN), 60)).strftime("%H:%M")
        last = dtime(*divmod(min(1439, minute + PROBE_WINDOW_MIN), 60)).strftime("%H:%M")
        rows = self.conn.execute(
            """SELECT id, action FROM routines
               WHERE user_id=? AND timezone=? AND interval=? AND origin='observed'
                 AND local_time BETWEEN ? AND ? AND phase=?""",
            (user_id, timezone, interval, first, last, event_phase),
        )
        nearby = []
        action_key = action.lower()
        for row in rows:
            # SQLite's lower() only handles ASCII by default.
            if row["action"].lower() != action_key:
                continue
            other = self.get(row["id"])
            if other is None or other.weekdays != days or not same_slot(other):
                continue
            centre = _parse_time(other.local_time)
            distance = abs(centre.hour * 60 + centre.minute - minute)
            nearby.append((distance, other))
        nearby.sort(key=lambda item: item[0])
        if nearby and (len(nearby) == 1 or nearby[0][0] < nearby[1][0]):
            return nearby[0][1].id, nearby[0][1]
        return rid, None

    def label(
        self,
        user_id: str,
        action: str,
        *,
        time: str = "09:00",
        phase: str = "start",
        weekdays: Iterable[int] = (),
        interval: int = 1,
        anchor_date: Any = None,
        timezone: str = DEFAULT_TZ,
        valid_from: Any = None,
        valid_until: Any = None,
        exdates: Iterable[Any] = (),
        rdates: Iterable[Any] = (),
        status: str = "candidate",
        confidence: float = 0.55,
        episode_id: Optional[str] = None,
        allow_probe: bool = True,
        sensitivity: str = "",
        note: str = "",
        now: Any = None,
    ) -> Optional[Routine]:
        user_id = (user_id or "").strip()
        action = (action or "").strip()
        if not user_id or not action:
            return None
        # ``now`` 之前只用来算默认 anchor_date，确认时间戳仍取墙钟：把一条
        # 锚定在过去、且已经是 confirmed 的作息导进来时，它会被盖成"刚刚确认"，
        # 于是 28 天的 stale 窗口从导入那天重新起算，probe 该问的时候不问。
        now = _as_datetime(now, timezone)
        day = _as_date(anchor_date, timezone) or now.date()
        local_time = _parse_time(time).strftime("%H:%M")
        days = _norm_weekdays(weekdays or (day.isoweekday(),))
        if not days:
            return None
        interval = 2 if int(interval) == 2 else 1
        status = status if status in ALLOWED_STATUSES else "candidate"
        with self._write():
            rid = self._resolve_id(user_id, action, local_time, days, interval, phase)
            existing = self.get(rid)
            now_ts = now.timestamp()
            if existing is None:
                routine = Routine(
                    id=rid, user_id=user_id, action=action, local_time=local_time,
                    weekdays=days, interval=interval, anchor_date=day.isoformat(),
                    timezone=timezone,
                    valid_from=_as_date(valid_from, timezone).isoformat() if _as_date(valid_from, timezone) else "",
                    valid_until=_as_date(valid_until, timezone).isoformat() if _as_date(valid_until, timezone) else "",
                    exdates=tuple(sorted({d.isoformat() for d in (_as_date(x, timezone) for x in exdates) if d})),
                    rdates=tuple(sorted({d.isoformat() for d in (_as_date(x, timezone) for x in rdates) if d})),
                    status=status, confidence=max(0.0, min(1.0, float(confidence))),
                    observations=0,
                    last_confirmed_at=now_ts if status in {"confirmed", "trusted"} else 0.0,
                    evidence_episode_ids=[episode_id] if episode_id else [],
                    origin="manual", allow_probe=allow_probe, phase=phase,
                    sensitivity=sensitivity, note=note,
                )
                return self._save(routine, now_ts)
            existing.weekdays = days
            existing.interval = interval
            existing.anchor_date = day.isoformat()
            existing.timezone = timezone
            existing.valid_from = _as_date(valid_from, timezone).isoformat() if _as_date(valid_from, timezone) else existing.valid_from
            existing.valid_until = _as_date(valid_until, timezone).isoformat() if _as_date(valid_until, timezone) else existing.valid_until
            existing.exdates = tuple(sorted(set(existing.exdates) | {
                d.isoformat() for d in (_as_date(x, timezone) for x in exdates) if d
            }))
            existing.rdates = tuple(sorted(set(existing.rdates) | {
                d.isoformat() for d in (_as_date(x, timezone) for x in rdates) if d
            }))
            existing.status = status
            existing.origin = "manual"
            existing.window_basis = "event_time"
            existing.confidence = max(0.0, min(1.0, float(confidence)))
            existing.allow_probe = allow_probe
            existing.sensitivity = sensitivity or existing.sensitivity
            existing.note = note or existing.note
            if episode_id and episode_id not in existing.evidence_episode_ids:
                existing.evidence_episode_ids.append(episode_id)
            if status in {"confirmed", "trusted"}:
                existing.last_confirmed_at = now_ts
            return self._save(existing, now_ts)

    def observe(
        self,
        user_id: str,
        action: str,
        *,
        occurred_at: Any = None,
        source_ts: Optional[float] = None,
        occurrence_date: Any = None,
        time: Optional[str] = None,
        phase: str = "start",
        window_basis: str = "event_time",
        weekdays: Optional[Iterable[int]] = None,
        interval: int = 1,
        timezone: str = DEFAULT_TZ,
        episode_id: Optional[str] = None,
        confidence: float = 0.55,
    ) -> Optional[Routine]:
        """Record one observation. A single observation is only a candidate."""
        action = (action or "").strip()
        user_id = (user_id or "").strip()
        if not user_id or not action:
            return None
        dt = _as_datetime(occurred_at, timezone)
        report = dt if source_ts is None else _as_datetime(source_ts, timezone)
        if window_basis not in {"event_time", "report_time"}:
            raise ValueError("Unknown routine window basis")
        if window_basis == "report_time":
            if source_ts is None or not episode_id or occurrence_date is not None or time is not None:
                raise ValueError("A report-time window uses only its source episode's timestamp")
        day = report.date() if occurrence_date is None else _as_date(occurrence_date, timezone)
        if day is None:
            raise ValueError("occurrence_date must be a valid date")
        if day > report.date():
            raise ValueError("An observed activity cannot have a future occurrence_date")
        if time is None:
            if occurrence_date is not None or (isinstance(occurred_at, date) and not isinstance(occurred_at, datetime)):
                return None  # A date-only report supplies no time window.
            if isinstance(occurred_at, str) and len(occurred_at.strip()) <= 10:
                return None
            clock = report.time().replace(second=0, microsecond=0)
        else:
            clock = _parse_time(time)
        zone = _zone(timezone)
        local_start = datetime.combine(day, clock, tzinfo=zone)
        observed_at = report.timestamp() if window_basis == "report_time" else local_start.timestamp()
        if window_basis == "event_time" and datetime.fromtimestamp(observed_at, zone) != local_start:
            raise ValueError("The reported local start time does not exist in this timezone")
        if source_ts is not None and observed_at > source_ts:
            raise ValueError("The observed activity cannot start after its source turn")
        days = _norm_weekdays(weekdays or (day.isoweekday(),))
        if not days:
            return None
        interval = 2 if int(interval) == 2 else 1
        # A later, closer slot must not receive the same observation on retry.
        if (source_ts is not None or occurrence_date is not None) and day.isoweekday() not in days:
            raise ValueError("The observed weekday must be included in the supplied calendar")
        # One episode can describe multiple activities and local times.
        receipt = None
        if episode_id:
            parts = [action.lower(), timezone, day.isoformat(), clock.strftime("%H:%M"), days, interval]
            if phase != "start" or window_basis != "event_time":
                parts.extend([phase, window_basis])
            key = json.dumps(parts)
            receipt = (user_id, episode_id, key)
        with self._write():
            if receipt:
                saved = self.conn.execute(
                    """SELECT r.* FROM routine_observation_receipts d JOIN routines r
                       ON r.id=d.routine_id AND r.user_id=d.user_id
                       WHERE d.user_id=? AND d.episode_id=? AND d.observation_key=?""", receipt,
                ).fetchone()
                if saved:
                    return self._from_row(saved)
            rid, routine = self._observed_slot(user_id, action, clock, days, interval, timezone, day, phase)
            linked = routine is not None and episode_id in routine.evidence_episode_ids
            if receipt:
                # Older rows linked a whole turn without recording which date
                # it supported. Preserve their count on the first replay.
                legacy_link = linked and not self.conn.execute(
                    """SELECT 1 FROM routine_observation_receipts
                       WHERE user_id=? AND episode_id=? AND routine_id=? LIMIT 1""",
                    (user_id, episode_id, rid),
                ).fetchone()
                self.conn.execute(
                    """INSERT INTO routine_observation_receipts(user_id, episode_id, observation_key, routine_id)
                       VALUES (?, ?, ?, ?)""", (*receipt, rid),
                )
                if legacy_link:
                    return routine
            # 用这次观察发生的时间，而不是墙钟：回放历史时"暂停是否已到期"
            # 必须按当时判断，否则同一段历史重跑会得到不同结果。
            now = dt.timestamp()
            if routine and routine.origin == "observed" and routine.observations:
                # Old databases can attest the anchor day. Other historical
                # occurrence dates cannot be reconstructed from their counts.
                self.conn.execute("INSERT OR IGNORE INTO routine_observed_days VALUES (?, ?)", (rid, routine.anchor_date))
            new_day = self.conn.execute(
                "INSERT OR IGNORE INTO routine_observed_days VALUES (?, ?)", (rid, day.isoformat()),
            ).rowcount
            if routine is None:
                routine = Routine(
                    id=rid, user_id=user_id, action=action, local_time=clock.strftime("%H:%M"),
                    weekdays=days, interval=interval,
                    anchor_date=day.isoformat(), timezone=timezone,
                    status="candidate", confidence=max(0.0, min(0.9, float(confidence))),
                    observations=1, last_observed_at=observed_at,
                    evidence_episode_ids=[episode_id] if episode_id else [],
                    origin="observed", phase=phase, window_basis=window_basis, first_report_date=report.date().isoformat(),
                )
                return self._save(routine, now)
            if not new_day and (not episode_id or linked):
                return routine
            routine.observations += new_day
            routine.last_observed_at = max(routine.last_observed_at, observed_at)
            if (routine.status in {"paused", "dormant"} and new_day and observed_at > routine.last_asked_at
                    and now >= max(routine.paused_until, routine.dormant_until)):
                routine.status = "candidate"
                routine.unanswered = 0
                routine.paused_until = routine.dormant_until = 0.0
            if routine.status == "candidate" and new_day:
                routine.confidence = min(0.9, routine.confidence + 0.08)
            if episode_id and episode_id not in routine.evidence_episode_ids:
                routine.evidence_episode_ids.append(episode_id)
            return self._save(routine, now)

    def get(self, routine_id: str) -> Optional[Routine]:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM routines WHERE id = ?", (routine_id,)
            ).fetchone()
        return self._from_row(row) if row else None

    def list(self, user_id: str, statuses: Optional[Iterable[str]] = None) -> List[Routine]:
        sql = "SELECT * FROM routines WHERE user_id = ?"
        params: List[Any] = [user_id]
        allowed = tuple(statuses or ())
        if allowed:
            sql += " AND status IN (" + ",".join("?" for _ in allowed) + ")"
            params.extend(allowed)
        sql += " ORDER BY local_time, action"
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
        return [self._from_row(row) for row in rows]

    def _list_at(self, user_id: str, now: float) -> List[Routine]:
        with self._lock:
            rows = self.conn.execute(
                """SELECT r.*, (
                    SELECT snapshot FROM routine_history h
                    WHERE h.routine_id=r.id AND h.recorded_at<=?
                    ORDER BY h.recorded_at DESC, h.seq DESC LIMIT 1
                ) AS snapshot FROM routines r
                WHERE r.user_id=? AND r.created_at<=?
                ORDER BY r.local_time, r.action, r.id""",
                (now, user_id, now),
            ).fetchall()
        return [_restore(row["snapshot"]) if row["snapshot"] else self._from_row(row) for row in rows]

    def _confirmed_days(self, routine_id: str, as_of: float) -> int:
        with self._lock:
            row = self.conn.execute(
                """SELECT COUNT(*) AS days FROM routine_feedback f
                   WHERE f.routine_id=? AND f.recorded_at<=? AND f.result='confirmed'
                     AND NOT EXISTS (
                         SELECT 1 FROM routine_feedback newer
                         WHERE newer.routine_id=f.routine_id AND newer.occurrence_date=f.occurrence_date
                           AND newer.seq>f.seq AND newer.recorded_at<=?
                     )""",
                (routine_id, as_of, as_of),
            ).fetchone()
        return int(row["days"])

    def _matches(self, routine: Routine, day: date) -> bool:
        if day.isoformat() in routine.exdates:
            return False
        if routine.valid_from and day.isoformat() < routine.valid_from:
            return False
        if routine.valid_until and day.isoformat() > routine.valid_until:
            return False
        if day.isoformat() in routine.rdates:
            return True
        if day.isoweekday() not in routine.weekdays:
            return False
        if routine.interval == 2:
            anchor = _as_date(routine.anchor_date, routine.timezone)
            if anchor is None:
                return False
            weeks = (_week_start(day) - _week_start(anchor)).days // 7
            if weeks % 2 != 0:
                return False
        return True

    def next_occurrence(self, routine: Routine, after: Any = None) -> Optional[datetime]:
        now = _as_datetime(after, routine.timezone)
        start = now.date()
        for offset in range(0, 370):
            day = start + timedelta(days=offset)
            candidate = self._start_on(routine, day)
            if candidate is not None and candidate.timestamp() >= now.timestamp():
                return candidate
        return None

    def _occurrence_key(self, routine: Routine, day: date) -> str:
        return f"{routine.id}@{day.isoformat()}"

    def _start_on(self, routine: Routine, day: date) -> Optional[datetime]:
        if not self._matches(routine, day):
            return None
        zone = _zone(routine.timezone)
        start = datetime.combine(day, _parse_time(routine.local_time), tzinfo=zone)
        if datetime.fromtimestamp(start.timestamp(), zone) != start:
            return None  # The local time is skipped by a daylight-saving transition.
        return start

    def _in_window(self, routine: Routine, now: datetime, window_min: int) -> Optional[datetime]:
        local_day = now.astimezone(_zone(routine.timezone)).date()
        matches = []
        for offset in (-1, 0, 1):
            start = self._start_on(routine, local_day + timedelta(days=offset))
            if start is not None and abs(now.timestamp() - start.timestamp()) <= window_min * 60:
                matches.append(start)
        return min(matches, key=lambda start: abs(now.timestamp() - start.timestamp()), default=None)

    def context(
        self,
        user_id: str,
        *,
        now: Any = None,
        limit: int = 2,
        skip_occurrences: Iterable[str] = (),
    ) -> List[Dict[str, Any]]:
        """Return applicable schedules with provenance for the host's reply."""
        now_dt = _as_datetime(now, self.tz)
        skipped = set(skip_occurrences)
        matches = []
        for routine in self._list_at(user_id, now_dt.timestamp()):
            if routine.sensitivity or routine.status not in {"confirmed", "trusted"}:
                continue
            start = self._in_window(routine, now_dt, PROBE_WINDOW_MIN)
            if start is None:
                continue
            occurrence_id = self._occurrence_key(routine, start.date())
            if occurrence_id in skipped:
                continue
            delta = abs(now_dt.timestamp() - start.timestamp())
            matches.append((routine.origin != "manual", delta, -routine.confidence, routine.id, {
                "routine_id": routine.id,
                "occurrence_id": occurrence_id,
                "action": routine.action,
                "status": routine.status,
                "source": routine.origin,
                "applicability": "possible",
                "phase": routine.phase,
                "window_basis": routine.window_basis,
                "window_at": start.isoformat(),
                **({"starts_at": start.isoformat()} if routine.phase == "start" and routine.window_basis == "event_time" else {}),
                "timezone": routine.timezone,
                "window_minutes": PROBE_WINDOW_MIN,
                "confirmed_days": self._confirmed_days(routine.id, now_dt.timestamp()),
                "last_evidence_at": max(routine.last_confirmed_at, routine.last_observed_at) or None,
                "evidence_episode_ids": list(routine.evidence_episode_ids),
            }))
        matches.sort(key=lambda match: match[:4])
        return [item[-1] for item in matches[:max(0, limit)]]

    def probe(
        self,
        user_id: str,
        *,
        now: Any = None,
        window_min: int = PROBE_WINDOW_MIN,
        limit: int = 3,
        skip_occurrences: Iterable[str] = (),
    ) -> List[Dict[str, Any]]:
        """Return in-turn probe candidates; never sends or marks asked."""
        now_dt = _as_datetime(now, self.tz)
        skipped = set(skip_occurrences)
        out = []
        if self._recent_question(user_id, now_dt.timestamp()):
            return out
        for routine in self._list_at(user_id, now_dt.timestamp()):
            offer = self._probe_offer(routine, now_dt, window_min)
            if offer and offer["probe_id"] not in skipped:
                out.append(offer)
        out.sort(key=lambda offer: (-offer["probe_weight"], offer["distance_minutes"]))
        return out[:max(0, int(limit))]

    def _recent_question(self, user_id: str, now: float) -> bool:
        with self._lock:
            return self.conn.execute(
                """SELECT 1 FROM routine_feedback f JOIN routines r ON r.id=f.routine_id
                   WHERE f.result='asked' AND f.recorded_at>? AND f.recorded_at<=? AND r.user_id=? LIMIT 1""",
                (now - PROBE_WINDOW_MIN * 60, now, user_id),
            ).fetchone() is not None

    def _probe_offer(self, routine: Routine, now: datetime, window_min: int) -> Optional[dict]:
        if routine.sensitivity or not routine.allow_probe or routine.status not in {"candidate", "confirmed"}:
            return None
        now_ts = now.timestamp()
        weight = routine.confidence
        if routine.origin == "observed" and routine.status == "candidate":
            age = max(0.0, (now_ts - routine.last_observed_at) / 86400)
            if age > STALE_CONFIRM_DAYS or now_ts < routine.paused_until:
                return None
            weight *= 0.5 ** (age / STALE_CONFIRM_DAYS)
        start = self._in_window(routine, now, window_min)
        if start is None:
            return None
        day = start.date().isoformat()
        if routine.last_asked_date == day:
            return None
        if routine.origin == "observed" and day <= (routine.first_report_date or routine.anchor_date):
            return None
        if routine.status == "confirmed":
            if routine.last_confirmed_at > 0 and now_ts - routine.last_confirmed_at <= STALE_CONFIRM_DAYS * 86400:
                return None
            style = "check"
        elif (routine.origin == "observed" and routine.observations >= 2 and
              _as_datetime(routine.last_observed_at, routine.timezone).date() == start.date()):
            # The user already supplied today's activity. Only its recurrence is open.
            style = "pattern"
        else:
            style = "open" if routine.confidence < 0.65 else "direct"
        return {
            "probe_id": self._occurrence_key(routine, start.date()), "routine_id": routine.id,
            "action": routine.action, "phase": routine.phase, "window_basis": routine.window_basis,
            "window": routine.local_time, "status": routine.status,
            "distance_minutes": round(abs(now_ts - start.timestamp()) / 60, 2),
            "confidence": round(routine.confidence, 3), "probe_weight": round(weight, 3),
            "weekdays": list(routine.weekdays), "interval": routine.interval,
            "ask_style": style, "suggested_questions": self._questions(routine, style),
            "reason": "matching local weekday and time window",
        }

    @staticmethod
    def _questions(routine: Routine, style: str) -> List[str]:
        action = routine.action
        chinese = bool(re.search(r"[\u4e00-\u9fff]", action))
        if style == "pattern":
            if chinese:
                days = {(1,2,3,4,5): "周一到周五", (6,7): "周末", (1,2,3,4,5,6,7): "每天"}.get(routine.weekdays)
                days = days or "、".join("周" + "一二三四五六日"[n-1] for n in routine.weekdays)
                cadence = "隔周的" if routine.interval == 2 else ""
                verb = "结束" if routine.phase == "end" else "开始"
                return [f"{cadence}{days}通常都是这个点{verb}{action}吗？"]
            verb = "finish" if routine.phase == "end" else "start"
            days = ", ".join(("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")[i-1] for i in routine.weekdays)
            cadence = " every other week" if routine.interval == 2 else ""
            return [f"Do you usually {verb} {action} around this time on {days}{cadence}?"]
        if routine.phase == "end":
            return [f"你刚结束{action}吗？"] if chinese else [f"Did you just finish {action}?"]
        if routine.origin == "observed" and style == "open":
            return [f"今天也是这个点开始{action}吗？"] if chinese else [f"Are you starting {action} around now today?"]
        if chinese:
            if style == "open":
                return ["你现在在做什么？", f"你是不是要去{action}？"]
            if style == "check":
                return [f"今天还有{action}吗？"]
            return [f"你是不是要去{action}？", f"今天还有{action}吗？"]
        if style == "open":
            return [
                "What are you up to right now?",
                f"Are you about to {action}?",
            ]
        if style == "check":
            return [f"Is today still a {action} day?"]
        return [
            f"Are you about to {action}?",
            f"Is today still a {action} day?",
        ]

    def feedback(
        self,
        probe_id: str,
        result: str,
        *,
        now: Any = None,
        note: str = "",
        user_id: Optional[str] = None,
        replacement_date: str = "",
        revises: str = "",
    ) -> Optional[Routine]:
        if result not in ALLOWED_FEEDBACK or "@" not in probe_id:
            return None
        routine_id, day_text = probe_id.split("@", 1)
        try:
            day = date.fromisoformat(day_text)
            replacement = date.fromisoformat(replacement_date) if replacement_date else None
        except ValueError:
            return None
        if (result == "rescheduled") != (replacement is not None) or replacement == day:
            return None
        day_text = day.isoformat()
        replacement_text = replacement.isoformat() if replacement else ""
        with self._write():
            routine = self.get(routine_id)
            if routine is None or (user_id is not None and routine.user_id != user_id):
                return None
            now_ts = _as_datetime(now, routine.timezone).timestamp()
            prior = self.conn.execute(
                """SELECT * FROM routine_feedback WHERE routine_id=? AND occurrence_date=?
                   ORDER BY seq DESC LIMIT 1""",
                (routine_id, day_text),
            ).fetchone()
            receipt = self.conn.execute(
                """SELECT after_snapshot FROM routine_feedback
                   WHERE routine_id=? AND occurrence_date=? AND result=? AND replacement_date=? AND revises=?""",
                (routine_id, day_text, result, replacement_text, revises),
            ).fetchone()
            if receipt:
                return _restore(receipt["after_snapshot"])
            if prior and now_ts < prior["recorded_at"]:
                raise ValueError("Feedback cannot precede the question or feedback it follows")
            if prior and not (prior["result"] == "asked" and not revises):
                if not revises or prior["result"] != revises or _restore(prior["after_snapshot"]) != routine:
                    raise ValueError("Feedback revision must name the last result and precede other schedule changes")
                routine = _restore(prior["before_snapshot"])
            elif revises:
                raise ValueError("No feedback exists for this occurrence")
            if routine.status == "ended" or self._start_on(routine, day) is None:
                return None
            local_now = _as_datetime(now_ts, routine.timezone)
            if result in {"confirmed", "one_off", "denied", "unanswered"} and day > local_now.date():
                window = self._in_window(routine, local_now, PROBE_WINDOW_MIN)
                if window is None or window.date() != day:
                    return None
            if result == "asked":
                offer = self._probe_offer(routine, local_now, PROBE_WINDOW_MIN)
                if not offer or offer["probe_id"] != probe_id:
                    return None
            if result == "unanswered" and (routine.sensitivity or not routine.allow_probe or routine.status == "trusted"):
                return None
            if replacement and (
                replacement_text in routine.exdates
                or (routine.valid_from and replacement_text < routine.valid_from)
                or (routine.valid_until and replacement_text > routine.valid_until)
            ):
                raise ValueError("The replacement date must be available within the schedule's validity")
            before = _snapshot(routine)
            self._apply_feedback(routine, day_text, result, now_ts, note, replacement_text)
            self._save(routine, now_ts)
            self.conn.execute(
                """INSERT INTO routine_feedback
                   (routine_id, occurrence_date, result, replacement_date, revises, recorded_at,
                    before_snapshot, after_snapshot)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (routine_id, day_text, result, replacement_text, revises, now_ts, before, _snapshot(routine)),
            )
            return routine

    @staticmethod
    def _apply_feedback(
        routine: Routine, day_text: str, result: str, now: float, note: str, replacement: str,
    ) -> None:
        if result in {"asked", "confirmed", "one_off", "denied", "unanswered"} and day_text >= routine.last_asked_date:
            routine.last_asked_at = max(now, routine.last_asked_at)
            routine.last_asked_date = day_text
        if result == "asked" and routine.origin == "observed" and routine.status == "candidate":
            routine.paused_until = now + PAUSE_DAYS * 86400
        elif result == "confirmed":
            routine.confirms += 1
            routine.unanswered = 0
            routine.status = "trusted" if routine.confirms >= 2 else "confirmed"
            routine.confidence = min(0.99, routine.confidence + 0.15)
            routine.last_confirmed_at = now
            routine.paused_until = 0.0
        elif result == "denied":
            routine.denies += 1
            routine.status = "paused"
            routine.confidence = max(0.05, routine.confidence * 0.5)
            routine.paused_until = now + PAUSE_DAYS * 86400
        elif result == "one_off":
            if routine.status == "candidate":
                routine.status = "dormant"
                routine.dormant_until = now
                routine.paused_until = 0.0
            elif routine.status in {"confirmed", "trusted"}:
                routine.exdates = tuple(sorted({*routine.exdates, day_text}))
        elif result in {"skipped_today", "rescheduled"}:
            if routine.status == "candidate":
                routine.paused_until = 0.0
            routine.exdates = tuple(sorted({*routine.exdates, day_text}))
            if replacement:
                routine.rdates = tuple(sorted({*routine.rdates, replacement}))
        elif result == "unanswered":
            routine.unanswered += 1
            if routine.origin == "observed" and routine.status == "candidate":
                routine.paused_until = now + PAUSE_DAYS * 86400
            # Silence never promotes a candidate and never erases a confirmed
            # routine. Only an unconfirmed candidate can go dormant.
            if routine.status not in {"confirmed", "trusted"} and routine.unanswered >= 2:
                routine.status = "dormant"
                routine.dormant_until = now + DORMANT_DAYS * 86400
        elif result == "ended":
            routine.status = "ended"
        if note:
            routine.note = note

    def purge(self, user_id: Optional[str] = None) -> int:
        sql = "DELETE FROM routines"
        params: List[Any] = []
        if user_id is not None:
            sql += " WHERE user_id = ?"
            params.append(user_id)
        where = " WHERE user_id=?" if user_id is not None else ""
        with self._write():
            self.conn.execute("DELETE FROM routine_observation_receipts" + where, params)
            for table in ("routine_history", "routine_feedback", "routine_observed_days"):
                self.conn.execute(
                    f"DELETE FROM {table} WHERE routine_id IN (SELECT id FROM routines{where})", params,
                )
            cur = self.conn.execute(sql, params)
        return cur.rowcount

    def close(self) -> None:
        with self._lock:
            self.conn.close()
