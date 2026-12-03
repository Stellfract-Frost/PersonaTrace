"""PersonaTrace MCP server —— 零依赖 stdio 实现（newline-delimited JSON-RPC 2.0）。

为什么自己实现而不依赖官方 SDK：
1. 插件契约第一条是「零配置可跑」——多一个必须安装的包，就多一道墙；
2. 整个协议本机要用到的只有 initialize / tools/list / tools/call / ping 四个方法，
   加起来不到 200 行，比引一个 SDK 更容易审。

对外工具（宿主模型按需调用）：
  memory_state     → 此刻（或某个历史时刻）它认为你是什么状态
  memory_recall    → 按查询取用：约束与身份强制入选，其余按相关度×保持率排序
  memory_observe   → 写入一条观察（证据 + 结论），幂等
  memory_correct   → 失效一条结论（不删除，保留历史）
  memory_predict   → 根据行为序列预测下一步动作
  memory_remember  → 写入已抽取的 beliefs / intentions（不调用 LLM）
  memory_context   → 结构化读取：pinned / dated / related / cross / 短期任务
  memory_agenda    → 只读短期任务议程
  memory_turn      → 只存一轮原始对话，返回 episode_id
  memory_episodes  → 按时间、字面和可选向量索引回溯原始 turn
  memory_calculate → 对选定的同单位十进制数求和或求差
  memory_routine_probe    → 只读 weekly routine 的 in-turn probe 候选
  memory_routine_feedback → confirmed / denied / skipped_today / unanswered / ended
  memory_routine_label    → 显式标注 weekly routine（无动作词表）
  memory_routine_observe  → 根据原话和活动发生时间写入待确认的节律观察
  memory_prune            → 显式清理旧原始 turn（保留期；不碰 belief）

协议层仍然零依赖；merged 工具按需加载 Pydantic + SQLite。

契约硬化（插件第三条「失败不拖垮宿主」）：
  - 所有工具调用带超时，超时返回 isError 内容而不是抛异常；
  - 任何内部异常都转成工具结果里的错误文本，宿主只会看到"这条记忆没取到"，对话不受影响。

启动：personatrace-mcp / python -m personatrace.mcp_server
"""

from __future__ import annotations

import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
import traceback
from contextlib import redirect_stdout
from datetime import datetime
from typing import Any, Callable, Dict, Optional

try:  # 作为包导入：pip install 之后 / python -m personatrace.mcp_server
    from .config import EPISODE_MODEL_ENV, episode_index_from_env
    from .memory_v2 import DEFAULT_DB_PATH, MemoryV2, normalize_expand
except ImportError:  # 直接以脚本方式运行：python personatrace/mcp_server.py
    from config import EPISODE_MODEL_ENV, episode_index_from_env
    from memory_v2 import DEFAULT_DB_PATH, MemoryV2, normalize_expand  # type: ignore[no-redef]

PROTOCOL_VERSION = "2024-11-05"
SUPPORTED_PROTOCOL_VERSIONS = frozenset({PROTOCOL_VERSION})
SERVER_INFO = {"name": "personatrace-memory", "version": "2.1.2"}
logger = logging.getLogger(__name__)
DEFAULT_TIMEOUT = 8.0
TIMEOUT_ENV = "PERSONA_MCP_TIMEOUT"
# 只有可能碰远程依赖的工具才需要更长预算：``memory_context`` 和
# ``memory_episodes`` 在宿主注入 embed_fn / reranker / 向量索引时会发起网络
# 调用。其余工具是纯本地 SQLite，给定长预算只会让真卡住时更难被发现。
TOOL_TIMEOUTS: Dict[str, float] = {
    "memory_context": 30.0,
    "memory_episodes": 30.0,
    # 破坏性操作更怕被半路杀掉：批量删除几千条 turn 可能超过 8s，超时中断会
    # 留下"删了一半"的库，而宿主只看到 timeout + side_effect=unknown。
    "memory_prune": 30.0,
}
VECTOR_TOOLS = frozenset({"memory_context", "memory_episodes", "memory_turn", "memory_prune"})
VECTOR_TIMEOUT = 90.0
# 超时错误里要如实说"有没有副作用"：读操作超时确实什么都没发生，
# 写操作超时时 worker 已经被杀，落没落盘宿主无从判断，只能报 unknown。
READ_ONLY_TOOLS = frozenset({
    "memory_state", "memory_recall", "memory_predict", "memory_context",
    "memory_agenda", "memory_episodes", "memory_routine_probe", "memory_calculate",
})


def _env_timeout() -> Optional[float]:
    """Read the deployment-wide deadline; None means "not configured".

    运维一旦显式设了这个变量，它就对该进程内所有工具生效（包括慢工具）——
    "我设了 3 秒" 应该意味着 3 秒，而不是"慢工具仍然是 30 秒"。
    """
    raw = (os.environ.get(TIMEOUT_ENV) or "").strip()
    if not raw:
        return None
    try:
        return max(1.0, float(raw))
    except ValueError:
        logger.warning("%s=%r is not a number; using defaults", TIMEOUT_ENV, raw)
        return None

_mem: Optional[MemoryV2] = None
_merged = None


def get_merged():
    """Lazy merged facade; SQLite by default, no Redis required.

    One user id for every tool family. The old five tools used to instantiate
    ``MemoryV2()`` with the kernel default (``default_user``) while the merged
    tools read ``PERSONA_USER_ID`` (default ``default``). Both wrote to the
    same file but into different key namespaces, so ``memory_observe`` was
    invisible to ``memory_context``. ``get_mem`` now returns this store.
    """
    global _merged
    if _merged is None:
        try:
            from .merged_memory import MergedMemory
        except ImportError:
            from merged_memory import MergedMemory  # type: ignore[no-redef]
        raw_db = (os.environ.get("PERSONA_DB") or "").strip()
        # "off" is the documented test-only in-memory mode. Passing it as a
        # filename used to create a literal file named "off"; normalize it to
        # SQLite's in-memory database for the merged facade.
        if raw_db.lower() in {"off", "none", "memory", "memory://", ":memory:"}:
            db = ":memory:"
        else:
            db = raw_db or DEFAULT_DB_PATH
        user_id = (os.environ.get("PERSONA_USER_ID") or "default").strip() or "default"
        tz = os.environ.get("PERSONA_TZ") or "Asia/Shanghai"
        vector_index = None
        try:
            vector_index = episode_index_from_env(db)
        except Exception:
            logger.warning("episode vector index unavailable; using SQLite lexical retrieval", exc_info=True)
        _merged = MergedMemory(user_id=user_id, sqlite_path=db, tz=tz, vector_index=vector_index)
    return _merged


def get_mem() -> MemoryV2:
    """Return the one belief kernel shared with the merged tools."""
    global _mem
    if _mem is None:
        _mem = get_merged().memory
    return _mem


def _text(payload: Any, is_error: bool = False) -> Dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2, default=str)}],
        "isError": is_error,
    }


def _guarded(fn: Callable[..., Any]) -> Callable[..., Dict[str, Any]]:
    """异常兜底：Memory 出错绝不能让宿主的对话崩。

    There is deliberately no thread-based timeout here. A Python thread cannot
    be cancelled, and ``Future.cancel()`` on a running task is a no-op; the old
    implementation returned ``memory_timeout`` while the write kept running and
    four such calls permanently filled a 4-worker pool. The real deadline is
    enforced by the isolated worker in ``_ProcessRunner``; direct handler calls
    (tests / embedding) are synchronous and have no fake deadline to advertise.
    """

    def wrapper(args: Dict[str, Any]) -> Dict[str, Any]:
        try:
            return _text(fn(args))
        except Exception as exc:  # noqa: BLE001
            return _text({"error": "memory_failed", "detail": str(exc)}, True)

    return wrapper


class _ProcessRunner:
    """One long-lived worker process with a genuinely enforceable deadline.

    MCP stdio is sequential: one request is read, one response is written. A
    single worker is enough, and because the worker is a child process it can
    be killed on timeout. The next call starts a fresh worker. This removes
    both the fake cancellation and the thread-pool leak.

    The worker is a ``subprocess`` rather than ``multiprocessing``: anonymous
    OS pipes work in confined environments where multiprocessing's named pipes
    are denied, and the worker needs no pickling of live objects.
    """

    def __init__(self, timeout: Optional[float] = None) -> None:
        # 显式传入的 timeout 优先（测试用它把期限压到 3s）；否则读环境变量。
        # 工具级预算只在"没人显式指定"时兜底，见 _budget。
        env = None if timeout is not None else _env_timeout()
        self._override = env
        self.timeout = max(0.05, float(timeout) if timeout is not None else (env or DEFAULT_TIMEOUT))
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()

    def _budget(self, name: str) -> float:
        """Deadline for one call.

        - 环境变量设了：完全听它的（运维要能一票控制）；
        - 否则：全局默认与该工具自身预算取大者，只有会碰远程依赖的工具才更长。
        """
        if self._override is not None:
            return self._override
        tool_budget = TOOL_TIMEOUTS.get(name, 0.0)
        if name in VECTOR_TOOLS and os.environ.get(EPISODE_MODEL_ENV, "").strip():
            tool_budget = max(tool_budget, VECTOR_TIMEOUT)
        return max(self.timeout, tool_budget)

    @staticmethod
    def _readline(proc: subprocess.Popen, timeout: float) -> Optional[str]:
        """Read one line without blocking the caller past ``timeout``."""
        lines: "queue.Queue[str]" = queue.Queue(maxsize=1)

        def _read() -> None:
            try:
                assert proc.stdout is not None
                lines.put(proc.stdout.readline())
            except Exception:
                lines.put("")

        threading.Thread(target=_read, name="mcp_worker_reader", daemon=True).start()
        try:
            return lines.get(timeout=timeout)
        except queue.Empty:
            return None

    def _start(self) -> None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = dict(os.environ)
        env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
        env["PYTHONUNBUFFERED"] = "1"
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "personatrace.mcp_server", "--worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
            bufsize=1, env=env,
        )
        # Startup is not tool execution: give the interpreter a separate,
        # generous budget so a 0.3s test deadline does not fail on imports.
        ready = self._readline(self._proc, max(10.0, self.timeout))
        if not ready:
            self._kill()
            raise RuntimeError("memory worker did not start")
        try:
            envelope = json.loads(ready)
        except json.JSONDecodeError as exc:
            self._kill()
            raise RuntimeError(f"memory worker ready line invalid: {exc}") from exc
        if not envelope.get("ready"):
            self._kill()
            raise RuntimeError(f"memory worker failed to start: {envelope!r}")

    def _kill(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=2.0)
        except Exception:
            pass
        for stream in (proc.stdin, proc.stdout):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            self._kill()

    def call(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            try:
                if self._proc is None or self._proc.poll() is not None:
                    self._kill()
                    self._start()
                assert self._proc is not None and self._proc.stdin is not None
                self._proc.stdin.write(json.dumps([name, args], ensure_ascii=False, default=str) + "\n")
                self._proc.stdin.flush()
            except Exception as exc:  # noqa: BLE001
                self._kill()
                return _text({"error": "memory_worker_failed", "detail": str(exc)}, True)

            proc = self._proc
            assert proc is not None
            budget = self._budget(name)
            line = self._readline(proc, budget)
            if line is None:
                self._kill()
                return _text({
                    "error": "memory_timeout",
                    "detail": f"超过 {budget}s；隔离进程已终止，本次操作不会在后台继续",
                    "cancelled": True,
                    # 读操作没有副作用；写操作到这里其实也已经落盘（worker 只在
                    # 处理完才写回包），所以必须把"可能已生效"讲出来，不能让宿主
                    # 以为是没发生而重试。
                    "timeout_s": round(budget, 1),
                    "side_effect": "none" if name in READ_ONLY_TOOLS else "unknown",
                }, True)

            if not line:
                self._kill()
                return _text({"error": "memory_worker_failed", "detail": "worker exited without a response"}, True)
            try:
                envelope = json.loads(line)
            except json.JSONDecodeError:
                self._kill()
                return _text({"error": "memory_worker_failed", "detail": "worker returned invalid JSON"}, True)
            if envelope.get("ok"):
                return envelope.get("result")
            return _text(envelope.get("error") or {"error": "memory_worker_failed"}, True)


def _worker_enabled() -> bool:
    """Process isolation needs a durable store; in-memory mode is test-only."""
    if os.environ.get("PERSONA_MCP_INPROCESS", "").strip().lower() in {"1", "true", "yes"}:
        return False
    target = (os.environ.get("PERSONA_DB") or "").strip().lower()
    return target not in {"off", "none", "memory", "memory://", ":memory:"}


def _worker_stdio() -> int:
    """Child entry point: newline-JSON request/response over anonymous pipes."""
    for stream in (sys.stdin, sys.stdout):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    real_stdout = sys.stdout
    real_stdout.write(json.dumps({"ready": True}) + "\n")
    real_stdout.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            name, args = request
            if not isinstance(name, str) or not isinstance(args, dict):
                raise ValueError("request must be [name, args]")
        except Exception as exc:  # noqa: BLE001
            real_stdout.write(json.dumps(
                {"ok": False, "error": {"error": "bad_request", "detail": str(exc)}},
                ensure_ascii=False,
            ) + "\n")
            real_stdout.flush()
            continue

        fn = RAW_HANDLERS.get(name)
        if fn is None:
            real_stdout.write(json.dumps(
                {"ok": False, "error": {"error": "unknown_tool", "detail": name}},
                ensure_ascii=False,
            ) + "\n")
            real_stdout.flush()
            continue

        # A library print must not corrupt the JSON stream.
        sys.stdout = sys.stderr
        try:
            result = _text(fn(args))
            response = {"ok": True, "result": result}
        except Exception as exc:  # noqa: BLE001
            response = {"ok": False, "error": {"error": "memory_failed", "detail": str(exc)}}
        finally:
            sys.stdout = real_stdout
        real_stdout.write(json.dumps(response, ensure_ascii=False, default=str) + "\n")
        real_stdout.flush()
    return 0


# ---------------------------------------------------------------- 工具实现

def _as_ts(value: Any, default: Optional[float] = None) -> Optional[float]:
    """把 as_of 统一成 UNIX 秒：接受数字或 ISO 字符串。

    之前 _state 自己转、_recall 直接透传，于是 recall 传 ISO 会在
    `valid_from_ts > as_of` 那里 TypeError：float 与 str 不能比较。
    """
    if value is None or value == "":
        return default
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        from datetime import datetime
        from zoneinfo import ZoneInfo

        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"as_of 不是合法时间：{value!r}") from exc
        if parsed.tzinfo is None:
            # A date without an offset must use the same zone as the store;
            # otherwise "2026-10-25" means a different day in the host's zone.
            tz_name = os.environ.get("PERSONA_TZ") or "Asia/Shanghai"
            try:
                parsed = parsed.replace(tzinfo=ZoneInfo(tz_name))
            except Exception:
                parsed = parsed.replace(tzinfo=ZoneInfo("Asia/Shanghai"))
        return parsed.timestamp()
    raise ValueError(f"as_of 类型不支持：{type(value).__name__}")


def _int_arg(args: Dict[str, Any], name: str, default: int,
             *, lo: Optional[int] = None, hi: Optional[int] = None) -> int:
    """整数参数统一收口：缺省用默认值、越界钳制、非数字报清楚的错。

    以前各处直接 ``int(args.get(...))``：``limit=-1`` 会变成 ``rows[:-1]``
    （静默少返回最后一条），``k=-1`` 会变成空结果，``"2.0"`` 直接抛
    "invalid literal for int()" —— 三种都不是调用方想表达的意思。
    """
    raw = args.get(name)
    if raw is None or raw == "":
        return default
    if isinstance(raw, bool):
        value = int(raw)
    elif isinstance(raw, (int, float)):
        value = int(raw)
    else:
        text = str(raw).strip()
        try:
            value = int(float(text)) if ("." in text or "e" in text.lower()) else int(text)
        except ValueError as exc:
            raise ValueError(f"{name} 必须是整数：{raw!r}") from exc
    if lo is not None:
        value = max(lo, value)
    if hi is not None:
        value = min(hi, value)
    return value


_TRUE_WORDS = frozenset({"1", "true", "yes", "on", "y", "t"})
_FALSE_WORDS = frozenset({"0", "false", "no", "off", "n", "f", ""})


def _bool_arg(args: Dict[str, Any], name: str, default: bool = False) -> bool:
    """布尔参数统一收口：``bool("false")`` 是 True，会静默反转语义。

    ``include_archived`` / ``allow_probe`` / ``revive`` 这类开关一旦被宿主
    当字符串传进来（模型生成的 JSON 很常见），旧写法会把 "false" 当成"是"，
    于是查询悄悄多带回归档条目，而且没有任何报错。
    """
    if name not in args or args[name] is None:
        return default
    raw = args[name]
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return bool(raw)
    text = str(raw).strip().lower()
    if text in _TRUE_WORDS:
        return True
    if text in _FALSE_WORDS:
        return False
    raise ValueError(f"{name} 不是布尔值：{raw!r}")


def _float_arg(args: Dict[str, Any], name: str, default: float,
               *, lo: Optional[float] = None, hi: Optional[float] = None) -> float:
    """浮点参数统一收口：越界钳制。confidence 超出 [0,1] 会让置信度乘出 1.5。"""
    raw = args.get(name)
    if raw is None or raw == "":
        return default
    if isinstance(raw, bool):
        value = float(raw)
    elif isinstance(raw, (int, float)):
        value = float(raw)
    else:
        try:
            value = float(str(raw).strip())
        except ValueError as exc:
            raise ValueError(f"{name} 必须是数字：{raw!r}") from exc
    if lo is not None:
        value = max(lo, value)
    if hi is not None:
        value = min(hi, value)
    return value


def _state(args: Dict[str, Any]) -> Any:
    import time

    as_of = _as_ts(args.get("as_of"))
    known_as_of = _as_ts(args.get("known_as_of"))
    expand = normalize_expand(args.get("expand", 0))
    limit = _int_arg(args, "limit", 30, lo=0)
    mem = get_mem()
    # 先在标签层取全量（便宜），按 limit 截断之后才对留下的行回表。
    # 以前 expand 是在 state() 内部对整个池子生效：库里 800 条就为 800 条
    # 读 L0，最后只返回 30 条；expand 越大越慢，压到 8s 超时后宿主只看到
    # memory_timeout，观感就是"加了 expand 什么都没有"。
    rows = mem.state(
        as_of=as_of,
        include_archived=_bool_arg(args, "include_archived"),
        include_invalidated=_bool_arg(args, "include_invalidated"),
        expand=0,
        known_as_of=known_as_of,
    )
    beliefs = rows[:limit]
    enriched = 0
    enrich = getattr(mem, "enrich", None)
    if expand and beliefs and callable(enrich):
        beliefs = enrich(beliefs, expand=expand)
        enriched = len(beliefs)
    now = time.time()
    return {
        "as_of": as_of if as_of is not None else now,
        "known_as_of": known_as_of if known_as_of is not None else (as_of if as_of is not None else now),
        "count": len(rows),
        "expand": expand,          # 实际生效的回表深度（越界值已被钳制）
        "expanded": enriched,      # 真正读了 L0 的条数
        "beliefs": beliefs,
    }


def _recall(args: Dict[str, Any]) -> Any:
    query = str(args.get("query") or "")
    as_of = _as_ts(args.get("as_of"), default=time.time())
    routine_ids = None
    if not _bool_arg(args, "include_inapplicable_routines", False):
        merged = get_merged()
        schedules = merged.routines.context(
            merged.user_id, now=as_of, skip_occurrences=_skipped_occurrences(args),
        )
        routine_ids = [row["routine_id"] for row in schedules]
    result = get_mem().recall(
        as_of=as_of,
        k=_int_arg(args, "k", 10, lo=0),
        expand=normalize_expand(args.get("expand", 0)),
        query=query,
        known_as_of=_as_ts(args.get("known_as_of")),
        routine_ids=routine_ids,
    )
    return {
        "query": query,
        "pinned": result["pinned_count"],
        "hidden": result["hidden_count"],
        "items": result["shown"],
        "note": "pinned = 预算内置顶的约束与身份类；hidden = 尚未展示的候选条数",
    }


def _observe(args: Dict[str, Any]) -> Any:
    # Only forward fields the caller actually supplied. Omitted typed-time
    # fields preserve the old value; explicit null / "none" / "" clears it.
    typed: Dict[str, Any] = {}
    for key in ("due_at_ts", "time_kind", "time_raw"):
        if key in args:
            typed[key] = args[key]
    if "revive" in args:
        typed["revive"] = _bool_arg(args, "revive", True)
    belief = get_mem().observe(
        args["category"], args["label"],
        track=args.get("track", "work"),
        confidence=_float_arg(args, "confidence", 0.5, lo=0.0, hi=1.0),
        evidence_id=args.get("evidence_id"),
        dimension=args.get("dimension", "identity"),
        reasoning=args.get("reasoning", ""),
        evidence_text=args.get("evidence_text", ""),
        ts=_as_ts(args.get("now")),
        **typed,
    )
    return {
        "id": belief.id,
        "hits": belief.hits,
        "stability_days": round(belief.stability, 2),
        "retention": round(belief.retention_now(), 3),
        "effective_confidence": belief.effective_confidence(),
    }


def _correct(args: Dict[str, Any]) -> Any:
    ok = get_mem().invalidate(
        args["belief_id"],
        ts=_as_ts(args.get("ts")),
        status=args.get("status", "deprecated"),
        recorded_at=_as_ts(args.get("recorded_at")),
    )
    if not ok:
        # 之前静默返回「已失效」，模型会据此宣称纠正成功，实际什么都没发生。
        raise ValueError(f"belief not found: {args['belief_id']}")
    return {"status": "invalidated", "belief_id": args["belief_id"], "note": "不删除，时间线上仍可回溯"}


def _predict(args: Dict[str, Any]) -> Any:
    return {"predictions": get_mem().predict_next(_int_arg(args, "window", 30, lo=1))}


def _now_arg(args: Dict[str, Any]) -> Optional[datetime]:
    value = args.get("now")
    if value is None or value == "":
        return None
    from zoneinfo import ZoneInfo

    tz_name = os.environ.get("PERSONA_TZ") or "Asia/Shanghai"
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz = ZoneInfo("Asia/Shanghai")
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value), tz)
    try:
        parsed = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"now 不是合法时间：{value!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=tz)
    return parsed


def _merged_remember(args: Dict[str, Any]) -> Any:
    return get_merged().write(
        args.get("beliefs") or [],
        args.get("intentions") or [],
        source=str(args.get("source") or "direct"),
        now=_now_arg(args),
        episode_id=str(args.get("episode_id") or ""),
        operation_id=args.get("operation_id", ""),
    )


def _merged_turn(args: Dict[str, Any]) -> Any:
    return get_merged().record_turn(
        str(args.get("user_msg") or ""),
        str(args.get("ai_reply") or ""),
        source=str(args.get("source") or "direct"),
        session_id=str(args.get("session_id") or ""),
        now=_now_arg(args),
        operation_id=args.get("operation_id", ""),
    )


def _merged_episodes(args: Dict[str, Any]) -> Any:
    return {
        "items": get_merged().episodes_search(
            str(args.get("query") or ""),
            after=args.get("after"),
            before=args.get("before"),
            limit=_int_arg(args, "limit", 3, lo=0),
        )
    }


def _merged_routine_probe(args: Dict[str, Any]) -> Any:
    return {"items": get_merged().routine_probes(
        now=_now_arg(args), limit=_int_arg(args, "limit", 3, lo=0),
    )}


def _merged_routine_observe(args: Dict[str, Any]) -> Any:
    basis = args.get("window_basis", "event_time")
    required = ("action", "episode_id") if basis == "report_time" else ("action", "episode_id", "occurrence_date")
    if not all(isinstance(args.get(key), str) and args[key].strip() for key in required):
        raise ValueError(f"Required observation fields: {', '.join(required)}")
    return get_merged().observe_routine(
        args["action"], episode_id=args["episode_id"], occurrence_date=args.get("occurrence_date"),
        time=args.get("time"), phase=args.get("phase", "start"), window_basis=basis,
        weekdays=args.get("weekdays"), interval=_int_arg(args, "interval", 1), now=_now_arg(args),
    )


def _merged_prune(args: Dict[str, Any]) -> Any:
    """Explicit retention sweep for raw turns.

    Destructive, so it is its own tool rather than a side effect of a read:
    ``memory_episodes`` must never delete. Beliefs are not touched — only the
    verbatim turns — which means an old belief's ``expand`` degrades to
    ``evidence_missing`` afterwards. That trade-off is stated in the response
    instead of being discovered later.
    """
    if args.get("now") == "" or args.get("max_age_days") == "" or isinstance(args.get("max_age_days"), bool):
        raise ValueError("Invalid retention window")
    days = _float_arg(args, "max_age_days", 90.0, lo=0.0)
    if days <= 0:
        # EpisodeStore.prune 的既有约定是 "<=0 什么都不删"。在这里把它钳成
        # 1 天会把 no-op 变成"删掉除今天以外的全部原文"——破坏性语义反转，
        # 所以显式拒绝，而不是替调用方猜。
        raise ValueError("max_age_days 必须大于 0；0 或负数不会删除任何东西")
    merged = get_merged()
    removed = merged.prune_episodes(max_age_days=days, now=_now_arg(args))
    return {
        "removed": removed,
        "pending_vector_deletions": merged.episodes.pending_vector_deletions(merged.user_id),
        "max_age_days": days,
        "note": "只删原始 turn，不删 belief；被删 turn 对应的 expand 会返回 evidence_missing",
    }


def _merged_routine_feedback(args: Dict[str, Any]) -> Any:
    return get_merged().routine_feedback(
        str(args.get("occurrence_id") or args.get("probe_id") or ""),
        str(args.get("result") or ""),
        now=_now_arg(args),
        note=str(args.get("note") or ""),
        replacement_date=str(args.get("replacement_date") or ""),
        revises=str(args.get("revises") or ""),
    )


def _merged_routine_label(args: Dict[str, Any]) -> Any:
    return get_merged().label_routine(
        str(args.get("action") or ""),
        time=str(args.get("time") or "09:00"),
        phase=args.get("phase", "start"),
        weekdays=args.get("weekdays") or (),
        interval=_int_arg(args, "interval", 1),
        anchor_date=args.get("anchor_date"),
        valid_from=args.get("valid_from"),
        valid_until=args.get("valid_until"),
        exdates=args.get("exdates") or (),
        rdates=args.get("rdates") or (),
        status=str(args.get("status") or "candidate"),
        confidence=_float_arg(args, "confidence", 0.55, lo=0.0, hi=1.0),
        allow_probe=_bool_arg(args, "allow_probe", True),
        sensitivity=str(args.get("sensitivity") or ""),
        note=str(args.get("note") or ""),
        episode_id=str(args.get("episode_id") or ""),
        now=_now_arg(args),
    )


def _skipped_occurrences(args: Dict[str, Any]) -> list[str]:
    skipped = args.get("skip_occurrences", [])
    if not isinstance(skipped, list) or not all(isinstance(key, str) for key in skipped):
        raise ValueError("skip_occurrences must be an array of occurrence IDs")
    return skipped


def _merged_context(args: Dict[str, Any]) -> Any:
    return get_merged().build_context(
        str(args.get("query") or ""),
        k=_int_arg(args, "k", 4, lo=0),
        now=_now_arg(args),
        skip_occurrences=_skipped_occurrences(args),
        include_probes=_bool_arg(args, "include_probes", True),
    ).to_dict()


def _merged_agenda(args: Dict[str, Any]) -> Any:
    return get_merged().agenda(
        now=_now_arg(args),
        max_lines=_int_arg(args, "max_lines", 6, lo=0),
    )


def _calculate(args: Dict[str, Any]) -> Any:
    if __package__:
        from .arithmetic import calculate
    else:
        from arithmetic import calculate
    return calculate(args.get("operation"), args.get("values"), args.get("unit", ""))


def _debug_sleep(args: Dict[str, Any]) -> Any:
    """Test-only hook for the real-deadline worker; never listed in TOOLS."""
    import time

    time.sleep(float(args.get("seconds", 5)))
    return {"slept": True}


RAW_HANDLERS: Dict[str, Callable[[Dict[str, Any]], Any]] = {
    "memory_state": _state,
    "memory_recall": _recall,
    "memory_observe": _observe,
    "memory_correct": _correct,
    "memory_predict": _predict,
    "memory_remember": _merged_remember,
    "memory_context": _merged_context,
    "memory_agenda": _merged_agenda,
    "memory_turn": _merged_turn,
    "memory_episodes": _merged_episodes,
    "memory_calculate": _calculate,
    "memory_routine_probe": _merged_routine_probe,
    "memory_routine_observe": _merged_routine_observe,
    "memory_routine_feedback": _merged_routine_feedback,
    "memory_routine_label": _merged_routine_label,
    "memory_prune": _merged_prune,
    "__sleep__": _debug_sleep,
}

HANDLERS: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
    name: _guarded(fn) for name, fn in RAW_HANDLERS.items() if not name.startswith("__")
}

TOOLS = [
    {
        "name": "memory_state",
        "description": "读取某人此刻的记忆状态（或 as_of 指定的历史时刻）。返回带保留率、失效日、是否需要复核的结论列表。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "as_of": {"type": ["number", "string"], "description": "UNIX 秒或 ISO 时间；不传=现在"},
                "known_as_of": {"type": ["number", "string"],
                                "description": "事务时间：当时系统知道什么。不传=与 as_of 相同（真快照）；传 now=用今天的知识回看过去"},
                "include_archived": {"type": "boolean", "description": "是否包含已归档（保留率过低）的条目"},
                "include_invalidated": {"type": "boolean", "description": "是否包含已失效（被纠正/取代）的条目，调试用"},
                "limit": {"type": "integer", "default": 30},
                "expand": {"type": "integer", "minimum": 0, "maximum": 5, "default": 0,
                           "description": "原文条数：reasoning 与 evidence_count 总是返回；N>0 才为返回的条目再读最近 N 条 L0 原话（读不到时 evidence_missing 给出条数）"},
            },
        },
    },
    {
        "name": "memory_recall",
        "description": "按相关度、保持率和当前适用的节律取用记忆，返回被隐藏的条数。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "用户当前的问题或话题；内核用字面 IDF 检索"},
                "as_of": {"type": ["number", "string"]},
                "known_as_of": {"type": ["number", "string"],
                                "description": "事务时间；不传=与 as_of 相同（真快照）"},
                "include_inapplicable_routines": {"type": "boolean", "default": False,
                                                  "description": "审计时可包含当前时窗不适用的节律偏好"},
                "skip_occurrences": {"type": "array", "items": {"type": "string"},
                                     "description": "本轮跳过的节律发生 ID"},
                "k": {"type": "integer", "default": 10},
                "expand": {"type": "integer", "minimum": 0, "maximum": 5, "default": 0,
                           "description": "原文条数：0=标签+语境（不读 L0）；N=只为入选条目再读最近 N 条原话"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "memory_observe",
        "description": "写入一条关于用户的观察。相同 label 重复写入会累计 hits 并延长稳定度（幂等，不产生副本）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "category": {"type": "string", "examples": ["goals", "likes", "constraints", "identity", "state"]},
                "label": {"type": "string", "minLength": 2},
                "track": {"type": "string", "enum": ["work", "persona", "cross"], "default": "work"},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.5},
                "dimension": {"type": "string", "enum": ["identity", "need", "predict"], "default": "identity"},
                "evidence_id": {"type": "string"},
                "reasoning": {"type": "string", "description": "为什么存这条：深读时作为语境带回，避免标签扁平化"},
                "evidence_text": {"type": "string", "description": "原始语句片段，落 L0，检索打分不使用"},
                "due_at_ts": {"type": ["number", "null"], "description": "UNIX 秒；传 null 清除旧截止时间，不传则保留"},
                "time_kind": {"type": "string", "enum": ["none", "due", "past", "range", "recurring"],
                              "description": "传 none 清除旧时间类型；不传则保留"},
                "time_raw": {"type": "string", "description": "时间原话；传空串清除，不传则保留"},
                "revive": {"type": "boolean", "default": True,
                           "description": "失效后再次观察到同一 label 时是否重开有效期"},
                "now": {"type": ["number", "string"],
                        "description": "写入时间（UNIX 秒或 ISO）；不传=现在"},
            },
            "required": ["category", "label"],
        },
    },
    {
        "name": "memory_correct",
        "description": "把一条结论标记为失效（不删除，保留时间线）。用户说'你记错了'时调用。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "belief_id": {"type": "string"},
                "status": {"type": "string", "enum": ["deprecated", "contested"], "default": "deprecated"},
                "ts": {"type": ["number", "string"], "description": "有效时间：这条事实从何时起不再成立"},
                "recorded_at": {"type": ["number", "string"], "description": "事务时间：何时记录这次纠正；默认现在"},
            },
            "required": ["belief_id"],
        },
    },
    {
        "name": "memory_predict",
        "description": "根据最近行为序列预测下一步动作（bigram 转移），返回候选与支持度。",
        "inputSchema": {
            "type": "object",
            "properties": {"window": {"type": "integer", "default": 30}},
        },
    },
    {
        "name": "memory_remember",
        "description": "写入已经抽取好的 beliefs / intentions。不调用 LLM；source 必须是 direct/bridge/console。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "beliefs": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "category": {"type": "string"},
                            "label": {"type": "string", "minLength": 2},
                            "confidence": {"type": "number"},
                            "reasoning": {"type": "string"},
                            "evidence_text": {"type": "string"},
                            "due": {"type": "string"},
                            "routine_id": {"type": "string", "description": "情境偏好适用的节律 ID"},
                            "supersedes": {"type": "string", "description": "用户明确改口时，填同范围的旧 belief ID"},
                        },
                        "required": ["category", "label"],
                    },
                },
                "intentions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "action": {"type": "string", "minLength": 2},
                            "detail": {"type": "string"},
                            "due": {"type": "string"},
                            "ttl_hours": {"type": "number"},
                            "importance": {"type": "number"},
                            "confidence": {"type": "number"},
                            "needs_confirmation": {"type": "boolean"},
                            "recurrence": {"type": "string"},
                        },
                        "required": ["action"],
                    },
                },
                "source": {"type": "string", "enum": ["direct", "bridge", "console"], "default": "direct"},
                "episode_id": {"type": "string", "description": "可选：把写入挂到 memory_turn 返回的 episode"},
                "operation_id": {"type": "string", "maxLength": 128, "description": "重试同一结构化写入时复用的 ID"},
                "now": {"type": ["number", "string"], "description": "UNIX 秒或 ISO；不传=现在"},
            },
        },
    },
    {
        "name": "memory_context",
        "description": "返回通用记忆、短期任务、历史对话证据和 routine_context。证据带日期和来源；belief_updates 标记原话里已失效的结论以及已知的当前替代。情境是推测，用户本轮明确要求优先。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "include_probes": {"type": "boolean", "default": True, "description": "本轮是否接受可选的节律追问"},
                "k": {"type": "integer", "default": 4},
                "now": {"type": ["number", "string"]},
                "skip_occurrences": {"type": "array", "items": {"type": "string"},
                                     "description": "本次查询临时排除的情境发生 ID"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "memory_agenda",
        "description": "返回短期任务议程（due / importance / bucket / status）及隐藏条数，不改状态。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "max_lines": {"type": "integer", "default": 6},
                "now": {"type": ["number", "string"]},
            },
        },
    },
    {
        "name": "memory_turn",
        "description": "只存一轮原始对话，不做抽取。返回 episode_id，供 memory_remember / memory_episodes 链接。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "user_msg": {"type": "string", "minLength": 1},
                "operation_id": {"type": "string", "maxLength": 128, "description": "重试存储同一轮对话时复用的 ID"},
                "ai_reply": {"type": "string", "default": ""},
                "session_id": {"type": "string", "default": ""},
                "source": {"type": "string", "enum": ["direct", "bridge", "console"], "default": "direct"},
                "now": {"type": ["number", "string"]},
            },
            "required": ["user_msg"],
        },
    },
    {
        "name": "memory_episodes",
        "description": "回溯检索原始 turn：按字面、时间和可选语义索引，返回 user/assistant 原文与关联的 belief/意向 id。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "default": ""},
                "after": {"type": ["number", "string"]},
                "before": {"type": ["number", "string"]},
                "limit": {"type": "integer", "default": 3},
            },
        },
    },
    {
        "name": "memory_routine_observe",
        "description": "记录本人已开始或结束的活动。有确切时间时传当地日期及时分。原话只说刚开始或刚结束时可用 report_time，从原消息生成聊天窗口。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "minLength": 1},
                "episode_id": {"type": "string", "minLength": 1},
                "occurrence_date": {"type": "string", "format": "date"},
                "time": {"type": "string", "description": "活动当地时间 HH:MM"},
                "phase": {"type": "string", "enum": ["start", "end"]},
                "window_basis": {"type": "string", "enum": ["event_time", "report_time"]},
                "weekdays": {"type": "array", "items": {"type": "integer", "minimum": 1, "maximum": 7}},
                "interval": {"type": "integer", "enum": [1, 2]},
                "now": {"type": ["number", "string"], "description": "观察的记录时间，默认沿用原话时间"},
            },
            "required": ["action", "episode_id"],
            "anyOf": [{"required": ["occurrence_date"]}, {"required": ["window_basis"], "properties": {"window_basis": {"const": "report_time"}}}],
        },
    },
    {
        "name": "memory_routine_probe",
        "description": "只读返回当前时间窗口内的 routine probe 候选；不发送、不标记已问。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "now": {"type": ["number", "string"]},
                "limit": {"type": "integer", "default": 3},
            },
        },
    },
    {
        "name": "memory_routine_feedback",
        "description": "实际发问后回传 asked。用户明确说只是这一次用 one_off，今天没做用 skipped_today，往后不再做用 ended。肯定回答用 confirmed，问过而被略过用 unanswered。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "probe_id": {"type": "string"},
                "occurrence_id": {"type": "string"},
                "result": {"type": "string", "enum": ["asked", "confirmed", "one_off", "denied", "skipped_today", "rescheduled", "unanswered", "ended"]},
                "replacement_date": {"type": "string", "description": "改期到哪一当地日期（YYYY-MM-DD），沿用原时刻"},
                "revises": {"type": "string", "description": "修订该次最近的反馈时，填原 result"},
                "note": {"type": "string", "default": ""},
                "now": {"type": ["number", "string"]},
            },
            "required": ["result"],
            "anyOf": [{"required": ["probe_id"]}, {"required": ["occurrence_id"]}],
        },
    },
    {
        "name": "memory_routine_label",
        "description": "显式标注 weekly routine：自由 action + weekday/time + 单双周/学期/例外。无动作词表。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "minLength": 1},
                "time": {"type": "string", "default": "09:00"},
                "phase": {"type": "string", "enum": ["start", "end"]},
                "weekdays": {"type": "array", "items": {"type": "integer", "minimum": 1, "maximum": 7}},
                "interval": {"type": "integer", "enum": [1, 2], "default": 1},
                "anchor_date": {"type": ["number", "string"]},
                "valid_from": {"type": ["number", "string"]},
                "valid_until": {"type": ["number", "string"]},
                "exdates": {"type": "array", "items": {"type": ["number", "string"]}},
                "rdates": {"type": "array", "items": {"type": ["number", "string"]}},
                "status": {"type": "string", "enum": ["candidate", "confirmed", "trusted", "paused", "ended"], "default": "candidate"},
                "confidence": {"type": "number", "default": 0.55},
                "allow_probe": {"type": "boolean", "default": True},
                "sensitivity": {"type": "string", "default": ""},
                "episode_id": {"type": "string", "description": "用户标注节律的原始 episode"},
                "note": {"type": "string", "default": ""},
                "now": {"type": ["number", "string"]},
            },
            "required": ["action"],
        },
    },
    {
        "name": "memory_calculate",
        "description": "按已核对的证据选择数字、去掉重复事件，统一单位后调用。sum 求和，difference 用第一项减第二项。工具只执行给定运算。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "operation": {"type": "string", "enum": ["sum", "difference"]},
                "values": {"type": "array", "minItems": 2, "maxItems": 32,
                           "items": {"type": "string", "maxLength": 40}},
                "unit": {"type": "string", "maxLength": 40},
            },
            "required": ["operation", "values"],
        },
    },
    {
        "name": "memory_prune",
        "description": "显式清理旧的原始 turn（保留期）。只删 episode，不删 belief；删掉后对应条目的 expand 会返回 evidence_missing。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "max_age_days": {"type": "number", "minimum": 1, "default": 90,
                                 "description": "早于这么多天的原始 turn 会被删除"},
                "now": {"type": ["number", "string"]},
            },
        },
    },
]


# ---------------------------------------------------------------- 协议

def _error(msg_id: Any, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def _handle_single(msg: Any, runner: Optional[_ProcessRunner] = None) -> Optional[Dict[str, Any]]:
    """One JSON-RPC message in, one response out (notification -> None).

    A non-object message is a JSON-RPC error, not an ``AttributeError`` that
    escapes and kills the stdio loop. Batch arrays are handled by
    ``_handle_batch`` before this function is called.
    """
    if not isinstance(msg, dict):
        return _error(None, -32600, f"invalid request: expected object, got {type(msg).__name__}")

    method = msg.get("method", "")
    msg_id = msg.get("id")
    params = msg.get("params") or {}
    if not isinstance(method, str):
        return _error(msg_id, -32600, "invalid request: method must be a string")
    if not isinstance(params, dict):
        return _error(msg_id, -32602, "invalid params: expected object")

    if msg_id is None and method.startswith("notifications/"):
        return None

    if method == "initialize":
        requested = params.get("protocolVersion")
        version = (
            requested
            if isinstance(requested, str) and requested in SUPPORTED_PROTOCOL_VERSIONS
            else PROTOCOL_VERSION
        )
        return {
            "jsonrpc": "2.0", "id": msg_id,
            "result": {
                "protocolVersion": version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": SERVER_INFO,
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}}

    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        if not isinstance(args, dict):
            return _error(msg_id, -32602, "invalid params: arguments must be an object")
        if name not in HANDLERS:
            return _error(msg_id, -32602, f"unknown tool: {name}")
        if runner is not None:
            result = runner.call(str(name), args)
        else:
            result = HANDLERS[name](args)
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    return _error(msg_id, -32601, f"method not found: {method}")


def handle(msg: Any, runner: Optional[_ProcessRunner] = None) -> Optional[Dict[str, Any]]:
    """Handle one message. Kept as a pure-ish entry point for tests/embedding."""
    return _handle_single(msg, runner)


def _safe_handle(msg: Any, runner: Optional[_ProcessRunner] = None) -> Optional[Dict[str, Any]]:
    try:
        return _handle_single(msg, runner)
    except Exception:  # noqa: BLE001 - protocol last resort
        # Keep file paths and internals off the JSON-RPC wire; stderr is the
        # host's log, stdout is the protocol stream.
        traceback.print_exc(file=sys.stderr, limit=8)
        sys.stderr.flush()
        msg_id = msg.get("id") if isinstance(msg, dict) else None
        return _error(msg_id, -32603, "internal error; see server stderr")


def _handle_batch(messages: Any, runner: Optional[_ProcessRunner] = None) -> Any:
    """JSON-RPC batch support. A batch must not crash the stdio loop.

    MCP transports normally send single objects, but any host/proxy may send a
    JSON array. The old loop passed the list to ``msg.get`` and then crashed
    while building the error response, taking the whole process down.
    """
    if not isinstance(messages, list):
        return _error(None, -32600, "invalid request: expected object or batch array")
    if not messages:
        return _error(None, -32600, "invalid request: empty batch")
    responses = [resp for resp in (_safe_handle(m, runner) for m in messages) if resp is not None]
    return responses or None


def main() -> int:
    if "--worker" in sys.argv[1:]:
        return _worker_stdio()

    for stream in (sys.stdin, sys.stdout):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    runner: Optional[_ProcessRunner] = None
    if _worker_enabled():
        runner = _ProcessRunner()
    else:
        sys.stderr.write(
            "[personatrace] in-process MCP mode: durable timeouts are disabled. "
            "Set PERSONA_DB to a file to enable the isolated worker.\n"
        )
        sys.stderr.flush()

    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                resp = _error(None, -32700, "parse error")
            else:
                # Optional model libraries can print while running in-process.
                # The stdio protocol reserves stdout for JSON-RPC responses.
                with redirect_stdout(sys.stderr):
                    if isinstance(msg, list):
                        resp = _handle_batch(msg, runner)
                    else:
                        resp = _safe_handle(msg, runner)

            if resp is not None:
                try:
                    payload = json.dumps(resp, ensure_ascii=False, default=str)
                except (TypeError, ValueError) as exc:
                    payload = json.dumps(_error(None, -32603, f"response encoding failed: {exc}"))
                sys.stdout.write(payload + "\n")
                sys.stdout.flush()
    finally:
        if runner is not None:
            runner.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
