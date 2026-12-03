"""Measure small time shifts in weekly observations against a file-backed SQLite store."""

from __future__ import annotations

import argparse
import importlib.util
import sqlite3
import sys
from contextlib import ExitStack, closing
from datetime import datetime, timedelta
from pathlib import Path
from statistics import median, quantiles
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from personatrace.routines import RoutineStore


def load_baseline(path: Path):
    spec = importlib.util.spec_from_file_location("routine_benchmark_baseline", path)
    if spec is None or spec.loader is None:
        raise ValueError("Expected a Python source file for the baseline")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.RoutineStore


def measure(size: int, baseline=None) -> None:
    report = datetime.fromisoformat("2026-10-27T23:50:00+08:00")
    with TemporaryDirectory() as folder, ExitStack() as stack:
        seed = Path(folder) / "seed.db"
        with closing((baseline or RoutineStore)(str(seed))) as store:
            for i in range(size):
                minute = 19 * 60 if i % 2 else i % 1440
                store.label("u", f"decoy {i}", time=f"{minute // 60:02d}:{minute % 60:02d}", now=report)
            # Bulk seeding is outside the timed region. Every decoy is
            # eligible for the old observed-routine scan, including late ones.
            store.conn.execute("UPDATE routines SET origin='observed'")
            store.conn.commit()
            target = store.observe("u", "ÉTUDE", occurred_at=report, time="19:00").id

        stores = {}
        variants = {"baseline": baseline, "current": RoutineStore} if baseline else {"current": RoutineStore}
        for name, factory in variants.items():
            dest = Path(folder) / f"{name}.db"
            with closing(sqlite3.connect(seed)) as src, closing(sqlite3.connect(dest)) as copied:
                src.backup(copied)
            stores[name] = stack.enter_context(closing(factory(str(dest))))

        samples = {name: [] for name in stores}
        for week in range(1, 121):
            order = list(stores) if week % 2 else list(reversed(stores))
            for name in order:
                start = perf_counter_ns()
                result = stores[name].observe(
                    "u", "étude", occurred_at=report + timedelta(weeks=week), time="19:08", episode_id=f"turn-{week}",
                )
                elapsed = (perf_counter_ns() - start) / 1e6
                assert (result.id, result.observations) == (target, week + 1)
                if week > 20:
                    samples[name].append(elapsed)
        for name, times in samples.items():
            print(f"{size:>5}  {name:<8}  {median(times):9.3f}  {quantiles(times, n=20)[18]:9.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="Optional pre-change copy of personatrace/routines.py")
    args = parser.parse_args()
    baseline = load_baseline(args.baseline) if args.baseline else None
    print(f"Python {sys.version.split()[0]}, SQLite {sqlite3.sqlite_version}, milliseconds")
    print("decoys  version      median        p95")
    for size in (0, 200, 5000):
        measure(size, baseline)


if __name__ == "__main__":
    main()
