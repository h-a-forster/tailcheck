"""Resumable unit store: one file per finished unit, atomic writes, skip-if-done.

Every long computation (Monte Carlo cells, study asset x model x alpha units) writes each
finished unit through this module and appends a line to a progress log. A rerun with the
same configuration skips completed units; a changed configuration hash refuses to mix.
Specification: ``docs/DESIGN.md`` section 4.6.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import platform
import re
import sys
import tempfile
import time
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, BrokenExecutor, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

MAX_WORKERS = 4
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


class ConfigMismatchError(RuntimeError):
    """The store was created for a different configuration or different inputs."""


class RunNotFoundError(FileNotFoundError):
    """A read-only store was opened on a directory without a run manifest."""


class IncompleteRunError(ValueError):
    """A report was asked for on a run whose expected units are not all done."""


@dataclass(frozen=True)
class RunResult:
    """Outcome of one run session: the run directory and how far the run has got.

    ``done``/``expected`` count completed units against the configured grid (including units
    finished by earlier sessions); ``failed`` and ``stopped`` describe this session only.
    """

    out_dir: Path
    expected: int
    done: int
    failed: int = 0
    stopped: bool = False

    @property
    def complete(self) -> bool:
        return self.done >= self.expected and self.failed == 0

    def describe(self) -> str:
        state = "complete" if self.complete else "INCOMPLETE (rerun to resume)"
        stop = "; stopped at the time budget" if self.stopped else ""
        return (
            f"run directory: {self.out_dir}\n"
            f"units done: {self.done}/{self.expected}; failed this session: {self.failed}"
            f"{stop}; {state}"
        )


def completeness(store: UnitStore, expected_ids: Iterable[str]) -> dict[str, Any]:
    """Count which of ``expected_ids`` are done in ``store``.

    Returns ``{"complete", "expected", "done", "missing"}``; ``missing`` lists at most the
    first 10 missing unit ids.
    """
    ids = list(dict.fromkeys(expected_ids))
    have = set(store.completed())
    missing = [u for u in ids if u not in have]
    return {
        "complete": not missing,
        "expected": len(ids),
        "done": len(ids) - len(missing),
        "missing": missing[:10],
    }


def partial_banner(status: Mapping[str, Any]) -> str:
    """One markdown line marking a report built from a partial run."""
    return (
        f"**INCOMPLETE RUN: {status['done']} of {status['expected']} units done.** Rates, "
        "intervals and any multiple-testing adjustment cover the finished units only."
    )


def require_complete(status: Mapping[str, Any], allow_partial: bool, run_cmd: str) -> None:
    """Raise :class:`IncompleteRunError` for a partial run unless ``allow_partial``."""
    if status["complete"] or allow_partial:
        return
    raise IncompleteRunError(
        f"run is incomplete: {status['done']}/{status['expected']} units done "
        f"(first missing: {', '.join(status['missing'][:3])}); resume with `{run_cmd}`, or "
        "pass --allow-partial to report the finished units (marked incomplete). "
        "Nothing was written."
    )


# Keys that change how a run is executed but not what it computes: excluded from the hash,
# so that e.g. lowering ``[run] workers`` in the config does not block a resume.
OPERATIONAL_KEYS: tuple[tuple[str, str], ...] = (("run", "workers"),)


def _hash(config: Mapping[str, Any]) -> str:
    blob = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def config_hash(config: Mapping[str, Any]) -> str:
    """Stable SHA-256 (first 16 hex chars) of a configuration, without :data:`OPERATIONAL_KEYS`."""
    cfg = {k: (dict(v) if isinstance(v, Mapping) else v) for k, v in config.items()}
    for section, key in OPERATIONAL_KEYS:
        if isinstance(cfg.get(section), dict):
            cfg[section].pop(key, None)
    return _hash(cfg)


def legacy_config_hash(config: Mapping[str, Any]) -> str:
    """Hash of the whole configuration, as used up to 0.1.0 (accepted when resuming)."""
    return _hash(config)


def store_for(config: Mapping[str, Any], **kwargs: Any) -> UnitStore:
    """Open the run store of ``config`` (``[run] out_dir``), accepting the legacy hash."""
    return UnitStore(
        Path(config["run"]["out_dir"]),
        config_hash(config),
        accept_hashes=(legacy_config_hash(config),),
        **kwargs,
    )


def safe_id(unit_id: str) -> str:
    """File-system safe version of a unit id (keeps letters, digits, ``-_.``)."""
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", unit_id)
    if s != unit_id:
        s = f"{s}-{hashlib.sha1(unit_id.encode()).hexdigest()[:8]}"
    return s


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return _jsonable(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None if math.isnan(obj) else ("inf" if obj > 0 else "-inf")
    return obj


def _versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for mod in ("numpy", "scipy", "pandas", "arch"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # pragma: no cover - optional
            out[mod] = "missing"
    try:
        from tailcheck import __version__

        out["tailcheck"] = __version__
    except Exception:  # pragma: no cover
        out["tailcheck"] = "unknown"
    return out


def source_hash() -> str:
    """SHA-256 (first 16 hex chars) of the installed tailcheck source files.

    Recorded in each run manifest so that a resume with changed code is visible.
    """
    root = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for f in sorted(root.rglob("*.py")):
        h.update(f.relative_to(root).as_posix().encode())
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


class UnitStore:
    """Directory of completed units keyed by a string id.

    Layout: ``root/manifest.json`` (config hash, versions, start time),
    ``root/units/<safe_id>.json`` (one per finished unit, written atomically) and
    ``root/progress.log`` (``ISO time | unit | seconds | done/total``).
    """

    def __init__(
        self,
        root: Path,
        config_hash: str,
        force_new: bool = False,
        inputs: Mapping[str, Any] | None = None,
        read_only: bool = False,
        accept_hashes: Iterable[str] = (),
    ) -> None:
        """Open (or create) the store.

        ``accept_hashes``: further configuration hashes an existing manifest may carry (runs
        started under an older hashing rule); the manifest keeps the hash it was created with.

        ``inputs`` describes what the configuration hash does not cover (input data hashes,
        package version). It is stored in the manifest; reopening with different ``inputs``
        raises :class:`ConfigMismatchError`, so a resume never mixes units computed on
        different data. ``force_new`` deletes all finished units and starts over, whether or
        not anything changed. The source hash of the code is recorded
        too; a change only produces a warning (and a ``progress.log`` line), because
        documentation edits should not invalidate a long run.

        ``read_only=True`` (for reports) creates nothing: it requires an existing manifest
        with the same configuration hash and raises :class:`RunNotFoundError` otherwise.
        """
        self.root = Path(root)
        self.config_hash = config_hash
        self.units_dir = self.root / "units"
        self.log_path = self.root / "progress.log"
        self.read_only = read_only
        ok_hashes = {config_hash, *accept_hashes}
        manifest = self.root / "manifest.json"
        if read_only:
            if not manifest.exists():
                raise RunNotFoundError(f"no run found at {self.root} (manifest.json missing)")
            old = json.loads(manifest.read_text(encoding="utf-8"))
            if old.get("config_hash") not in ok_hashes:
                raise ConfigMismatchError(
                    f"{self.root} holds results for config {old.get('config_hash')}, "
                    f"not {config_hash}"
                )
            self.manifest: dict[str, Any] = old
            return
        self.units_dir.mkdir(parents=True, exist_ok=True)
        inputs_j = _jsonable(dict(inputs)) if inputs is not None else None
        code = source_hash()
        if manifest.exists():
            old = json.loads(manifest.read_text(encoding="utf-8"))
            problem = None
            if old.get("config_hash") not in ok_hashes:
                problem = (
                    f"{self.root} holds results for config {old.get('config_hash')}, "
                    f"not {config_hash}"
                )
            elif inputs_j is not None and old.get("inputs") != inputs_j:
                problem = (
                    f"{self.root} was computed on different inputs "
                    f"(stored {old.get('inputs')}, now {inputs_j})"
                )
            if force_new:
                for p in self.units_dir.glob("*"):
                    p.unlink()
                manifest.unlink()
            elif problem is not None:
                raise ConfigMismatchError(f"{problem}; use a new directory or force_new=True")
            elif old.get("source_hash") != code:
                msg = (
                    f"resuming {self.root} with changed code (source hash "
                    f"{old.get('source_hash')} -> {code}); finished units are kept"
                )
                warnings.warn(msg, stacklevel=2)
                self._append_log(f"{datetime.now(UTC).isoformat(timespec='seconds')} | {msg}")
        if not manifest.exists():
            meta = {
                "config_hash": config_hash,
                "inputs": inputs_j,
                "source_hash": code,
                "versions": _versions(),
                "started": datetime.now(UTC).isoformat(timespec="seconds"),
                "platform": sys.platform,
            }
            _atomic_write_bytes(manifest, json.dumps(meta, indent=2).encode())
        self.manifest = json.loads(manifest.read_text(encoding="utf-8"))

    def path(self, unit_id: str) -> Path:
        return self.units_dir / f"{safe_id(unit_id)}.json"

    def done(self, unit_id: str) -> bool:
        p = self.path(unit_id)
        if not p.exists():
            return False
        try:
            return bool(json.loads(p.read_text(encoding="utf-8")).get("complete"))
        except (json.JSONDecodeError, OSError):
            return False

    def write(self, unit_id: str, payload: Mapping[str, object]) -> Path:
        body = {"unit": unit_id, **_jsonable(dict(payload)), "complete": True}
        p = self.path(unit_id)
        _atomic_write_bytes(p, json.dumps(body, allow_nan=False).encode())
        return p

    def read(self, unit_id: str) -> dict[str, Any]:
        p = self.path(unit_id)
        data: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
        if not data.get("complete"):
            raise KeyError(f"unit {unit_id!r} is not complete")
        return data

    def write_array(self, unit_id: str, arrays: Mapping[str, np.ndarray]) -> Path:
        """Store arrays as ``units/<safe_id>.npz`` (written atomically)."""
        import io

        buf = io.BytesIO()
        np.savez_compressed(buf, allow_pickle=False, **arrays)
        p = self.units_dir / f"{safe_id(unit_id)}.npz"
        _atomic_write_bytes(p, buf.getvalue())
        return p

    def read_array(self, unit_id: str) -> dict[str, np.ndarray]:
        with np.load(self.units_dir / f"{safe_id(unit_id)}.npz", allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def completed(self) -> list[str]:
        out: list[str] = []
        if not self.units_dir.is_dir():
            return out
        for p in sorted(self.units_dir.glob("*.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            if d.get("complete"):
                out.append(str(d["unit"]))
        return out

    def log(self, unit_id: str, seconds: float, n_done: int, n_total: int, note: str = "") -> None:
        line = (
            f"{datetime.now(UTC).isoformat(timespec='seconds')} | {unit_id} | "
            f"{seconds:.2f} | {n_done}/{n_total}"
        )
        if note:
            line += f" | {note}"
        self._append_log(line)

    def _append_log(self, line: str) -> None:
        if self.read_only:
            raise RuntimeError("store is read-only")
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


_THREAD_LIMITER: Any = None


def _init_worker() -> None:
    """Pin BLAS/OpenMP pools to one thread in a worker process.

    The environment variables are also set in the parent while the pool runs (see
    :func:`_single_thread_env`), so a spawned child sees them before numpy loads. This
    initializer runs after numpy is already imported (unpickling it imports this module),
    so it also limits the live pools through ``threadpoolctl``.
    """
    global _THREAD_LIMITER
    for var in _THREAD_VARS:
        os.environ[var] = "1"
    from threadpoolctl import threadpool_limits

    _THREAD_LIMITER = threadpool_limits(limits=1)


@contextlib.contextmanager
def _single_thread_env() -> Iterator[None]:
    old = {v: os.environ.get(v) for v in _THREAD_VARS}
    for v in _THREAD_VARS:
        os.environ[v] = "1"
    try:
        yield
    finally:
        for v, val in old.items():
            if val is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = val


def _timed(fn: Callable[[Any], Mapping[str, object]], arg: Any) -> tuple[dict[str, object], float]:
    t0 = time.perf_counter()
    out = dict(fn(arg))
    return out, time.perf_counter() - t0


def run_units(
    store: UnitStore,
    units: Sequence[tuple[str, Any]],
    fn: Callable[[Any], Mapping[str, object]],
    workers: int = 1,
    on_error: str = "raise",
    max_seconds: float | None = None,
) -> dict[str, int]:
    """Run ``fn(arg)`` for every ``(unit_id, arg)`` not yet done and store each result.

    ``fn`` must be a picklable module-level function when ``workers > 1``. At most
    :data:`MAX_WORKERS` processes are used; each sets BLAS thread counts to 1. With
    ``on_error="log"`` a failing unit is logged and skipped (it stays not-done, so a rerun
    retries it), and a worker process that dies ends the session the same way; with
    ``"raise"`` the first failure propagates after finished units are saved.
    With ``max_seconds`` no new unit is started after that much wall time; units already
    running finish and are stored, and ``stats["stopped"]`` is 1 (a rerun resumes).
    """
    workers = max(1, min(int(workers), MAX_WORKERS))
    total = len(units)
    todo = [(u, a) for u, a in units if not store.done(u)]
    n_done = total - len(todo)
    stats = {"total": total, "skipped": n_done, "ran": 0, "failed": 0, "stopped": 0}
    if not todo:
        return stats
    t_start = time.monotonic()

    def out_of_time() -> bool:
        if max_seconds is not None and time.monotonic() - t_start >= max_seconds:
            if not stats["stopped"]:
                stats["stopped"] = 1
                store.log("-", 0.0, n_done, total, note="time budget reached; stopping")
            return True
        return False

    def handle(uid: str, result: dict[str, object], secs: float) -> None:
        nonlocal n_done
        store.write(uid, {**result, "seconds": secs})
        n_done += 1
        stats["ran"] += 1
        store.log(uid, secs, n_done, total)

    def fail(uid: str, exc: BaseException) -> None:
        stats["failed"] += 1
        store.log(uid, 0.0, n_done, total, note=f"FAILED {type(exc).__name__}: {exc}")
        if on_error == "raise":
            raise exc

    if workers == 1:
        for uid, arg in todo:
            if out_of_time():
                break
            try:
                res, secs = _timed(fn, arg)
            except Exception as exc:  # noqa: BLE001
                fail(uid, exc)
                continue
            handle(uid, res, secs)
        return stats

    with (
        _single_thread_env(),
        ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool,
    ):
        pending: dict[Future[tuple[dict[str, object], float]], str] = {}
        it: Iterable[tuple[str, Any]] = iter(todo)
        pool_alive = True

        def top_up() -> None:
            nonlocal pool_alive
            if not pool_alive:
                return
            for uid, arg in it:
                try:
                    pending[pool.submit(_timed, fn, arg)] = uid
                except BrokenExecutor as exc:  # a worker died: stop here, a rerun resumes
                    pool_alive = False
                    fail(uid, exc)
                    return
                if len(pending) >= 2 * workers:
                    return

        top_up()
        while pending:
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in finished:
                uid = pending.pop(fut)
                try:
                    res, secs = fut.result()
                except Exception as exc:  # noqa: BLE001
                    try:
                        fail(uid, exc)
                    except BaseException:
                        for f in pending:
                            f.cancel()
                        raise
                    continue
                handle(uid, res, secs)
            if out_of_time():
                # drop queued units that have not started; running ones finish and are stored
                for f in [f for f in pending if f.cancel()]:
                    del pending[f]
                continue
            top_up()
    return stats
