#!/usr/bin/env python3
"""Dual-T4 parallel job launcher for Kaggle kernels (and local fallback).

Runs independent ``src/train.py`` jobs pinned to ``CUDA_VISIBLE_DEVICES=0`` and
``CUDA_VISIBLE_DEVICES=1``, streams prefixed live logs, saves per-job
``train.log`` and outputs under ``<work_dir>/<run_name>/``, and emits
``dual_run_summary.json`` with exact wall-clock x num_gpus accounting.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import queue
import shlex
import shutil
import subprocess
import sys
import threading
import time


_PRINT_LOCK = threading.Lock()


def _log(msg: str) -> None:
    with _PRINT_LOCK:
        print(msg, flush=True)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _detect_gpu_count() -> int:
    try:
        import torch

        count = int(torch.cuda.device_count())
        if count > 0:
            return count
    except Exception:
        pass

    if shutil.which("nvidia-smi"):
        proc = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            lines = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("GPU ")]
            if lines:
                return len(lines)
    return 0


def _find_train_script(explicit: str | None = None) -> Path:
    if explicit:
        path = Path(explicit).resolve()
        if path.is_file():
            return path
        raise FileNotFoundError(f"Explicit --train-script not found: {path}")

    script_dir = Path(__file__).resolve().parent
    candidates = [
        script_dir.parent / "src" / "train.py",
        Path.cwd() / "src" / "train.py",
        Path.cwd() / "project" / "src" / "train.py",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()

    search_roots = [
        Path("/kaggle/working/_bundle"),
        Path.cwd() / "_bundle",
        Path.cwd(),
    ]
    for root in search_roots:
        if not root.exists():
            continue
        matches = sorted(root.rglob("train.py"))
        src_matches = [m for m in matches if m.parent.name == "src"]
        if src_matches:
            return src_matches[0].resolve()
        if matches:
            return matches[0].resolve()

    raise FileNotFoundError("Could not locate train.py in project/src or _bundle.")


def _iter_limited(root: Path, max_depth: int = 3):
    if not root.exists():
        return
    base_depth = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        cur = Path(dirpath)
        if len(cur.parts) - base_depth >= max_depth:
            dirnames[:] = []
        yield cur, dirnames, filenames


def _resolve_data_root(explicit: str | None) -> Path | None:
    if explicit and explicit.lower() != "auto":
        return Path(explicit)

    fixed = [
        Path("/kaggle/input/200-bird-species-with-11788-images"),
        Path("/kaggle/input/datasets/veeralakrishna/200-bird-species-with-11788-images"),
    ]
    for cand in fixed:
        if cand.exists():
            return cand

    kaggle_input = Path("/kaggle/input")
    for cur, dirnames, filenames in _iter_limited(kaggle_input, max_depth=3):
        if "CUB_200_2011.tgz" in filenames or "CUB_200_2011" in dirnames:
            return cur

    local_cands = [
        Path(__file__).resolve().parent.parent / "data",
        Path.cwd() / "data",
        Path.cwd() / "project" / "data",
    ]
    for cand in local_cands:
        if (cand / "CUB_200_2011").is_dir() or (cand / "CUB_200_2011.tgz").is_file():
            return cand.resolve()
    return None


def _decompress_gz_once(gz_path: Path, out_path: Path) -> Path:
    if out_path.is_file() and out_path.stat().st_size > 0:
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + f".tmp.{os.getpid()}")
    with gzip.open(gz_path, "rb") as src, tmp_path.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    tmp_path.replace(out_path)
    return out_path


def _resolve_manifest(explicit: str | None) -> Path | None:
    if explicit and explicit.lower() != "auto":
        p = Path(explicit)
        if p.name.endswith(".gz") and p.is_file():
            return _decompress_gz_once(p, Path("/tmp/split_manifest.json"))
        return p

    search_roots = [
        Path("/kaggle/input"),
        Path("/kaggle/working/_bundle"),
        Path.cwd() / "_bundle",
        Path(__file__).resolve().parent.parent / "data",
        Path.cwd() / "data",
        Path.cwd() / "project" / "data",
    ]
    for root in search_roots:
        for cur, _, filenames in _iter_limited(root, max_depth=4):
            if "split_manifest.json" in filenames:
                return (cur / "split_manifest.json").resolve()
            if "split_manifest.json.gz" in filenames:
                return _decompress_gz_once(
                    (cur / "split_manifest.json.gz").resolve(),
                    Path("/tmp/split_manifest.json"),
                )
    return None


def _has_flag(args: list[str], flag: str) -> bool:
    return any(tok == flag or tok.startswith(f"{flag}=") for tok in args)


def _extract_flag_value(args: list[str], flag: str) -> str | None:
    for idx, tok in enumerate(args):
        if tok == flag and idx + 1 < len(args):
            return args[idx + 1]
        if tok.startswith(f"{flag}="):
            return tok.split("=", 1)[1]
    return None


def _resolve_jobs_json_payload(raw_text: str) -> list[dict]:
    p = Path(raw_text)
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    if not raw_text.lstrip().startswith("["):
        for root in (Path("/kaggle/working/_bundle"), Path.cwd() / "_bundle"):
            if root.exists():
                matches = sorted(root.rglob(p.name))
                if matches:
                    return json.loads(matches[0].read_text(encoding="utf-8"))
    return json.loads(raw_text)


def _parse_job_specs(args: argparse.Namespace) -> list[dict]:
    jobs: list[dict] = []

    if args.jobs_json:
        payload = _resolve_jobs_json_payload(args.jobs_json.strip())
        if not isinstance(payload, list):
            raise ValueError("--jobs-json must decode to a JSON list of job objects.")
        for idx, item in enumerate(payload):
            raw_args = item["args"]
            arg_list = shlex.split(raw_args) if isinstance(raw_args, str) else [str(x) for x in raw_args]
            name = item.get("name") or _extract_flag_value(arg_list, "--run-name") or f"job_{idx}"
            jobs.append({"name": name, "gpu": item.get("gpu"), "args": arg_list})

    for gpu_idx, (arg_list_raw, explicit_name) in enumerate(
        ((args.job0 or [], args.name0), (args.job1 or [], args.name1))
    ):
        for sub_idx, arg_str in enumerate(arg_list_raw):
            if not arg_str:
                continue
            arg_list = shlex.split(arg_str)
            use_explicit = explicit_name if (len(arg_list_raw) == 1 and sub_idx == 0) else None
            name = use_explicit or _extract_flag_value(arg_list, "--run-name") or f"gpu{gpu_idx}_job{sub_idx}"
            jobs.append({"name": name, "gpu": gpu_idx, "args": arg_list})

    for idx, spec in enumerate(args.job or []):
        if "::" not in spec:
            raise ValueError(f"Expected --job in 'name::args' or 'name@gpu::args' format, got: {spec}")
        head, arg_str = spec.split("::", 1)
        gpu_id = None
        if "@" in head:
            name, gpu_str = head.split("@", 1)
            gpu_id = int(gpu_str)
        else:
            name = head
        arg_list = shlex.split(arg_str)
        name = name.strip() or _extract_flag_value(arg_list, "--run-name") or f"job_{len(jobs)}"
        jobs.append({"name": name, "gpu": gpu_id, "args": arg_list})

    if not jobs:
        raise ValueError("No jobs specified. Pass --job0/--job1, --job, or --jobs-json.")
    return jobs


def _warm_cub_extraction(train_script: Path, data_root: Path | None) -> float:
    if data_root is None:
        return 0.0
    src_dir = str(train_script.parent)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    t0 = time.monotonic()
    try:
        from data import ensure_cub_extracted  # type: ignore

        resolved = ensure_cub_extracted(data_root)
        elapsed = round(time.monotonic() - t0, 3)
        _log(f"[run_dual_kaggle] CUB data ready at {resolved} ({elapsed:.1f}s)")
        return elapsed
    except Exception as exc:
        elapsed = round(time.monotonic() - t0, 3)
        _log(f"[run_dual_kaggle] Pre-extraction note (workers will handle if needed): {exc}")
        return elapsed


def _run_single_job(
    job: dict,
    *,
    gpu_id: int | None,
    train_script: Path,
    work_dir: Path,
    data_root: Path | None,
    manifest: Path | None,
) -> dict:
    name = job["name"]
    job_args = list(job["args"])
    out_dir_arg = _extract_flag_value(job_args, "--out-dir")
    job_out_dir = Path(out_dir_arg) if out_dir_arg else (work_dir / name)
    job_out_dir.mkdir(parents=True, exist_ok=True)

    if not _has_flag(job_args, "--out-dir"):
        job_args += ["--out-dir", str(job_out_dir)]
    if not _has_flag(job_args, "--run-name"):
        job_args += ["--run-name", name]
    if data_root is not None and not _has_flag(job_args, "--data-root"):
        job_args += ["--data-root", str(data_root)]
    if manifest is not None and not _has_flag(job_args, "--manifest"):
        job_args += ["--manifest", str(manifest)]

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    py_paths = [str(train_script.parent), str(train_script.parent.parent)]
    bundle_root = Path("/kaggle/working/_bundle")
    if bundle_root.exists():
        py_paths.append(str(bundle_root))
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_paths)

    cmd = [sys.executable, "-u", str(train_script), *job_args]
    gpu_tag = f"GPU{gpu_id}" if gpu_id is not None else "CPU/MPS"
    prefix = f"[{gpu_tag}:{name}]"
    log_path = job_out_dir / "train.log"

    _log(f"{prefix} Starting: {' '.join(cmd)}")
    started_at = _utc_now_iso()
    t0 = time.monotonic()

    with log_path.open("w", encoding="utf-8", buffering=1) as log_f:
        log_f.write(f"# started_at: {started_at}\n# gpu: {gpu_tag}\n# cmd: {' '.join(cmd)}\n\n")
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            log_f.write(line)
            _log(f"{prefix} {line.rstrip()}")
        rc = proc.wait()

    wall_sec = round(time.monotonic() - t0, 3)
    finished_at = _utc_now_iso()
    receipt_path = job_out_dir / "receipt.json"
    _log(f"{prefix} Finished rc={rc} wall_sec={wall_sec} receipt_exists={receipt_path.is_file()}")

    return {
        "name": name,
        "gpu_id": gpu_id,
        "cmd": cmd,
        "returncode": rc,
        "started_at": started_at,
        "finished_at": finished_at,
        "wall_sec": wall_sec,
        "out_dir": str(job_out_dir),
        "log_path": str(log_path),
        "receipt_exists": receipt_path.is_file(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run independent train.py jobs across Kaggle T4x2 GPUs.")
    parser.add_argument("--job0", action="append", default=[], help="Repeatable CLI argument string for GPU 0 train.py job(s).")
    parser.add_argument("--name0", help="Optional run name override when a single --job0 is passed.")
    parser.add_argument("--job1", action="append", default=[], help="Repeatable CLI argument string for GPU 1 train.py job(s).")
    parser.add_argument("--name1", help="Optional run name override when a single --job1 is passed.")
    parser.add_argument("--job", action="append", default=[], help="Repeatable 'name::args' or 'name@gpu::args'.")
    parser.add_argument("--jobs-json", help="JSON string or file path listing job dicts.")
    parser.add_argument("--train-script", help="Optional explicit path to src/train.py.")
    parser.add_argument("--data-root", default="auto", help="CUB data root or 'auto'.")
    parser.add_argument("--manifest", default="auto", help="split_manifest.json(.gz) path or 'auto'.")
    parser.add_argument("--work-dir", help="Base output directory (default: /kaggle/working if present else cwd).")
    parser.add_argument("--max-gpus", type=int, default=2, help="Maximum concurrent GPU workers (default: 2).")
    args = parser.parse_args(argv)

    session_start = _utc_now_iso()
    t_session = time.monotonic()

    jobs = _parse_job_specs(args)
    train_script = _find_train_script(args.train_script)
    data_root = _resolve_data_root(args.data_root)
    manifest = _resolve_manifest(args.manifest)
    work_dir = Path(args.work_dir) if args.work_dir else (
        Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
    )
    work_dir.mkdir(parents=True, exist_ok=True)

    detected_gpus = _detect_gpu_count()
    num_slots = max(1, min(args.max_gpus, detected_gpus)) if detected_gpus > 0 else 1

    _log(
        f"[run_dual_kaggle] train_script={train_script} data_root={data_root} "
        f"manifest={manifest} work_dir={work_dir} detected_gpus={detected_gpus} slots={num_slots} jobs={len(jobs)}"
    )

    extract_sec = _warm_cub_extraction(train_script, data_root)

    slot_queues: dict[int, queue.Queue[dict]] = {s: queue.Queue() for s in range(num_slots)}
    for idx, job in enumerate(jobs):
        target_slot = int(job["gpu"]) % num_slots if job.get("gpu") is not None else (idx % num_slots)
        slot_queues[target_slot].put(job)

    results: list[dict] = []
    results_lock = threading.Lock()

    def slot_worker(slot_id: int) -> None:
        gpu_id = slot_id if detected_gpus > 0 else None
        q = slot_queues[slot_id]
        while not q.empty():
            job = q.get_nowait()
            res = _run_single_job(
                job,
                gpu_id=gpu_id,
                train_script=train_script,
                work_dir=work_dir,
                data_root=data_root,
                manifest=manifest,
            )
            with results_lock:
                results.append(res)

    active_slots = [s for s, q in slot_queues.items() if not q.empty()]
    with ThreadPoolExecutor(max_workers=len(active_slots)) as pool:
        futures = [pool.submit(slot_worker, s) for s in active_slots]
        for fut in futures:
            fut.result()

    total_wall_sec = round(time.monotonic() - t_session, 3)
    session_end = _utc_now_iso()
    num_gpus_allocated = detected_gpus if detected_gpus > 0 else 0
    aggregate_t4_hours = round((total_wall_sec / 3600.0) * num_gpus_allocated, 6)

    summary = {
        "started_at": session_start,
        "finished_at": session_end,
        "extract_sec": extract_sec,
        "total_wall_sec": total_wall_sec,
        "detected_gpus": detected_gpus,
        "num_gpus_allocated": num_gpus_allocated,
        "aggregate_t4_hours": aggregate_t4_hours,
        "data_root": str(data_root) if data_root else None,
        "manifest": str(manifest) if manifest else None,
        "jobs": sorted(results, key=lambda r: (r["gpu_id"] if r["gpu_id"] is not None else -1, r["name"])),
    }
    summary_path = work_dir / "dual_run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _log(
        f"[run_dual_kaggle] Summary saved to {summary_path} | "
        f"wall={total_wall_sec:.1f}s | num_gpus={num_gpus_allocated} | agg_t4_hrs={aggregate_t4_hours:.4f}"
    )

    failed = [r for r in results if r["returncode"] != 0]
    if failed:
        names = ", ".join(f"{r['name']}(rc={r['returncode']})" for r in failed)
        _log(f"[run_dual_kaggle] FAILED jobs: {names}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
