#!/usr/bin/env python3
"""Aggregate experiment receipts into ``project/experiments/leaderboard.json``.

Scans all ``receipt.json`` and ``dual_run_summary.json`` files under
``project/experiments/``, reconciles cumulative aggregate T4-hours against the
26.0 T4-hr budget cap without double-counting dual-GPU sessions, and writes
``leaderboard.json``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys


DEFAULT_BUDGET_CAP_T4_HOURS = 26.0
DEFAULT_MODAL_BUDGET_CAP_USD = 25.0
MODAL_L40S_RATE_PER_HR = 1.95


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_float(val: object) -> float | None:
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _safe_int(val: object) -> int | None:
    if val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _is_t4_run(hardware: dict, receipt: dict, has_modal_meta: bool) -> bool:
    if has_modal_meta:
        return False
    gpu_name = str(hardware.get("gpu_name") or "").lower()
    if "l40s" in gpu_name or "a100" in gpu_name or "h100" in gpu_name:
        return False
    if "t4_hours" in receipt:
        return True
    device = str(hardware.get("device") or receipt.get("device") or "").lower()
    if "t4" in gpu_name or ("cuda" in device and not gpu_name):
        return True
    return False


def _parse_receipt(receipt_path: Path, experiments_dir: Path) -> dict:
    data = json.loads(receipt_path.read_text(encoding="utf-8"))
    cfg = data.get("config") or {}
    model_info = data.get("model_info") or {}
    hardware = data.get("hardware") or {}
    val_metrics = (
        data.get("best_val_metrics")
        or data.get("eval_val_metrics")
        or data.get("val_metrics")
        or {}
    )
    test_metrics = data.get("test_metrics") or {}
    history = data.get("epoch_history") or []

    modal_meta_path = receipt_path.parent / "modal_meta.json"
    modal_meta: dict = {}
    if modal_meta_path.is_file():
        modal_meta = json.loads(modal_meta_path.read_text(encoding="utf-8"))

    run_name = (
        data.get("run_name")
        or cfg.get("run_name")
        or receipt_path.parent.name
    )
    elapsed_sec = float(_safe_float(data.get("elapsed_sec")) or 0.0)
    gpu_name = str(hardware.get("gpu_name") or "")
    is_modal = bool(modal_meta) or ("l40s" in gpu_name.lower())
    is_t4 = _is_t4_run(hardware, data, bool(modal_meta))

    num_gpus = _safe_int(hardware.get("num_gpus"))
    if num_gpus is None:
        num_gpus = 1 if (is_t4 or is_modal) else 0

    explicit_t4 = _safe_float(data.get("t4_hours"))
    if explicit_t4 is not None:
        t4_hours = explicit_t4
    elif is_t4:
        t4_hours = round((elapsed_sec / 3600.0) * max(1, num_gpus), 6)
    else:
        t4_hours = 0.0

    if modal_meta and _safe_float(modal_meta.get("est_usd")) is not None:
        est_usd = float(modal_meta["est_usd"])
    elif is_modal:
        est_usd = round((elapsed_sec / 3600.0) * MODAL_L40S_RATE_PER_HR, 4)
    else:
        est_usd = 0.0

    rel_path = str(receipt_path.relative_to(experiments_dir))
    if is_modal:
        backend = "modal-l40s"
    elif is_t4:
        backend = "colab-t4" if "colab" in rel_path.lower() else "kaggle-t4"
    else:
        backend = "local"

    return {
        "run_name": run_name,
        "receipt_path": rel_path,
        "backend": backend,
        "arch": model_info.get("arch") or cfg.get("arch") or data.get("arch"),
        "pretrained": cfg.get("resolved_pretrained", cfg.get("pretrained", model_info.get("pretrained"))),
        "use_attention": bool(
            (cfg.get("resolved_model_kwargs") or {}).get(
                "use_attention",
                cfg.get("use_attention")
                or model_info.get("use_attention")
                or ("attention gate" in str(model_info.get("notes") or "").lower()),
            )
        ),
        "img_size": _safe_int(cfg.get("img_size") or data.get("img_size")),
        "epochs_requested": _safe_int(cfg.get("epochs")),
        "epochs_completed": len(history) if history else _safe_int(data.get("epochs_completed")),
        "best_epoch": _safe_int(data.get("best_epoch")),
        "select_metric": cfg.get("select_metric") or data.get("select_metric"),
        "val_top1_acc": _safe_float(val_metrics.get("top1_acc")),
        "val_top5_acc": _safe_float(val_metrics.get("top5_acc")),
        "val_fg_iou": _safe_float(val_metrics.get("fg_iou")),
        "val_bg_iou": _safe_float(val_metrics.get("bg_iou")),
        "val_miou": _safe_float(val_metrics.get("miou")),
        "val_mean_per_image_fg_iou": _safe_float(val_metrics.get("mean_per_image_fg_iou")),
        "val_macro_precision": _safe_float(val_metrics.get("macro_precision")),
        "val_macro_recall": _safe_float(val_metrics.get("macro_recall")),
        "val_macro_f1": _safe_float(val_metrics.get("macro_f1")),
        "test_top1_acc": _safe_float(test_metrics.get("top1_acc")),
        "test_top5_acc": _safe_float(test_metrics.get("top5_acc")),
        "test_fg_iou": _safe_float(test_metrics.get("fg_iou")),
        "test_bg_iou": _safe_float(test_metrics.get("bg_iou")),
        "test_miou": _safe_float(test_metrics.get("miou")),
        "test_mean_per_image_fg_iou": _safe_float(test_metrics.get("mean_per_image_fg_iou")),
        "test_macro_precision": _safe_float(test_metrics.get("macro_precision")),
        "test_macro_recall": _safe_float(test_metrics.get("macro_recall")),
        "test_macro_f1": _safe_float(test_metrics.get("macro_f1")),
        "elapsed_sec": round(elapsed_sec, 3),
        "device": hardware.get("device") or data.get("device"),
        "gpu_name": hardware.get("gpu_name"),
        "num_gpus": num_gpus,
        "t4_hours": t4_hours,
        "est_usd": est_usd,
        "peak_vram_mb": _safe_float(data.get("peak_vram_mb")),
        "step_time_ms": _safe_float(data.get("step_time_ms")),
        "total_params": _safe_int(model_info.get("total_params")),
        "trainable_params": _safe_int(model_info.get("trainable_params")),
        "manifest_sha256": data.get("manifest_sha256"),
    }


def _collect_sessions(experiments_dir: Path) -> tuple[list[dict], list[Path]]:
    sessions: list[dict] = []
    session_dirs: list[Path] = []
    for summary_path in sorted(experiments_dir.rglob("dual_run_summary.json")):
        if "_bundle" in summary_path.parts:
            continue
        raw = json.loads(summary_path.read_text(encoding="utf-8"))
        wall_sec = float(_safe_float(raw.get("total_wall_sec")) or 0.0)
        num_gpus = int(_safe_int(raw.get("num_gpus_allocated")) or 0)
        agg_t4 = _safe_float(raw.get("aggregate_t4_hours"))
        if agg_t4 is None:
            agg_t4 = round((wall_sec / 3600.0) * num_gpus, 6)
        session_dir = summary_path.parent.resolve()
        session_dirs.append(session_dir)
        sessions.append(
            {
                "summary_path": str(summary_path.relative_to(experiments_dir)),
                "started_at": raw.get("started_at"),
                "finished_at": raw.get("finished_at"),
                "total_wall_sec": round(wall_sec, 3),
                "num_gpus_allocated": num_gpus,
                "aggregate_t4_hours": round(agg_t4, 6),
                "job_names": [j.get("name") for j in (raw.get("jobs") or [])],
            }
        )
    return sessions, session_dirs


def build_leaderboard(
    experiments_dir: Path,
    budget_cap: float = DEFAULT_BUDGET_CAP_T4_HOURS,
    modal_budget_cap_usd: float = DEFAULT_MODAL_BUDGET_CAP_USD,
) -> dict:
    experiments_dir = experiments_dir.resolve()
    experiments_dir.mkdir(parents=True, exist_ok=True)

    sessions, session_dirs = _collect_sessions(experiments_dir)

    runs: list[dict] = []
    standalone_t4_hours = 0.0
    receipt_t4_hours_sum = 0.0
    modal_usd_spent = 0.0

    for receipt_path in sorted(experiments_dir.rglob("receipt.json")):
        if "_bundle" in receipt_path.parts:
            continue
        entry = _parse_receipt(receipt_path, experiments_dir)
        runs.append(entry)
        receipt_t4_hours_sum += entry["t4_hours"]
        modal_usd_spent += entry["est_usd"]

        resolved_parent = receipt_path.parent.resolve()
        in_session = any(sdir == resolved_parent or sdir in resolved_parent.parents for sdir in session_dirs)
        if not in_session:
            standalone_t4_hours += entry["t4_hours"]

    session_t4_hours_sum = sum(s["aggregate_t4_hours"] for s in sessions)
    used_t4_hours = round(session_t4_hours_sum + standalone_t4_hours, 4)
    remaining_t4_hours = round(budget_cap - used_t4_hours, 4)
    modal_usd_spent = round(modal_usd_spent, 4)
    modal_remaining_usd = round(modal_budget_cap_usd - modal_usd_spent, 4)
    modal_budget_exceeded = modal_usd_spent > modal_budget_cap_usd

    runs.sort(
        key=lambda r: (
            r["val_top1_acc"] if r["val_top1_acc"] is not None else -1.0,
            r["val_fg_iou"] if r["val_fg_iou"] is not None else -1.0,
            r["run_name"],
        ),
        reverse=True,
    )

    return {
        "budget_cap_t4_hours": float(budget_cap),
        "used_t4_hours": used_t4_hours,
        "remaining_t4_hours": remaining_t4_hours,
        "modal_budget_cap_usd": float(modal_budget_cap_usd),
        "modal_usd_spent": modal_usd_spent,
        "modal_remaining_usd": modal_remaining_usd,
        "modal_budget_exceeded": modal_budget_exceeded,
        "budget_exceeded": (used_t4_hours > budget_cap) or modal_budget_exceeded,
        "session_t4_hours_sum": round(session_t4_hours_sum, 4),
        "receipt_t4_hours_sum": round(receipt_t4_hours_sum, 4),
        "updated_at": _utc_now_iso(),
        "num_runs": len(runs),
        "sessions": sessions,
        "runs": runs,
    }


def _format_pct(val: float | None) -> str:
    if val is None:
        return "   -  "
    pct = val * 100.0 if val <= 1.0 else val
    return f"{pct:5.2f}%"


def _print_summary(board: dict) -> None:
    print(
        f"Leaderboard ({board['num_runs']} runs) | "
        f"T4-hrs: {board['used_t4_hours']:.4f}/{board['budget_cap_t4_hours']:.2f} | "
        f"Modal USD: ${board['modal_usd_spent']:.4f}/${board['modal_budget_cap_usd']:.2f} "
        f"(rem: ${board['modal_remaining_usd']:.4f})"
    )
    if not board["runs"]:
        print("  (no receipts found yet)")
        return
    header = (
        f"{'Run Name':<28} {'Arch':<24} {'Img':>4} "
        f"{'ValTop1':>8} {'ValIoU':>8} {'TestTop1':>8} {'T4-hr':>7} {'USD':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in board["runs"]:
        print(
            f"{str(r['run_name'])[:28]:<28} "
            f"{str(r['arch'])[:24]:<24} "
            f"{str(r['img_size'] or '-'):>4} "
            f"{_format_pct(r['val_top1_acc']):>8} "
            f"{_format_pct(r['val_fg_iou']):>8} "
            f"{_format_pct(r['test_top1_acc']):>8} "
            f"{r['t4_hours']:7.3f} "
            f"{r['est_usd']:7.3f}"
        )


def main(argv: list[str] | None = None) -> int:
    default_exp_dir = Path(__file__).resolve().parent.parent / "experiments"
    parser = argparse.ArgumentParser(description="Regenerate project/experiments/leaderboard.json from receipts.")
    parser.add_argument("--experiments-dir", default=str(default_exp_dir), help="Path to experiments directory.")
    parser.add_argument("--output", help="Output JSON path (default: <experiments-dir>/leaderboard.json).")
    parser.add_argument("--budget-cap", type=float, default=DEFAULT_BUDGET_CAP_T4_HOURS, help="T4-hr budget cap.")
    parser.add_argument(
        "--modal-budget-cap",
        type=float,
        default=DEFAULT_MODAL_BUDGET_CAP_USD,
        help="Modal USD safety cap.",
    )
    parser.add_argument("--strict-budget", action="store_true", help="Exit non-zero if budget cap exceeded.")
    parser.add_argument("--json", action="store_true", help="Print leaderboard JSON to stdout.")
    args = parser.parse_args(argv)

    exp_dir = Path(args.experiments_dir)
    out_path = Path(args.output) if args.output else (exp_dir / "leaderboard.json")
    board = build_leaderboard(
        exp_dir,
        budget_cap=args.budget_cap,
        modal_budget_cap_usd=args.modal_budget_cap,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(board, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(board, indent=2))
    else:
        _print_summary(board)
        print(f"Wrote {out_path}")

    if args.strict_budget and board["budget_exceeded"]:
        print(
            f"ERROR: Budget cap exceeded ({board['used_t4_hours']} > {board['budget_cap_t4_hours']})",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
