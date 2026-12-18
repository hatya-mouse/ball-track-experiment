#!/usr/bin/env python3
"""
Behavior Health-Check Evaluation & Comparison Harness (Proposal 1)
for cpp/build/tracker_eval.

Pure Python standard library (no external dependencies required).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = EVAL_DIR / "dataset.json"
DEFAULT_BINARY = REPO_ROOT / "cpp" / "build" / "tracker_eval"
DEFAULT_BUILD_DIR = REPO_ROOT / "cpp" / "build"
RESULTS_DIR = EVAL_DIR / "results"


# Metric display spec: (key, label, direction, fmt, eps)
# direction: "higher" | "lower" | "info"
SUMMARY_METRICS: list[tuple[str, str, str, str, float]] = [
    ("det_exact_rate", "Det Exact Rate", "higher", "pct", 1e-4),
    ("det_under_rate", "Det Under Rate (Miss)", "lower", "pct", 1e-4),
    ("det_over_rate", "Det Over Rate (FP)", "lower", "pct", 1e-4),
    ("det_mae", "Det Count MAE", "lower", "f3", 1e-3),
    ("track_exact_rate", "Track Exact Rate", "higher", "pct", 1e-4),
    ("track_under_rate", "Track Under Rate", "lower", "pct", 1e-4),
    ("track_over_rate", "Track Over Rate", "lower", "pct", 1e-4),
    ("track_mae", "Track Count MAE", "lower", "f3", 1e-3),
    ("unique_ids_total", "Unique IDs (Total)", "info", "int", 0.0),
    ("id_excess_total", "Excess IDs (Total)", "lower", "int", 0.0),
    ("avg_track_duration_ratio", "Avg Track Life Ratio", "higher", "pct", 1e-4),
    ("id_interruptions_total", "ID Interruptions (Total)", "lower", "int", 0.0),
    ("jump_count_total", "Jump Count (Total)", "lower", "int", 0.0),
    ("jump_rate", "Jump Rate", "lower", "pct", 1e-4),
    ("avg_accel_px", "Avg Accel (px/f^2)", "lower", "f2", 0.05),
    ("avg_total_ms", "Avg Frame Time (ms)", "lower", "f2", 0.05),
    ("p95_total_ms", "P95 Frame Time (ms)", "lower", "f2", 0.05),
]

CLIP_DIFF_METRICS: list[tuple[str, str, str, str, float]] = [
    ("detection.exact_count_rate", "Det Exact", "higher", "pct", 1e-4),
    ("detection.count_mae", "Det MAE", "lower", "f3", 1e-3),
    ("tracking.exact_count_rate", "Trk Exact", "higher", "pct", 1e-4),
    ("tracking.unique_ids", "Unique IDs", "info", "int", 0.0),
    ("tracking.id_excess", "Excess IDs", "lower", "int", 0.0),
    ("tracking.avg_track_duration_ratio", "Life Ratio", "higher", "pct", 1e-4),
    ("tracking.id_interruptions", "Interrupts", "lower", "int", 0.0),
    ("smoothness.jump_count", "Jumps", "lower", "int", 0.0),
    ("smoothness.avg_accel_px", "Avg Accel", "lower", "f2", 0.05),
    ("timing.avg_total_ms", "Avg ms", "lower", "f2", 0.05),
]


def use_color() -> bool:
    return sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def colorize(text: str, code: str) -> str:
    if not use_color():
        return text
    return f"\033[{code}m{text}\033[0m"


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * (q / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def mean_or_none(values: list[float | None]) -> float | None:
    valid = [v for v in values if v is not None]
    if not valid:
        return None
    return sum(valid) / len(valid)


def sum_or_none(values: list[int | None]) -> int | None:
    valid = [v for v in values if v is not None]
    if not valid:
        return None
    return sum(valid)


def get_nested(data: dict[str, Any], dotted_key: str) -> Any:
    cur: Any = data
    for part in dotted_key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def format_value(value: Any, fmt: str) -> str:
    if value is None:
        return "N/A"
    if fmt == "pct":
        return f"{value * 100.0:6.2f}%"
    if fmt == "int":
        return f"{int(round(value)):d}"
    if fmt == "f2":
        return f"{value:.2f}"
    if fmt == "f3":
        return f"{value:.3f}"
    return str(value)


def format_delta(delta: float | None, fmt: str) -> str:
    if delta is None:
        return "N/A"
    if fmt == "pct":
        return f"{delta * 100.0:+6.2f}pp"
    if fmt == "int":
        return f"{int(round(delta)):+d}"
    if fmt == "f2":
        return f"{delta:+.2f}"
    if fmt == "f3":
        return f"{delta:+.3f}"
    return f"{delta:+}"


def classify_delta(
    delta: float | None, direction: str, eps: float
) -> tuple[str, str]:
    if delta is None or direction == "info":
        return ("-", "")
    if abs(delta) <= eps:
        return ("SAME", "90")
    improved = (delta > 0) if direction == "higher" else (delta < 0)
    if improved:
        return ("IMPROVED", "32")
    return ("REGRESSED", "31")


def get_git_info() -> dict[str, Any]:
    info: dict[str, Any] = {"commit": None, "branch": None, "dirty": None}
    try:
        info["commit"] = (
            subprocess.check_output(
                ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
        info["branch"] = (
            subprocess.check_output(
                ["git", "-C", str(REPO_ROOT), "rev-parse", "--abbrev-ref", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
        status = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        info["dirty"] = bool(status.strip())
    except Exception:
        pass
    return info


def sanitize_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    return cleaned.strip("_") or "run"


def format_hsv_arg(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, str):
        return val
    if isinstance(val, (list, tuple)) and len(val) == 3:
        return ",".join(str(x) for x in val)
    raise ValueError(f"Invalid HSV value: {val!r}")


def parse_clip_metrics(
    clip_cfg: dict[str, Any],
    out_dir: Path,
    default_jump_threshold_px: float,
) -> tuple[dict[str, Any], list[float]]:
    frames_path = out_dir / "frames.csv"
    tracks_path = out_dir / "tracks.csv"
    meta_path = out_dir / "meta.json"

    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    frame_rows: list[dict[str, Any]] = []
    with frames_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            frame_rows.append(
                {
                    "frame": int(row["frame"]),
                    "num_detections": int(row["num_detections"]),
                    "num_tracks": int(row["num_tracks"]),
                    "detect_ms": float(row["detect_ms"]),
                    "track_ms": float(row["track_ms"]),
                    "total_ms": float(row["total_ms"]),
                }
            )

    if not frame_rows:
        raise RuntimeError(f"No frame rows found in {frames_path}")

    total_frames = len(frame_rows)
    last_frame = frame_rows[-1]["frame"]
    expected_balls = clip_cfg.get("expected_balls")
    if expected_balls is not None:
        expected_balls = int(expected_balls)
    jump_threshold_px = float(
        clip_cfg.get("jump_threshold_px", default_jump_threshold_px)
    )

    det_counts = [r["num_detections"] for r in frame_rows]
    trk_counts = [r["num_tracks"] for r in frame_rows]
    detect_ms = [r["detect_ms"] for r in frame_rows]
    track_ms = [r["track_ms"] for r in frame_rows]
    total_ms = [r["total_ms"] for r in frame_rows]

    def count_stats(counts: list[int]) -> dict[str, Any]:
        stats: dict[str, Any] = {
            "avg_count": sum(counts) / total_frames,
            "zero_rate": sum(1 for c in counts if c == 0) / total_frames,
            "exact_count_rate": None,
            "under_count_rate": None,
            "over_count_rate": None,
            "count_mae": None,
        }
        if expected_balls is not None:
            stats["exact_count_rate"] = (
                sum(1 for c in counts if c == expected_balls) / total_frames
            )
            stats["under_count_rate"] = (
                sum(1 for c in counts if c < expected_balls) / total_frames
            )
            stats["over_count_rate"] = (
                sum(1 for c in counts if c > expected_balls) / total_frames
            )
            stats["count_mae"] = (
                sum(abs(c - expected_balls) for c in counts) / total_frames
            )
        return stats

    det_metrics = count_stats(det_counts)
    trk_metrics = count_stats(trk_counts)

    # Track trajectories grouped by track ID
    tracks_by_id: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    with tracks_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            frame = int(row["frame"])
            tid = int(row["id"])
            x = float(row["x"])
            y = float(row["y"])
            w = float(row["w"])
            h = float(row["h"])
            tracks_by_id[tid].append((frame, x + 0.5 * w, y + 0.5 * h))

    unique_ids = len(tracks_by_id)
    durations: list[int] = []
    id_gaps = 0
    premature_ends = 0
    step_speeds: list[float] = []
    jump_count = 0
    accels: list[float] = []

    for obs in tracks_by_id.values():
        obs.sort(key=lambda item: item[0])
        durations.append(len(obs))
        if obs[-1][0] < last_frame:
            premature_ends += 1

        for idx in range(1, len(obs)):
            f0, x0, y0 = obs[idx - 1]
            f1, x1, y1 = obs[idx]
            df = f1 - f0
            if df <= 0:
                continue
            if df > 1:
                id_gaps += 1
            speed = math.hypot(x1 - x0, y1 - y0) / df
            step_speeds.append(speed)
            if speed > jump_threshold_px:
                jump_count += 1

        for idx in range(2, len(obs)):
            f0, x0, y0 = obs[idx - 2]
            f1, x1, y1 = obs[idx - 1]
            f2, x2, y2 = obs[idx]
            if (f1 - f0) == 1 and (f2 - f1) == 1:
                ax = (x2 - x1) - (x1 - x0)
                ay = (y2 - y1) - (y1 - y0)
                accels.append(math.hypot(ax, ay))

    avg_duration = (sum(durations) / unique_ids) if unique_ids > 0 else 0.0
    trk_metrics.update(
        {
            "unique_ids": unique_ids,
            "id_excess": (
                max(0, unique_ids - expected_balls)
                if expected_balls is not None
                else None
            ),
            "avg_track_duration_frames": avg_duration,
            "avg_track_duration_ratio": avg_duration / total_frames,
            "id_gaps": id_gaps,
            "premature_ends": premature_ends,
            "id_interruptions": id_gaps + premature_ends,
        }
    )

    total_steps = len(step_speeds)
    smoothness = {
        "jump_threshold_px": jump_threshold_px,
        "total_steps": total_steps,
        "jump_count": jump_count,
        "jump_rate": (jump_count / total_steps) if total_steps > 0 else 0.0,
        "p95_step_px": percentile(step_speeds, 95.0) if step_speeds else 0.0,
        "max_step_px": max(step_speeds) if step_speeds else 0.0,
        "avg_accel_px": (sum(accels) / len(accels)) if accels else None,
    }

    avg_total = sum(total_ms) / total_frames
    timing = {
        "avg_detect_ms": sum(detect_ms) / total_frames,
        "p95_detect_ms": percentile(detect_ms, 95.0),
        "avg_track_ms": sum(track_ms) / total_frames,
        "p95_track_ms": percentile(track_ms, 95.0),
        "avg_total_ms": avg_total,
        "p95_total_ms": percentile(total_ms, 95.0),
        "effective_fps": (1000.0 / avg_total) if avg_total > 0 else None,
    }

    clip_result = {
        "name": clip_cfg["name"],
        "video": clip_cfg["video"],
        "expected_balls": expected_balls,
        "notes": clip_cfg.get("notes", ""),
        "meta": meta,
        "total_frames": total_frames,
        "detection": det_metrics,
        "tracking": trk_metrics,
        "smoothness": smoothness,
        "timing": timing,
    }
    return clip_result, total_ms


def compute_summary(
    clips: list[dict[str, Any]], all_frame_total_ms: list[float]
) -> dict[str, Any]:
    total_frames = sum(c["total_frames"] for c in clips)
    total_steps = sum(c["smoothness"]["total_steps"] for c in clips)
    total_jumps = sum(c["smoothness"]["jump_count"] for c in clips)

    weighted_detect_ms = (
        sum(c["timing"]["avg_detect_ms"] * c["total_frames"] for c in clips)
        / total_frames
        if total_frames > 0
        else 0.0
    )
    weighted_track_ms = (
        sum(c["timing"]["avg_track_ms"] * c["total_frames"] for c in clips)
        / total_frames
        if total_frames > 0
        else 0.0
    )
    weighted_total_ms = (
        sum(c["timing"]["avg_total_ms"] * c["total_frames"] for c in clips)
        / total_frames
        if total_frames > 0
        else 0.0
    )

    return {
        "num_clips": len(clips),
        "total_frames": total_frames,
        "det_exact_rate": mean_or_none(
            [c["detection"]["exact_count_rate"] for c in clips]
        ),
        "det_under_rate": mean_or_none(
            [c["detection"]["under_count_rate"] for c in clips]
        ),
        "det_over_rate": mean_or_none(
            [c["detection"]["over_count_rate"] for c in clips]
        ),
        "det_mae": mean_or_none([c["detection"]["count_mae"] for c in clips]),
        "track_exact_rate": mean_or_none(
            [c["tracking"]["exact_count_rate"] for c in clips]
        ),
        "track_under_rate": mean_or_none(
            [c["tracking"]["under_count_rate"] for c in clips]
        ),
        "track_over_rate": mean_or_none(
            [c["tracking"]["over_count_rate"] for c in clips]
        ),
        "track_mae": mean_or_none([c["tracking"]["count_mae"] for c in clips]),
        "unique_ids_total": sum(c["tracking"]["unique_ids"] for c in clips),
        "id_excess_total": sum_or_none(
            [c["tracking"]["id_excess"] for c in clips]
        ),
        "avg_track_duration_ratio": mean_or_none(
            [c["tracking"]["avg_track_duration_ratio"] for c in clips]
        ),
        "id_interruptions_total": sum(
            c["tracking"]["id_interruptions"] for c in clips
        ),
        "jump_count_total": total_jumps,
        "jump_rate": (total_jumps / total_steps) if total_steps > 0 else 0.0,
        "avg_accel_px": mean_or_none(
            [c["smoothness"]["avg_accel_px"] for c in clips]
        ),
        "avg_detect_ms": weighted_detect_ms,
        "avg_track_ms": weighted_track_ms,
        "avg_total_ms": weighted_total_ms,
        "p95_total_ms": percentile(all_frame_total_ms, 95.0),
        "effective_fps": (
            (1000.0 / weighted_total_ms) if weighted_total_ms > 0 else None
        ),
    }


def print_table(headers: list[str], rows: list[list[str]], right_align: set[int]) -> None:
    ansi_re = re.compile(r"\033\[[0-9;]*m")

    def visible_len(s: str) -> int:
        return len(ansi_re.sub("", s))

    def pad(s: str, width: int, align_right: bool) -> str:
        padding = max(0, width - visible_len(s))
        return (" " * padding + s) if align_right else (s + " " * padding)

    widths = [visible_len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], visible_len(cell))

    header_line = " | ".join(
        pad(h, widths[i], i in right_align) for i, h in enumerate(headers)
    )
    sep_line = "-+-".join("-" * w for w in widths)
    print(header_line)
    print(sep_line)
    for row in rows:
        print(
            " | ".join(
                pad(cell, widths[i], i in right_align)
                for i, cell in enumerate(row)
            )
        )


def print_run_report(result: dict[str, Any]) -> None:
    git = result.get("git", {})
    commit_str = git.get("commit") or "unknown"
    if git.get("dirty"):
        commit_str += " (dirty)"

    print(
        f"\n=== Evaluation Result: {result['name']} "
        f"[{result['timestamp']}] (git: {commit_str}) ==="
    )

    # Per-clip table
    headers = [
        "Clip",
        "N",
        "Frames",
        "Det Exact",
        "Trk Exact",
        "UniqID",
        "Excess",
        "Life%",
        "Interr",
        "Jumps",
        "Avg ms",
    ]
    rows: list[list[str]] = []
    for c in result["clips"]:
        rows.append(
            [
                c["name"],
                str(c["expected_balls"]) if c["expected_balls"] is not None else "-",
                str(c["total_frames"]),
                format_value(c["detection"]["exact_count_rate"], "pct"),
                format_value(c["tracking"]["exact_count_rate"], "pct"),
                format_value(c["tracking"]["unique_ids"], "int"),
                format_value(c["tracking"]["id_excess"], "int"),
                format_value(c["tracking"]["avg_track_duration_ratio"], "pct"),
                format_value(c["tracking"]["id_interruptions"], "int"),
                format_value(c["smoothness"]["jump_count"], "int"),
                format_value(c["timing"]["avg_total_ms"], "f2"),
            ]
        )
    print("\n[Per-Clip Health Check]")
    print_table(headers, rows, right_align=set(range(1, len(headers))))

    # Summary table
    summary = result["summary"]
    sum_rows = [
        [label, format_value(summary.get(key), fmt)]
        for key, label, _dir, fmt, _eps in SUMMARY_METRICS
    ]
    print("\n[Overall Summary]")
    print_table(["Metric", "Value"], sum_rows, right_align={1})


def print_comparison(
    baseline: dict[str, Any], candidate: dict[str, Any], per_clip: bool = True
) -> None:
    print(
        f"\n=== Comparison: {baseline['name']} ({baseline['timestamp']}) "
        f"-> {candidate['name']} ({candidate['timestamp']}) ==="
    )

    b_sum = baseline["summary"]
    c_sum = candidate["summary"]

    rows: list[list[str]] = []
    improved_cnt = 0
    regressed_cnt = 0
    for key, label, direction, fmt, eps in SUMMARY_METRICS:
        bv = b_sum.get(key)
        cv = c_sum.get(key)
        delta = (cv - bv) if (bv is not None and cv is not None) else None
        status, color = classify_delta(delta, direction, eps)
        if status == "IMPROVED":
            improved_cnt += 1
        elif status == "REGRESSED":
            regressed_cnt += 1
        status_cell = colorize(status, color) if color else status
        rows.append(
            [
                label,
                format_value(bv, fmt),
                format_value(cv, fmt),
                format_delta(delta, fmt),
                status_cell,
            ]
        )

    print("\n[Overall Diff]")
    print_table(
        ["Metric", "Baseline", "Candidate", "Delta", "Status"],
        rows,
        right_align={1, 2, 3},
    )
    print(
        f"Summary: {colorize(f'{improved_cnt} improved', '32')}, "
        f"{colorize(f'{regressed_cnt} regressed', '31')}"
    )

    if not per_clip:
        return

    b_clips = {c["name"]: c for c in baseline.get("clips", [])}
    c_clips = {c["name"]: c for c in candidate.get("clips", [])}
    common_names = [
        c["name"] for c in candidate.get("clips", []) if c["name"] in b_clips
    ]
    if not common_names:
        return

    print("\n[Per-Clip Diff]")
    for clip_name in common_names:
        bc = b_clips[clip_name]
        cc = c_clips[clip_name]
        clip_rows: list[list[str]] = []
        for dotted_key, label, direction, fmt, eps in CLIP_DIFF_METRICS:
            bv = get_nested(bc, dotted_key)
            cv = get_nested(cc, dotted_key)
            delta = (cv - bv) if (bv is not None and cv is not None) else None
            status, color = classify_delta(delta, direction, eps)
            status_cell = colorize(status, color) if color else status
            clip_rows.append(
                [
                    label,
                    format_value(bv, fmt),
                    format_value(cv, fmt),
                    format_delta(delta, fmt),
                    status_cell,
                ]
            )
        print(f"\n  Clip: {clip_name}")
        print_table(
            ["Metric", "Baseline", "Candidate", "Delta", "Status"],
            clip_rows,
            right_align={1, 2, 3},
        )


def resolve_result_path(ref: str, results_dir: Path) -> Path:
    direct = Path(ref)
    if direct.is_file():
        return direct

    if ref in ("baseline", "latest"):
        alias = results_dir / f"{ref}.json"
        if alias.is_file():
            return alias
        raise FileNotFoundError(
            f"No '{ref}' result found at {alias}. Run an evaluation first."
        )

    if not results_dir.is_dir():
        raise FileNotFoundError(f"Results directory does not exist: {results_dir}")

    # Match exact filename in results_dir
    candidate_file = results_dir / ref
    if candidate_file.is_file():
        return candidate_file
    if not ref.endswith(".json"):
        candidate_file = results_dir / f"{ref}.json"
        if candidate_file.is_file():
            return candidate_file

    # Search saved JSONs by run name (most recent first)
    matches: list[Path] = []
    for path in sorted(results_dir.glob("*.json"), reverse=True):
        if path.name in ("baseline.json", "latest.json"):
            continue
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("name") == ref:
                matches.append(path)
        except Exception:
            continue

    if matches:
        return matches[0]

    raise FileNotFoundError(
        f"Could not resolve result '{ref}' in {results_dir}."
    )


def load_result(ref: str, results_dir: Path) -> dict[str, Any]:
    path = resolve_result_path(ref, results_dir)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def cmd_run(args: argparse.Namespace) -> int:
    dataset_path = Path(args.dataset).resolve()
    if not dataset_path.is_file():
        print(
            f"Error: Dataset file not found: {dataset_path}\n"
            f"Tip: Copy {EVAL_DIR / 'dataset.example.json'} to {DEFAULT_DATASET} "
            "and list your recorded video clips.",
            file=sys.stderr,
        )
        return 1

    if args.build:
        build_dir = Path(args.build_dir).resolve()
        print(f"Building tracker_eval in {build_dir} ...")
        build_cmd = [
            "cmake",
            "--build",
            str(build_dir),
            "--target",
            "tracker_eval",
            f"-j{os.cpu_count() or 4}",
        ]
        res = subprocess.run(build_cmd)
        if res.returncode != 0:
            print("Error: C++ build failed.", file=sys.stderr)
            return res.returncode

    binary_path = Path(args.binary).resolve()
    if not binary_path.is_file():
        print(
            f"Error: tracker_eval binary not found: {binary_path}\n"
            "Run with --build or build manually with: "
            "cmake --build cpp/build --target tracker_eval",
            file=sys.stderr,
        )
        return 1

    with dataset_path.open("r", encoding="utf-8") as f:
        dataset = json.load(f)

    defaults = dataset.get("defaults", {})
    default_jump_px = float(defaults.get("jump_threshold_px", 80.0))
    clips_cfg = dataset.get("clips", [])
    if not clips_cfg:
        print(
            f"Error: No clips defined in {dataset_path}.",
            file=sys.stderr,
        )
        return 1

    if args.clips:
        wanted = set(args.clips)
        clips_cfg = [c for c in clips_cfg if c.get("name") in wanted]
        missing_names = wanted - {c.get("name") for c in clips_cfg}
        if missing_names:
            print(
                f"Error: Requested clip(s) not found in dataset: "
                f"{', '.join(sorted(missing_names))}",
                file=sys.stderr,
            )
            return 1

    # Validate all video files exist before running
    resolved_clips: list[tuple[dict[str, Any], Path]] = []
    missing_videos: list[str] = []
    for clip in clips_cfg:
        video_raw = clip.get("video", "")
        video_path = Path(video_raw)
        if not video_path.is_absolute():
            video_path = (dataset_path.parent / video_path).resolve()
        if not video_path.is_file():
            missing_videos.append(f"  - {clip.get('name', '?')}: {video_path}")
        resolved_clips.append((clip, video_path))

    if missing_videos:
        print(
            "Error: The following video file(s) were not found:\n"
            + "\n".join(missing_videos),
            file=sys.stderr,
        )
        return 1

    results_dir = Path(args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    now = dt.datetime.now()
    ts_file = now.strftime("%Y%m%d_%H%M%S")
    ts_human = now.strftime("%Y-%m-%d %H:%M:%S")
    run_name = args.name
    run_id = f"{ts_file}_{sanitize_name(run_name)}"

    # Load comparison baseline before overwriting latest.json
    compare_target: dict[str, Any] | None = None
    if args.compare:
        try:
            compare_target = load_result(args.compare, results_dir)
        except FileNotFoundError as exc:
            print(f"Warning: {exc}", file=sys.stderr)
    elif not args.no_compare and (results_dir / "baseline.json").is_file():
        compare_target = load_result("baseline", results_dir)

    clip_results: list[dict[str, Any]] = []
    all_frame_total_ms: list[float] = []

    temp_ctx = None
    if args.save_csv:
        work_root = results_dir / f"{run_id}_csv"
        work_root.mkdir(parents=True, exist_ok=True)
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix="tracker_eval_")
        work_root = Path(temp_ctx.name)

    try:
        for idx, (clip, video_path) in enumerate(resolved_clips, start=1):
            clip_name = clip["name"]
            clip_out_dir = work_root / sanitize_name(clip_name)
            clip_out_dir.mkdir(parents=True, exist_ok=True)

            cmd = [
                str(binary_path),
                "--input",
                str(video_path),
                "--out-dir",
                str(clip_out_dir),
            ]

            hsv_lower = (
                args.hsv_lower
                or format_hsv_arg(clip.get("hsv_lower"))
                or format_hsv_arg(defaults.get("hsv_lower"))
            )
            hsv_upper = (
                args.hsv_upper
                or format_hsv_arg(clip.get("hsv_upper"))
                or format_hsv_arg(defaults.get("hsv_upper"))
            )
            max_frames = args.max_frames or clip.get("max_frames")

            if hsv_lower:
                cmd.extend(["--hsv-lower", hsv_lower])
            if hsv_upper:
                cmd.extend(["--hsv-upper", hsv_upper])
            if max_frames:
                cmd.extend(["--max-frames", str(int(max_frames))])

            print(f"[{idx}/{len(resolved_clips)}] Running '{clip_name}' ({video_path.name}) ...")
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                print(
                    f"Error: tracker_eval failed on clip '{clip_name}' "
                    f"(exit {proc.returncode}):\n{proc.stderr}",
                    file=sys.stderr,
                )
                return proc.returncode

            clip_res, frame_ms = parse_clip_metrics(
                clip, clip_out_dir, default_jump_px
            )
            clip_results.append(clip_res)
            all_frame_total_ms.extend(frame_ms)
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()

    summary = compute_summary(clip_results, all_frame_total_ms)
    result_doc = {
        "schema_version": 1,
        "run_id": run_id,
        "name": run_name,
        "timestamp": ts_human,
        "git": get_git_info(),
        "dataset": str(dataset_path),
        "binary": str(binary_path),
        "summary": summary,
        "clips": clip_results,
    }

    out_json = results_dir / f"{run_id}.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(result_doc, f, indent=2, ensure_ascii=False)
        f.write("\n")

    shutil.copyfile(out_json, results_dir / "latest.json")
    if args.set_baseline:
        shutil.copyfile(out_json, results_dir / "baseline.json")

    print_run_report(result_doc)
    print(f"\nSaved result: {out_json}")
    if args.save_csv:
        print(f"Saved CSVs:   {work_root}")
    if args.set_baseline:
        print(f"Updated baseline: {results_dir / 'baseline.json'}")

    if compare_target is not None:
        print_comparison(compare_target, result_doc, per_clip=not args.summary_only)

    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir).resolve()
    try:
        baseline = load_result(args.baseline, results_dir)
        candidate = load_result(args.candidate, results_dir)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print_comparison(baseline, candidate, per_clip=not args.summary_only)
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir).resolve()
    if not results_dir.is_dir():
        print(f"No results found in {results_dir}.")
        return 0

    baseline_run_id: str | None = None
    baseline_path = results_dir / "baseline.json"
    if baseline_path.is_file():
        try:
            with baseline_path.open("r", encoding="utf-8") as f:
                baseline_run_id = json.load(f).get("run_id")
        except Exception:
            pass

    rows: list[list[str]] = []
    for path in sorted(results_dir.glob("*.json"), reverse=True):
        if path.name in ("baseline.json", "latest.json"):
            continue
        try:
            with path.open("r", encoding="utf-8") as f:
                d = json.load(f)
        except Exception:
            continue

        s = d.get("summary", {})
        tag = "*" if d.get("run_id") == baseline_run_id else ""
        git_commit = (d.get("git") or {}).get("commit") or "-"
        rows.append(
            [
                tag,
                d.get("name", path.stem),
                d.get("timestamp", "-"),
                git_commit,
                format_value(s.get("det_exact_rate"), "pct"),
                format_value(s.get("track_exact_rate"), "pct"),
                format_value(s.get("id_excess_total"), "int"),
                format_value(s.get("id_interruptions_total"), "int"),
                format_value(s.get("jump_count_total"), "int"),
                format_value(s.get("avg_total_ms"), "f2"),
                path.name,
            ]
        )

    if not rows:
        print(f"No saved runs in {results_dir}.")
        return 0

    print_table(
        [
            "Base",
            "Name",
            "Timestamp",
            "Git",
            "DetExact",
            "TrkExact",
            "ExcessID",
            "Interr",
            "Jumps",
            "Avg ms",
            "File",
        ],
        rows,
        right_align={4, 5, 6, 7, 8, 9},
    )
    return 0


def cmd_set_baseline(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir).resolve()
    try:
        src = resolve_result_path(args.target, results_dir)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    dst = results_dir / "baseline.json"
    if src.resolve() != dst.resolve():
        shutil.copyfile(src, dst)
    print(f"Baseline set to: {src.name} -> {dst}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ball tracking health-check evaluation & comparison tool"
    )
    parser.add_argument(
        "--results-dir",
        default=str(RESULTS_DIR),
        help=f"Directory for saved JSON results (default: {RESULTS_DIR})",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # run
    p_run = sub.add_parser("run", help="Run evaluation on dataset clips")
    p_run.add_argument(
        "--name", default="run", help="Experiment name (e.g. baseline, exp_v2)"
    )
    p_run.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET),
        help=f"Path to dataset JSON (default: {DEFAULT_DATASET})",
    )
    p_run.add_argument(
        "--binary",
        default=str(DEFAULT_BINARY),
        help=f"Path to tracker_eval binary (default: {DEFAULT_BINARY})",
    )
    p_run.add_argument(
        "--build",
        action="store_true",
        help="Build tracker_eval with CMake before running",
    )
    p_run.add_argument(
        "--build-dir",
        default=str(DEFAULT_BUILD_DIR),
        help=f"CMake build directory (default: {DEFAULT_BUILD_DIR})",
    )
    p_run.add_argument(
        "--clips",
        nargs="+",
        help="Run only the specified clip name(s) from dataset.json",
    )
    p_run.add_argument(
        "--compare",
        help="Compare against a saved run (name, 'baseline', 'latest', or JSON path)",
    )
    p_run.add_argument(
        "--no-compare",
        action="store_true",
        help="Disable automatic comparison against baseline.json",
    )
    p_run.add_argument(
        "--set-baseline",
        action="store_true",
        help="Save this run as baseline.json for future comparisons",
    )
    p_run.add_argument(
        "--summary-only",
        action="store_true",
        help="Hide per-clip diff tables during comparison",
    )
    p_run.add_argument(
        "--save-csv",
        action="store_true",
        help="Keep per-clip detections.csv/tracks.csv/frames.csv under results/",
    )
    p_run.add_argument("--hsv-lower", help="Override HSV lower bound as H,S,V")
    p_run.add_argument("--hsv-upper", help="Override HSV upper bound as H,S,V")
    p_run.add_argument(
        "--max-frames", type=int, help="Limit processed frames per clip"
    )
    p_run.set_defaults(func=cmd_run)

    # compare
    p_cmp = sub.add_parser("compare", help="Compare two saved evaluation runs")
    p_cmp.add_argument(
        "baseline", help="Baseline run (name, 'baseline', 'latest', or JSON path)"
    )
    p_cmp.add_argument(
        "candidate", help="Candidate run (name, 'latest', or JSON path)"
    )
    p_cmp.add_argument(
        "--summary-only",
        action="store_true",
        help="Show only the overall diff table",
    )
    p_cmp.set_defaults(func=cmd_compare)

    # list
    p_list = sub.add_parser("list", help="List saved evaluation runs")
    p_list.set_defaults(func=cmd_list)

    # set-baseline
    p_base = sub.add_parser(
        "set-baseline", help="Promote a saved run to baseline.json"
    )
    p_base.add_argument(
        "target", help="Run to promote (name, 'latest', or JSON path)"
    )
    p_base.set_defaults(func=cmd_set_baseline)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
