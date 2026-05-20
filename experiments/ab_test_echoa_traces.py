"""Offline A/B test for Echoa Smart Turn policies.

A is baseline Smart Turn: close when the selected Smart Turn probability is
above the threshold.

B is baseline Smart Turn plus a target-aware gate: if A wants to close but the
transcript is clearly a partial answer against the expected phrase, wait.

The "desired" label is still heuristic unless the input traces have been
human-labelled. Treat this as policy impact analysis first, accuracy analysis
second.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import re
import sys
from pathlib import Path
from typing import Any

from evaluate_echoa_traces import (
    SmartTurnScorer,
    auto_model_path,
    build_rows,
    confusion,
    find_audio_by_turn_id,
    parse_turn_records,
)

TRACE_RE = re.compile(r"^(?P<lesson>L\d+)_(?P<stamp>\d{8}-\d{6})_events\.jsonl$")
AUDIO_DIR_RE = re.compile(r"^(?P<lesson>L\d+)_(?P<stamp>\d{8}-\d{6})$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="A/B test Smart Turn policies over Echoa traces.")
    parser.add_argument("--logs-root", type=Path, required=True)
    parser.add_argument("--pattern", default="L1_*_events.jsonl")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs") / "ab")
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--coverage-threshold", type=float, default=0.85)
    parser.add_argument("--gate-coverage-threshold", type=float, default=0.85)
    parser.add_argument("--audio-window-sec", type=int, default=180)
    parser.add_argument("--max-traces", type=int, default=10)
    parser.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="Optional LLM/human labels CSV or JSONL with trace, turn_id, label=close|wait.",
    )
    parser.add_argument(
        "--oldest-first",
        action="store_true",
        help="Process oldest traces first. Default is newest first.",
    )
    parser.add_argument("--no-infer", action="store_true")
    parser.add_argument("--include-unexpected", action="store_true")
    parser.add_argument(
        "--write-turns",
        action="store_true",
        help="Write aggregate per-turn CSV in addition to summary and flips.",
    )
    return parser.parse_args()


def parse_stamp(stamp: str) -> dt.datetime:
    return dt.datetime.strptime(stamp, "%Y%m%d-%H%M%S")


def trace_sort_key(path: Path) -> dt.datetime:
    match = TRACE_RE.match(path.name)
    if not match:
        return dt.datetime.min
    return parse_stamp(match.group("stamp"))


def wav_count(audio_dir: Path) -> int:
    return sum(1 for _ in audio_dir.glob("turn_*.wav"))


def find_audio_dir(
    *,
    events_path: Path,
    logs_root: Path,
    expected_turns: int,
    audio_window_sec: int,
) -> Path | None:
    match = TRACE_RE.match(events_path.name)
    if not match:
        return None

    lesson = match.group("lesson")
    trace_time = parse_stamp(match.group("stamp"))
    audio_root = logs_root / "audio"
    if not audio_root.exists():
        return None

    candidates: list[tuple[int, int, int, Path]] = []
    for audio_dir in audio_root.glob(f"{lesson}_*"):
        if not audio_dir.is_dir():
            continue
        audio_match = AUDIO_DIR_RE.match(audio_dir.name)
        if not audio_match:
            continue
        audio_time = parse_stamp(audio_match.group("stamp"))
        delta = abs(int((audio_time - trace_time).total_seconds()))
        if delta > audio_window_sec:
            continue
        count = wav_count(audio_dir)
        if count <= 0:
            continue
        count_penalty = 0 if count == expected_turns else 1
        candidates.append((count_penalty, delta, abs(count - expected_turns), audio_dir))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[:3])
    return candidates[0][3]


def decision_value(row: dict[str, Any], key: str) -> bool | None:
    value = row.get(key)
    if value == "close":
        return True
    if value == "wait":
        return False
    return None


def accuracy(counts: dict[str, int]) -> float | None:
    known = counts["tp_close"] + counts["tn_wait"] + counts["fp_close"] + counts["fn_wait"]
    if known == 0:
        return None
    return (counts["tp_close"] + counts["tn_wait"]) / known


def normalized_confusion(rows: list[dict[str, Any]], decision_key: str) -> dict[str, int]:
    normalized = []
    for row in rows:
        copied = dict(row)
        copied[f"{decision_key}_bool"] = decision_value(row, decision_key)
        normalized.append(copied)
    return confusion(normalized, f"{decision_key}_bool")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return

    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_labels(path: Path | None) -> dict[tuple[str, int], dict[str, Any]]:
    if path is None:
        return {}
    resolved = path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"labels file not found: {resolved}")

    labels: dict[tuple[str, int], dict[str, Any]] = {}
    if resolved.suffix.lower() == ".jsonl":
        import json

        with resolved.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                trace = str(record.get("trace") or "")
                turn_id = int(record["turn_id"])
                label = str(record.get("label") or record.get("desired") or "").casefold()
                if label not in {"close", "wait"}:
                    raise ValueError(f"{resolved}:{line_no}: invalid label {label!r}")
                labels[(trace, turn_id)] = record
        return labels

    with resolved.open("r", newline="", encoding="utf-8") as handle:
        for line_no, record in enumerate(csv.DictReader(handle), start=2):
            trace = str(record.get("trace") or "")
            turn_id = int(record["turn_id"])
            label = str(record.get("label") or record.get("desired") or "").casefold()
            if label not in {"close", "wait"}:
                raise ValueError(f"{resolved}:{line_no}: invalid label {label!r}")
            labels[(trace, turn_id)] = record
    return labels


def apply_external_labels(
    *,
    rows: list[dict[str, Any]],
    labels: dict[tuple[str, int], dict[str, Any]],
    trace_name: str,
) -> tuple[int, int]:
    if not labels:
        for row in rows:
            row["label_source"] = "heuristic"
        return 0, 0

    applied = 0
    missing = 0
    for row in rows:
        label_record = labels.get((trace_name, int(row["turn_id"])))
        if not label_record:
            missing += 1
            row["label_source"] = "missing-external-label"
            continue
        label = str(label_record.get("label") or label_record.get("desired") or "").casefold()
        is_close = label == "close"
        row["heuristic_desired_close"] = is_close
        row["heuristic_desired"] = label
        reason = str(label_record.get("reason") or label_record.get("category") or "")
        row["heuristic_reason"] = f"external-label:{reason}" if reason else "external-label"
        row["label_source"] = str(label_record.get("review_model") or "external")
        row["label_confidence"] = str(label_record.get("confidence") or "")
        applied += 1
    return applied, missing


def summarize_trace(
    *,
    events_path: Path,
    audio_dir: Path | None,
    rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    baseline_counts = normalized_confusion(rows, "base_decision")
    candidate_counts = normalized_confusion(rows, "target_gate_decision")
    baseline_accuracy = accuracy(baseline_counts)
    candidate_accuracy = accuracy(candidate_counts)

    flips: list[dict[str, Any]] = []
    for row in rows:
        baseline = decision_value(row, "base_decision")
        candidate = decision_value(row, "target_gate_decision")
        desired = row["heuristic_desired_close"]
        if baseline == candidate:
            continue
        helpful = baseline != desired and candidate == desired
        harmful = baseline == desired and candidate != desired
        flips.append(
            {
                "trace": events_path.name,
                "audio_dir": str(audio_dir or ""),
                "turn_id": row["turn_id"],
                "baseline": row["base_decision"],
                "candidate": row["target_gate_decision"],
                "heuristic_desired": row["heuristic_desired"],
                "helpful": helpful,
                "harmful": harmful,
                "model_probability": row["model_probability"],
                "logged_smart_turn_probability": row["logged_smart_turn_probability"],
                "expected_coverage": row["expected_coverage"],
                "transcript_coverage": row["transcript_coverage"],
                "heuristic_reason": row["heuristic_reason"],
                "student_text": row["student_text"],
                "reference_text": row["reference_text"],
                "stt_hold_action": row["stt_hold_action"],
                "stt_hold_reason": row["stt_hold_reason"],
                "stt_hold_elapsed_ms": row["stt_hold_elapsed_ms"],
                "audio_path": row["audio_path"],
            }
        )

    summary = {
        "trace": events_path.name,
        "audio_dir": str(audio_dir or ""),
        "turns": len(rows),
        "baseline_accuracy": round(baseline_accuracy, 4) if baseline_accuracy is not None else "",
        "candidate_accuracy": round(candidate_accuracy, 4) if candidate_accuracy is not None else "",
        "accuracy_delta": round(candidate_accuracy - baseline_accuracy, 4)
        if baseline_accuracy is not None and candidate_accuracy is not None
        else "",
        "baseline_tp_close": baseline_counts["tp_close"],
        "baseline_tn_wait": baseline_counts["tn_wait"],
        "baseline_fp_close": baseline_counts["fp_close"],
        "baseline_fn_wait": baseline_counts["fn_wait"],
        "candidate_tp_close": candidate_counts["tp_close"],
        "candidate_tn_wait": candidate_counts["tn_wait"],
        "candidate_fp_close": candidate_counts["fp_close"],
        "candidate_fn_wait": candidate_counts["fn_wait"],
        "flips_to_wait": sum(
            1 for row in flips if row["baseline"] == "close" and row["candidate"] == "wait"
        ),
        "helpful_flips": sum(1 for row in flips if row["helpful"]),
        "harmful_flips": sum(1 for row in flips if row["harmful"]),
    }
    return summary, flips


def aggregate_counts(summaries: list[dict[str, Any]], prefix: str) -> dict[str, int]:
    return {
        "tp_close": sum(int(summary[f"{prefix}_tp_close"]) for summary in summaries),
        "tn_wait": sum(int(summary[f"{prefix}_tn_wait"]) for summary in summaries),
        "fp_close": sum(int(summary[f"{prefix}_fp_close"]) for summary in summaries),
        "fn_wait": sum(int(summary[f"{prefix}_fn_wait"]) for summary in summaries),
        "unknown": 0,
    }


def main() -> int:
    args = parse_args()
    logs_root = args.logs_root.resolve()
    out_dir = args.out_dir.resolve()

    if not logs_root.exists():
        print(f"logs root not found: {logs_root}", file=sys.stderr)
        return 2

    model_path = auto_model_path(args.model_path)
    scorer = None
    if not args.no_infer:
        if not model_path or not model_path.exists():
            print(
                "Smart Turn model not found. Pass --model-path, set SMART_TURN_MODEL_PATH, "
                "or use --no-infer.",
                file=sys.stderr,
            )
            return 2
        scorer = SmartTurnScorer(model_path)

    traces = sorted(logs_root.glob(args.pattern), key=trace_sort_key, reverse=not args.oldest_first)
    if args.max_traces > 0:
        traces = traces[: args.max_traces]

    summaries: list[dict[str, Any]] = []
    all_flips: list[dict[str, Any]] = []
    all_turn_rows: list[dict[str, Any]] = []
    labels = load_labels(args.labels)
    total_labels_applied = 0
    total_labels_missing = 0

    for events_path in traces:
        records = parse_turn_records(events_path, include_unexpected=args.include_unexpected)
        if not records:
            continue

        audio_dir = find_audio_dir(
            events_path=events_path,
            logs_root=logs_root,
            expected_turns=len(records),
            audio_window_sec=args.audio_window_sec,
        )
        audio_by_turn_id = find_audio_by_turn_id(audio_dir) if audio_dir else {}

        rows = build_rows(
            records=records,
            audio_by_turn_id=audio_by_turn_id,
            scorer=scorer,
            threshold=args.threshold,
            coverage_threshold=args.coverage_threshold,
            gate_coverage_threshold=args.gate_coverage_threshold,
        )
        for row in rows:
            row["trace"] = events_path.name
            row["audio_dir"] = str(audio_dir or "")

        labels_applied, labels_missing = apply_external_labels(
            rows=rows,
            labels=labels,
            trace_name=events_path.name,
        )
        total_labels_applied += labels_applied
        total_labels_missing += labels_missing

        summary, flips = summarize_trace(events_path=events_path, audio_dir=audio_dir, rows=rows)
        summary["label_source"] = "external" if labels else "heuristic"
        summary["labels_applied"] = labels_applied
        summary["labels_missing"] = labels_missing
        summaries.append(summary)
        all_flips.extend(flips)
        if args.write_turns:
            all_turn_rows.extend(rows)

        trace_csv = out_dir / "traces" / f"{events_path.stem}.csv"
        write_csv(trace_csv, [{k: v for k, v in row.items() if k != "heuristic_desired_close"} for row in rows])

    write_csv(out_dir / "summary.csv", summaries)
    write_csv(out_dir / "flips.csv", all_flips)
    if args.write_turns:
        write_csv(
            out_dir / "turns.csv",
            [{k: v for k, v in row.items() if k != "heuristic_desired_close"} for row in all_turn_rows],
        )

    baseline_counts = aggregate_counts(summaries, "baseline") if summaries else None
    candidate_counts = aggregate_counts(summaries, "candidate") if summaries else None
    baseline_accuracy = accuracy(baseline_counts) if baseline_counts else None
    candidate_accuracy = accuracy(candidate_counts) if candidate_counts else None

    print(f"traces={len(summaries)} turns={sum(int(summary['turns']) for summary in summaries)}")
    print(f"out_dir={out_dir}")
    print(
        f"label_source={'external' if labels else 'heuristic'} "
        f"labels_applied={total_labels_applied} labels_missing={total_labels_missing}"
    )
    print(f"baseline={baseline_counts} accuracy={baseline_accuracy:.4f}" if baseline_accuracy is not None else "baseline=none")
    print(
        f"candidate={candidate_counts} accuracy={candidate_accuracy:.4f}"
        if candidate_accuracy is not None
        else "candidate=none"
    )
    print(
        "flips_to_wait={} helpful={} harmful={}".format(
            sum(int(summary["flips_to_wait"]) for summary in summaries),
            sum(int(summary["helpful_flips"]) for summary in summaries),
            sum(int(summary["harmful_flips"]) for summary in summaries),
        )
    )
    if all_flips:
        print("first_flips:")
        for row in all_flips[:10]:
            print(
                f"  {row['trace']} turn={row['turn_id']} {row['baseline']}->{row['candidate']} "
                f"desired={row['heuristic_desired']} helpful={row['helpful']} "
                f"cov={row['expected_coverage']} student={row['student_text']!r} "
                f"ref={row['reference_text']!r}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
