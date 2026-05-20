"""Evaluate Smart Turn behavior against Echoa turn traces.

This script joins Echoa events JSONL files with collected per-turn WAV files,
re-scores each clip with a selected Smart Turn ONNX model, and writes a CSV
with transcript/reference coverage features. The generated "desired" label is
a heuristic for finding target-aware endpointing candidates; it is not a
human-reviewed ground truth label.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import unicodedata
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

MODEL_SAMPLE_RATE = 16_000
MAX_AUDIO_SECONDS = 8
DEFAULT_THRESHOLD = 0.5
DEFAULT_COVERAGE_THRESHOLD = 0.85
DEFAULT_GATE_COVERAGE_THRESHOLD = 0.85

TOKEN_RE = re.compile(r"[a-z0-9]+")
TURN_WAV_RE = re.compile(r"turn_(\d+)_.*\.wav$", re.IGNORECASE)
META_PATTERNS = (
    "what is",
    "what's",
    "phrase",
    "help",
    "repeat",
    "again",
    "how do",
    "what do",
    "supposed to say",
    "say it",
)


@dataclass
class TurnRecord:
    turn_id: int
    reference_text: str
    student_text: str
    expected_response: bool
    logged_smart_turn: str
    logged_smart_turn_probability: float | None
    phase_idx: int | None
    item_idx: int | None
    node: str
    speech_duration_ms: int | None
    turn_close_after_stt_ms: int | None
    stt_hold_action: str
    stt_hold_reason: str
    stt_hold_elapsed_ms: int | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score Echoa turn WAVs with Smart Turn and target-coverage heuristics."
    )
    parser.add_argument("--events-jsonl", type=Path, required=True)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Smart Turn ONNX path. Defaults to SMART_TURN_MODEL_PATH or the sibling Echoa venv model.",
    )
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument(
        "--coverage-threshold",
        type=float,
        default=DEFAULT_COVERAGE_THRESHOLD,
        help="Expected-text coverage used by the heuristic desired close/wait label.",
    )
    parser.add_argument(
        "--gate-coverage-threshold",
        type=float,
        default=DEFAULT_GATE_COVERAGE_THRESHOLD,
        help="Expected-text coverage candidate policy B requires before overriding close.",
    )
    parser.add_argument(
        "--no-infer",
        action="store_true",
        help="Skip ONNX inference and only evaluate logged probabilities plus text coverage.",
    )
    parser.add_argument(
        "--include-unexpected",
        action="store_true",
        help="Include rows where Echoa did not expect a student response.",
    )
    return parser.parse_args()


def normalize_text(text: str) -> str:
    text = text.casefold().replace("ß", "ss")
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(normalize_text(text))


def lcs_length(left: list[str], right: list[str]) -> int:
    if not left or not right:
        return 0

    prev = [0] * (len(right) + 1)
    for left_token in left:
        curr = [0] * (len(right) + 1)
        for idx, right_token in enumerate(right, start=1):
            if left_token == right_token:
                curr[idx] = prev[idx - 1] + 1
            else:
                curr[idx] = max(prev[idx], curr[idx - 1])
        prev = curr
    return prev[-1]


def is_prefix(transcript_tokens: list[str], expected_tokens: list[str]) -> bool:
    if not transcript_tokens or len(transcript_tokens) > len(expected_tokens):
        return False
    return expected_tokens[: len(transcript_tokens)] == transcript_tokens


def is_meta_request(text: str) -> bool:
    normalized = normalize_text(text)
    return any(pattern in normalized for pattern in META_PATTERNS)


def safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(result):
        return None
    return result


def safe_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_turn_records(events_jsonl: Path, include_unexpected: bool) -> list[TurnRecord]:
    records: list[TurnRecord] = []
    with events_jsonl.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{events_jsonl}:{line_no}: invalid JSON: {exc}") from exc

            if event.get("type") != "turn_latency":
                continue
            expected_response = bool(event.get("expectedResponse", True))
            if not expected_response and not include_unexpected:
                continue

            turn_id = safe_int(event.get("turnId"))
            if turn_id is None:
                continue

            records.append(
                TurnRecord(
                    turn_id=turn_id,
                    reference_text=str(event.get("referenceText") or ""),
                    student_text=str(event.get("studentText") or ""),
                    expected_response=expected_response,
                    logged_smart_turn=str(event.get("smartTurn") or ""),
                    logged_smart_turn_probability=safe_float(event.get("smartTurnProbability")),
                    phase_idx=safe_int(event.get("phaseIdx")),
                    item_idx=safe_int(event.get("itemIdx")),
                    node=str(event.get("node") or ""),
                    speech_duration_ms=safe_int(event.get("speechDurationMs")),
                    turn_close_after_stt_ms=safe_int(event.get("turnCloseAfterSttMs")),
                    stt_hold_action=str(event.get("sttHoldAction") or ""),
                    stt_hold_reason=str(event.get("sttHoldReason") or ""),
                    stt_hold_elapsed_ms=safe_int(event.get("sttHoldElapsedMs")),
                )
            )
    return sorted(records, key=lambda record: record.turn_id)


def find_audio_by_turn_id(audio_dir: Path) -> dict[int, Path]:
    audio_by_turn_id: dict[int, Path] = {}
    for path in sorted(audio_dir.glob("turn_*.wav")):
        match = TURN_WAV_RE.match(path.name)
        if not match:
            continue
        audio_by_turn_id[int(match.group(1))] = path
    return audio_by_turn_id


def read_wav(path: Path) -> tuple[np.ndarray, int, float]:
    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        frame_count = wav_file.getnframes()
        raw = wav_file.readframes(frame_count)

    if sample_width != 2:
        raise ValueError(f"{path}: expected 16-bit PCM WAV, got sample width {sample_width}")

    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    duration_s = len(audio) / sample_rate if sample_rate else 0.0
    return audio, sample_rate, duration_s


def resample_if_needed(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate == MODEL_SAMPLE_RATE:
        return audio

    try:
        from scipy.signal import resample_poly
    except ImportError as exc:
        raise RuntimeError(
            f"Audio sample rate is {sample_rate}; install scipy or provide 16 kHz WAVs."
        ) from exc

    divisor = math.gcd(sample_rate, MODEL_SAMPLE_RATE)
    up = MODEL_SAMPLE_RATE // divisor
    down = sample_rate // divisor
    return resample_poly(audio, up, down).astype(np.float32)


def prepare_audio(audio: np.ndarray) -> np.ndarray:
    max_samples = MAX_AUDIO_SECONDS * MODEL_SAMPLE_RATE
    if len(audio) > max_samples:
        return audio[-max_samples:]
    if len(audio) < max_samples:
        return np.pad(audio, (max_samples - len(audio), 0), mode="constant")
    return audio


class SmartTurnScorer:
    def __init__(self, model_path: Path):
        import onnxruntime as ort
        from transformers import WhisperFeatureExtractor

        session_options = ort.SessionOptions()
        session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session_options.inter_op_num_threads = 1
        session_options.intra_op_num_threads = 1
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._feature_extractor = WhisperFeatureExtractor(chunk_length=MAX_AUDIO_SECONDS)
        self._session = ort.InferenceSession(str(model_path), sess_options=session_options)

    def score(self, audio: np.ndarray) -> float:
        prepared = prepare_audio(audio)
        inputs = self._feature_extractor(
            prepared,
            sampling_rate=MODEL_SAMPLE_RATE,
            return_tensors="np",
            padding="max_length",
            max_length=MAX_AUDIO_SECONDS * MODEL_SAMPLE_RATE,
            truncation=True,
            do_normalize=True,
        )
        input_features = inputs.input_features.squeeze(0).astype(np.float32)
        input_features = np.expand_dims(input_features, axis=0)
        outputs = self._session.run(None, {"input_features": input_features})
        return float(outputs[0][0].item())


def auto_model_path(explicit_model_path: Path | None) -> Path | None:
    if explicit_model_path:
        return explicit_model_path

    env_path = os.environ.get("SMART_TURN_MODEL_PATH")
    if env_path:
        return Path(env_path)

    repo_root = Path(__file__).resolve().parents[1]
    sibling_echoa_model = (
        repo_root.parent
        / "echoa"
        / "voice"
        / ".venv"
        / "Lib"
        / "site-packages"
        / "pipecat"
        / "audio"
        / "turn"
        / "smart_turn"
        / "data"
        / "smart-turn-v3.2-cpu.onnx"
    )
    if sibling_echoa_model.exists():
        return sibling_echoa_model

    return None


def heuristic_desired_close(
    *,
    expected_response: bool,
    expected_tokens: list[str],
    transcript_tokens: list[str],
    expected_coverage: float,
    prefix: bool,
    meta_request: bool,
    coverage_threshold: float,
) -> tuple[bool, str]:
    if not expected_response:
        return True, "unexpected-response"
    if meta_request:
        return True, "meta-request"
    if not expected_tokens:
        return True, "no-reference"
    if not transcript_tokens:
        return False, "empty-transcript"
    if expected_coverage >= coverage_threshold:
        return True, "coverage-ok"

    missing_words = len(expected_tokens) - len(transcript_tokens)
    if prefix and missing_words > 0:
        return False, "strict-prefix-missing-words"
    if len(expected_tokens) >= 5 and missing_words > 0:
        return False, "long-reference-low-coverage"
    return True, "close-by-default"


def target_gate_policy_decision(
    *,
    base_decision: bool | None,
    expected_response: bool,
    expected_tokens: list[str],
    transcript_tokens: list[str],
    expected_coverage: float,
    prefix: bool,
    meta_request: bool,
    gate_coverage_threshold: float,
) -> bool | None:
    """Candidate B policy: Smart Turn plus target-aware transcript override."""
    if base_decision is None:
        return None
    if not expected_response or meta_request or not expected_tokens:
        return True
    if not transcript_tokens:
        return base_decision
    if expected_coverage >= gate_coverage_threshold:
        return True

    missing_words = len(expected_tokens) - len(transcript_tokens)
    if base_decision and prefix and missing_words > 0:
        return False
    return base_decision


def decision_from_probability(probability: float | None, threshold: float) -> bool | None:
    if probability is None:
        return None
    return probability > threshold


def bool_label(value: bool | None) -> str:
    if value is None:
        return ""
    return "close" if value else "wait"


def confusion(rows: Iterable[dict[str, Any]], decision_key: str) -> dict[str, int]:
    counts = {"tp_close": 0, "tn_wait": 0, "fp_close": 0, "fn_wait": 0, "unknown": 0}
    for row in rows:
        desired = row["heuristic_desired_close"]
        decision = row[decision_key]
        if decision is None:
            counts["unknown"] += 1
        elif decision and desired:
            counts["tp_close"] += 1
        elif not decision and not desired:
            counts["tn_wait"] += 1
        elif decision and not desired:
            counts["fp_close"] += 1
        else:
            counts["fn_wait"] += 1
    return counts


def build_rows(
    records: list[TurnRecord],
    audio_by_turn_id: dict[int, Path],
    scorer: SmartTurnScorer | None,
    threshold: float,
    coverage_threshold: float,
    gate_coverage_threshold: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        expected_tokens = tokens(record.reference_text)
        transcript_tokens = tokens(record.student_text)
        lcs_words = lcs_length(transcript_tokens, expected_tokens)
        expected_coverage = lcs_words / len(expected_tokens) if expected_tokens else 0.0
        transcript_coverage = lcs_words / len(transcript_tokens) if transcript_tokens else 0.0
        prefix = is_prefix(transcript_tokens, expected_tokens)
        meta_request = is_meta_request(record.student_text)
        desired_close, desired_reason = heuristic_desired_close(
            expected_response=record.expected_response,
            expected_tokens=expected_tokens,
            transcript_tokens=transcript_tokens,
            expected_coverage=expected_coverage,
            prefix=prefix,
            meta_request=meta_request,
            coverage_threshold=coverage_threshold,
        )

        audio_path = audio_by_turn_id.get(record.turn_id)
        audio_duration_s: float | None = None
        model_probability: float | None = None
        audio_error = ""

        if audio_path and scorer:
            try:
                audio, sample_rate, audio_duration_s = read_wav(audio_path)
                audio = resample_if_needed(audio, sample_rate)
                model_probability = scorer.score(audio)
            except Exception as exc:  # noqa: BLE001 - evaluator should report per-row failures.
                audio_error = str(exc)
        elif audio_path:
            try:
                _, _, audio_duration_s = read_wav(audio_path)
            except Exception as exc:  # noqa: BLE001
                audio_error = str(exc)

        logged_decision = decision_from_probability(record.logged_smart_turn_probability, threshold)
        model_decision = decision_from_probability(model_probability, threshold)
        base_decision = model_decision if model_decision is not None else logged_decision
        target_gate_decision = None
        if base_decision is not None:
            target_gate_decision = target_gate_policy_decision(
                base_decision=base_decision,
                expected_response=record.expected_response,
                expected_tokens=expected_tokens,
                transcript_tokens=transcript_tokens,
                expected_coverage=expected_coverage,
                prefix=prefix,
                meta_request=meta_request,
                gate_coverage_threshold=gate_coverage_threshold,
            )

        rows.append(
            {
                "turn_id": record.turn_id,
                "audio_path": str(audio_path or ""),
                "audio_duration_s": round(audio_duration_s, 3) if audio_duration_s is not None else "",
                "reference_text": record.reference_text,
                "student_text": record.student_text,
                "expected_response": record.expected_response,
                "phase_idx": record.phase_idx if record.phase_idx is not None else "",
                "item_idx": record.item_idx if record.item_idx is not None else "",
                "node": record.node,
                "expected_word_count": len(expected_tokens),
                "transcript_word_count": len(transcript_tokens),
                "lcs_words": lcs_words,
                "expected_coverage": round(expected_coverage, 4),
                "transcript_coverage": round(transcript_coverage, 4),
                "is_strict_prefix": prefix,
                "is_meta_request": meta_request,
                "logged_smart_turn": record.logged_smart_turn,
                "logged_smart_turn_probability": record.logged_smart_turn_probability
                if record.logged_smart_turn_probability is not None
                else "",
                "logged_decision": bool_label(logged_decision),
                "model_probability": round(model_probability, 6)
                if model_probability is not None
                else "",
                "model_decision": bool_label(model_decision),
                "base_decision": bool_label(base_decision),
                "target_gate_decision": bool_label(target_gate_decision),
                "heuristic_desired": bool_label(desired_close),
                "heuristic_desired_close": desired_close,
                "heuristic_reason": desired_reason,
                "speech_duration_ms": record.speech_duration_ms
                if record.speech_duration_ms is not None
                else "",
                "turn_close_after_stt_ms": record.turn_close_after_stt_ms
                if record.turn_close_after_stt_ms is not None
                else "",
                "stt_hold_action": record.stt_hold_action,
                "stt_hold_reason": record.stt_hold_reason,
                "stt_hold_elapsed_ms": record.stt_hold_elapsed_ms
                if record.stt_hold_elapsed_ms is not None
                else "",
                "audio_error": audio_error,
            }
        )
    return rows


def write_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        out_path.write_text("", encoding="utf-8")
        return

    fieldnames = [key for key in rows[0].keys() if key != "heuristic_desired_close"]
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list[dict[str, Any]], out_path: Path) -> None:
    print(f"rows={len(rows)}")
    print(f"out={out_path}")
    if not rows:
        return

    model_scored = sum(1 for row in rows if row["model_probability"] != "")
    missing_audio = sum(1 for row in rows if not row["audio_path"])
    audio_errors = sum(1 for row in rows if row["audio_error"])
    print(f"model_scored={model_scored} missing_audio={missing_audio} audio_errors={audio_errors}")

    normalized_rows = []
    for row in rows:
        normalized = dict(row)
        normalized["logged_decision_bool"] = row["logged_decision"] == "close" if row["logged_decision"] else None
        normalized["model_decision_bool"] = row["model_decision"] == "close" if row["model_decision"] else None
        normalized["target_gate_decision_bool"] = (
            row["target_gate_decision"] == "close" if row["target_gate_decision"] else None
        )
        normalized_rows.append(normalized)

    print(f"logged_vs_heuristic={confusion(normalized_rows, 'logged_decision_bool')}")
    print(f"model_vs_heuristic={confusion(normalized_rows, 'model_decision_bool')}")
    print(f"target_gate_vs_heuristic={confusion(normalized_rows, 'target_gate_decision_bool')}")

    candidates = [
        row
        for row in rows
        if row["base_decision"] == "close" and row["heuristic_desired"] == "wait"
    ]
    if candidates:
        print("smart_turn_close_but_target_wait_candidates:")
        for row in candidates[:10]:
            prob = row["model_probability"] or row["logged_smart_turn_probability"]
            print(
                f"  turn={row['turn_id']} prob={prob} cov={row['expected_coverage']} "
                f"reason={row['heuristic_reason']} student={row['student_text']!r} "
                f"ref={row['reference_text']!r}"
            )


def main() -> int:
    args = parse_args()
    events_jsonl = args.events_jsonl.resolve()
    audio_dir = args.audio_dir.resolve()
    out_path = args.out.resolve()

    if not events_jsonl.exists():
        print(f"events JSONL not found: {events_jsonl}", file=sys.stderr)
        return 2
    if not audio_dir.exists():
        print(f"audio dir not found: {audio_dir}", file=sys.stderr)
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

    records = parse_turn_records(events_jsonl, include_unexpected=args.include_unexpected)
    audio_by_turn_id = find_audio_by_turn_id(audio_dir)
    rows = build_rows(
        records=records,
        audio_by_turn_id=audio_by_turn_id,
        scorer=scorer,
        threshold=args.threshold,
        coverage_threshold=args.coverage_threshold,
        gate_coverage_threshold=args.gate_coverage_threshold,
    )
    write_csv(rows, out_path)
    print_summary(rows, out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
