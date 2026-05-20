"""Create LLM close/wait labels for Echoa turn rows.

Input is the aggregate `turns.csv` produced by `ab_test_echoa_traces.py
--write-turns`. The reviewer is intentionally not shown Smart Turn
probabilities or A/B policy decisions.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = """You are reviewing turn-closing decisions for Echoa, a spoken German lesson.

Your job is to label whether the system should close the learner's turn now or keep listening.

Use label "close" when:
- the learner made a complete answer attempt, even if the wording or pronunciation is wrong;
- the learner asks for help, asks what to say, gives up, or speaks off-task;
- there is no expected learner response.

Use label "wait" when:
- the learner transcript is clearly only the beginning/prefix of the expected answer;
- the missing words are likely part of the same intended recitation, not a complete alternate attempt.

Do not mark "wait" just because the answer is incorrect. If it is a complete attempt that a tutor should assess or answer, mark "close".
Return only JSON.
"""

USER_TEMPLATE = """Review these Echoa turns. Return JSON in exactly this shape:
{{"reviews":[{{"id":1,"label":"close|wait","confidence":0.0,"category":"complete_attempt|partial_prefix|help_request|off_task|no_expected_response|unclear","reason":"short reason"}}]}}

Turns:
{turns_json}
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LLM-review Echoa close/wait turn labels.")
    parser.add_argument("--turns-csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--provider",
        choices=("export", "anthropic", "openai"),
        default="export",
        help="export writes review prompts without calling an API.",
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--dotenv", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--trace-name",
        default="",
        help="Fallback trace name if the input CSV does not contain a trace column.",
    )
    return parser.parse_args()


def load_dotenv(path: Path | None) -> None:
    if not path:
        return
    if not path.exists():
        raise FileNotFoundError(f"dotenv file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


def read_turns(path: Path, trace_name: str, limit: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            trace = row.get("trace") or trace_name
            if not trace:
                raise ValueError("input row is missing trace; pass --trace-name")
            rows.append(
                {
                    "trace": trace,
                    "turn_id": int(row["turn_id"]),
                    "expected_response": str(row.get("expected_response") or "True"),
                    "reference_text": row.get("reference_text") or "",
                    "student_text": row.get("student_text") or "",
                    "expected_word_count": row.get("expected_word_count") or "",
                    "transcript_word_count": row.get("transcript_word_count") or "",
                    "stt_hold_action": row.get("stt_hold_action") or "",
                    "stt_hold_reason": row.get("stt_hold_reason") or "",
                }
            )
            if limit > 0 and len(rows) >= limit:
                break
    return rows


def batches(items: list[dict[str, Any]], batch_size: int) -> list[list[dict[str, Any]]]:
    if batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    return [items[index : index + batch_size] for index in range(0, len(items), batch_size)]


def review_items(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    review_batch = []
    for idx, row in enumerate(batch, start=1):
        review_batch.append(
            {
                "id": idx,
                "trace": row["trace"],
                "turn_id": row["turn_id"],
                "expected_response": row["expected_response"],
                "expected_answer": row["reference_text"],
                "learner_transcript": row["student_text"],
                "expected_word_count": row["expected_word_count"],
                "transcript_word_count": row["transcript_word_count"],
            }
        )
    return review_batch


def prompt_for_batch(batch: list[dict[str, Any]]) -> str:
    return USER_TEMPLATE.format(
        turns_json=json.dumps(review_items(batch), ensure_ascii=False, indent=2)
    )


def extract_json(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start >= 0 and end > start:
            return json.loads(stripped[start : end + 1])
        raise


def call_anthropic(model: str, prompt: str) -> str:
    from anthropic import Anthropic

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set")
    client = Anthropic(api_key=api_key)
    message = client.messages.create(
        model=model,
        max_tokens=4096,
        temperature=0,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(block.text for block in message.content if getattr(block, "type", "") == "text")


def call_openai(model: str, prompt: str) -> str:
    from openai import OpenAI

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    client = OpenAI(api_key=api_key)
    response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0,
    )
    return response.output_text


def default_model(provider: str) -> str:
    env_model = os.environ.get("LLM_REVIEW_MODEL")
    if env_model:
        return env_model
    if provider == "anthropic":
        return "claude-sonnet-4-5-20250929"
    if provider == "openai":
        return "gpt-5.2"
    return "export-only"


def normalize_label(label: Any) -> str:
    normalized = str(label or "").strip().casefold()
    if normalized not in {"close", "wait"}:
        raise ValueError(f"invalid review label: {label!r}")
    return normalized


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    args = parse_args()
    load_dotenv(args.dotenv)

    turns_csv = args.turns_csv.resolve()
    out_path = args.out.resolve()
    if not turns_csv.exists():
        print(f"turns CSV not found: {turns_csv}", file=sys.stderr)
        return 2

    rows = read_turns(turns_csv, args.trace_name, args.limit)
    model = args.model or default_model(args.provider)

    if args.provider == "export":
        prompt_rows = []
        for batch_no, batch in enumerate(batches(rows, args.batch_size), start=1):
            prompt_rows.append(
                {
                    "batch": batch_no,
                    "model": model,
                    "system": SYSTEM_PROMPT,
                    "prompt": prompt_for_batch(batch),
                    "turn_keys": [
                        {"id": idx, "trace": row["trace"], "turn_id": row["turn_id"]}
                        for idx, row in enumerate(batch, start=1)
                    ],
                }
            )
        write_jsonl(out_path, prompt_rows)
        print(f"exported_prompts={len(prompt_rows)} out={out_path}")
        return 0

    label_rows: list[dict[str, Any]] = []
    for batch_no, batch in enumerate(batches(rows, args.batch_size), start=1):
        prompt = prompt_for_batch(batch)
        if args.provider == "anthropic":
            text = call_anthropic(model, prompt)
        elif args.provider == "openai":
            text = call_openai(model, prompt)
        else:
            raise ValueError(f"unsupported provider: {args.provider}")

        parsed = extract_json(text)
        reviews = parsed.get("reviews")
        if not isinstance(reviews, list):
            raise ValueError(f"batch {batch_no}: response missing reviews array")

        by_id = {int(review["id"]): review for review in reviews}
        for idx, row in enumerate(batch, start=1):
            review = by_id.get(idx)
            if not review:
                raise ValueError(f"batch {batch_no}: missing review id {idx}")
            label_rows.append(
                {
                    "trace": row["trace"],
                    "turn_id": row["turn_id"],
                    "label": normalize_label(review.get("label")),
                    "confidence": review.get("confidence", ""),
                    "category": review.get("category", ""),
                    "reason": review.get("reason", ""),
                    "review_provider": args.provider,
                    "review_model": model,
                }
            )
        print(f"reviewed_batch={batch_no} turns={len(batch)}")

    write_jsonl(out_path, label_rows)
    print(f"labels={len(label_rows)} out={out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
