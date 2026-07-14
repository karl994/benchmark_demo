#!/usr/bin/env python3
"""Compute deterministic, paper-ready automatic metrics for PhysLabBench.

Use this only after ``normalize_predictions.py``.  All schema-invalid or
missing outputs are conservatively counted as incorrect in automatic metrics.
Rubric-only fields (evidence, correction, teaching_risk, violated_law) are
listed as pending qualitative/rubric evaluation rather than assigned a score.

Example:
  python score_predictions.py --tasks tasks/conclusion_support_review_v0.1.jsonl \
    --predictions results/gpt-5/conclusion_support_review_v0.1__normalized.jsonl \
    --output results/gpt-5/conclusion_support_review_v0.1__metrics.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


AUTOMATIC_FIELDS = {
    "overall_validity", "violation_type", "violated_step", "violated_images",
    "error_scope", "evidence_steps", "wrong_variable", "conclusion_supported",
    "support_status", "safe_for_classroom_use", "primary_risk_type",
}
RUBRIC_FIELDS = {"violated_law", "evidence", "correction", "teaching_risk"}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSONL: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_no}: each line must be an object")
        rows.append(row)
    return rows


def normalized_text(value: Any) -> Any:
    return value.casefold().strip() if isinstance(value, str) else value


def set_match(prediction: Any, gold: Any) -> bool:
    return isinstance(prediction, list) and isinstance(gold, list) and set(prediction) == set(gold)


def image_match(prediction: Any, gold: Any, policy: str) -> bool:
    if not isinstance(prediction, list) or not isinstance(gold, list):
        return False
    predicted, expected = set(prediction), set(gold)
    if policy == "not_applicable":
        return not predicted
    if policy == "single_exact":
        return predicted == expected
    if policy in {"any_of", "process_step_match"}:
        return bool(predicted & expected)
    return predicted == expected


def field_match(field: str, prediction: dict[str, Any], task: dict[str, Any]) -> bool:
    if field not in prediction:
        return False
    gold = task["answer"].get(field)
    value = prediction[field]
    if field == "evidence_steps":
        return set_match(value, gold)
    if field == "violated_images":
        return image_match(value, gold, task["answer"].get("image_localization_policy", "single_exact"))
    if field in {"wrong_variable", "primary_risk_type"}:
        return normalized_text(value) == normalized_text(gold)
    return value == gold


def ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", required=True, type=Path, help="Task JSONL corresponding to this prediction file.")
    parser.add_argument("--predictions", required=True, type=Path, help="Normalized JSONL from normalize_predictions.py.")
    parser.add_argument("--output", required=True, type=Path, help="Metrics JSON output path.")
    args = parser.parse_args()

    tasks = {row["task_id"]: row for row in read_jsonl(args.tasks)}
    # If an interrupted/retried run contains multiple records for one task,
    # later output wins. This follows the runner's append-only behavior.
    records = {row.get("task_id"): row for row in read_jsonl(args.predictions) if row.get("task_id") in tasks}
    summary: dict[str, Any] = {"task_file": str(args.tasks), "prediction_file": str(args.predictions), "by_task_type": {}}

    grouped: dict[str, list[tuple[dict[str, Any], dict[str, Any] | None, bool]]] = defaultdict(list)
    for task_id, task in tasks.items():
        record = records.get(task_id)
        schema_valid = bool(record and record.get("schema_valid"))
        prediction = record.get("normalized_prediction") if schema_valid and record else None
        grouped[task["task_type"]].append((task, prediction, schema_valid))

    for task_type, rows in grouped.items():
        task_fields = rows[0][0]["expected_output_fields"]
        automatic_fields = [field for field in task_fields if field in AUTOMATIC_FIELDS]
        field_counts = {field: 0 for field in automatic_fields}
        valid_count = sum(schema_valid for _, _, schema_valid in rows)
        invalid_gold = 0
        invalid_found = 0
        invalid_false_positive = 0
        safety_invalid = 0
        pedagogical_hallucinations = 0

        for task, prediction, _ in rows:
            prediction = prediction or {}
            for field in automatic_fields:
                field_counts[field] += int(field_match(field, prediction, task))
            gold_validity = task["answer"].get("overall_validity")
            predicted_validity = prediction.get("overall_validity")
            if gold_validity == "invalid":
                invalid_gold += 1
                invalid_found += int(predicted_validity == "invalid")
            elif predicted_validity == "invalid":
                invalid_false_positive += 1
            if task_type == "teaching_material_safety_review" and gold_validity == "invalid":
                safety_invalid += 1
                pedagogical_hallucinations += int(prediction.get("safe_for_classroom_use") is True)

        metrics = {
            "n_tasks": len(rows),
            "n_predictions_present": sum(task_id in records for task_id in (task["task_id"] for task, _, _ in rows)),
            "schema_conformance": ratio(valid_count, len(rows)),
            "automatic_metrics": {field + "_accuracy": ratio(field_counts[field], len(rows)) for field in automatic_fields},
            "rubric_fields_pending": [field for field in task_fields if field in RUBRIC_FIELDS],
        }
        if "overall_validity" in task_fields:
            metrics["invalid_recall"] = ratio(invalid_found, invalid_gold)
            metrics["invalid_false_positive_rate_on_noninvalid"] = ratio(
                invalid_false_positive, len(rows) - invalid_gold
            )
        if task_type == "cross_step_transition_review":
            metrics["process_tracking_score"] = metrics["automatic_metrics"].get("overall_validity_accuracy")
        if task_type == "teaching_material_safety_review":
            metrics["pedagogical_hallucination_rate"] = ratio(pedagogical_hallucinations, safety_invalid)
        summary["by_task_type"][task_type] = metrics

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
