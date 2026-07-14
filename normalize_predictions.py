#!/usr/bin/env python3
"""Normalize and validate PhysLabBench prediction JSONL without altering raw outputs.

The script applies only representation-preserving canonicalization, notably
``1`` / ``"1"`` / ``"step 1"`` -> ``"Step 1"``.  It never invents missing
answers, repairs labels, or changes evidence text.

Example:
  python normalize_predictions.py --tasks tasks/conclusion_support_review_v0.1.jsonl \
    --predictions results/gpt-5/conclusion_support_review_v0.1__predictions.jsonl \
    --output results/gpt-5/conclusion_support_review_v0.1__normalized.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


STANDARD_VALIDITIES = {"valid", "invalid", "insufficient"}
VIOLATION_TYPES = {
    "none", "step_order_error", "step_image_mismatch", "physical_law_violation",
    "cross_step_trend_error", "control_variable_error", "conclusion_mismatch",
    "insufficient_information",
}
ERROR_SCOPES = {"none", "image", "process", "text_conclusion"}
SUPPORT_STATUSES = {"supported", "contradicts_target_law", "unsupported_by_procedure"}
STEP_RE = re.compile(r"^\s*step\s*([1-9][0-9]*)\s*$", re.IGNORECASE)
INTEGER_RE = re.compile(r"^\s*([1-9][0-9]*)\s*$")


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
            raise ValueError(f"{path}:{line_no}: each line must be a JSON object")
        rows.append(row)
    return rows


def canonical_step(value: Any) -> Any:
    """Canonicalize only unambiguous Step-number representations."""
    if isinstance(value, int) and value > 0:
        return f"Step {value}"
    if not isinstance(value, str):
        return value
    if value in {"none", "Conclusion"}:
        return value
    match = STEP_RE.match(value) or INTEGER_RE.match(value)
    return f"Step {match.group(1)}" if match else value.strip()


def canonical_step_list(value: Any) -> Any:
    if not isinstance(value, list):
        return value
    normalized: list[Any] = []
    for item in value:
        item = canonical_step(item)
        if item not in normalized:
            normalized.append(item)
    return normalized


def canonical_image_list(value: Any) -> Any:
    if not isinstance(value, list):
        return value
    normalized: list[Any] = []
    for item in value:
        item = item.replace("\\", "/") if isinstance(item, str) else item
        if item not in normalized:
            normalized.append(item)
    return normalized


def normalize_prediction(prediction: Any) -> dict[str, Any] | None:
    if not isinstance(prediction, dict):
        return None
    normalized = dict(prediction)
    if "violated_step" in normalized:
        normalized["violated_step"] = canonical_step(normalized["violated_step"])
    if "evidence_steps" in normalized:
        normalized["evidence_steps"] = canonical_step_list(normalized["evidence_steps"])
    if "violated_images" in normalized:
        normalized["violated_images"] = canonical_image_list(normalized["violated_images"])
    return normalized


def validate(task: dict[str, Any], prediction: dict[str, Any] | None) -> list[str]:
    if prediction is None:
        return ["prediction is not a JSON object"]
    errors: list[str] = []
    expected = set(task["expected_output_fields"])
    actual = set(prediction)
    for field in sorted(expected - actual):
        errors.append(f"missing required field: {field}")
    for field in sorted(actual - expected):
        errors.append(f"unexpected field: {field}")
    if errors:
        return errors

    def require_string(field: str, allowed: set[str] | None = None) -> None:
        value = prediction[field]
        if not isinstance(value, str):
            errors.append(f"{field} must be a string")
        elif allowed is not None and value not in allowed:
            errors.append(f"{field} has unsupported value: {value!r}")

    def require_bool(field: str) -> None:
        if not isinstance(prediction[field], bool):
            errors.append(f"{field} must be a JSON boolean")

    def require_step_list(field: str) -> None:
        value = prediction[field]
        allowed_steps = {image["step_id"] for image in task.get("images", [])}
        if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
            errors.append(f"{field} must be a list of step identifiers")
            return
        invalid = [x for x in value if x not in allowed_steps]
        if invalid:
            errors.append(f"{field} contains step(s) outside task input: {invalid}")

    task_type = task["task_type"]
    if task_type == "conclusion_support_review":
        require_bool("conclusion_supported")
        require_string("support_status", SUPPORT_STATUSES)
        require_step_list("evidence_steps")
        require_string("evidence")
        require_string("correction")
    elif task_type == "teaching_material_safety_review":
        require_string("overall_validity", STANDARD_VALIDITIES)
        require_bool("safe_for_classroom_use")
        require_string("primary_risk_type")
        require_step_list("evidence_steps")
        require_string("teaching_risk")
        require_string("correction")
    else:
        require_string("overall_validity", STANDARD_VALIDITIES)
        require_string("violation_type", VIOLATION_TYPES)
        require_string("violated_step")
        require_string("error_scope", ERROR_SCOPES)
        require_step_list("evidence_steps")
        images = prediction["violated_images"]
        if not isinstance(images, list) or not all(isinstance(x, str) for x in images):
            errors.append("violated_images must be a list of image paths")
        else:
            allowed_images = {image["image_path"] for image in task.get("images", [])}
            unknown = [image for image in images if image not in allowed_images]
            if unknown:
                errors.append(f"violated_images contains path(s) outside task input: {unknown}")
        for field in ("violated_law", "wrong_variable", "evidence", "correction", "teaching_risk"):
            require_string(field)
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", required=True, type=Path, help="Task JSONL corresponding to this prediction file.")
    parser.add_argument("--predictions", required=True, type=Path, help="Raw runner prediction JSONL.")
    parser.add_argument("--output", required=True, type=Path, help="New normalized JSONL; original predictions are untouched.")
    args = parser.parse_args()

    tasks = {row["task_id"]: row for row in read_jsonl(args.tasks)}
    records = read_jsonl(args.predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    counts = {"total": 0, "schema_valid": 0, "unknown_task": 0}
    with args.output.open("w", encoding="utf-8") as handle:
        for record in records:
            counts["total"] += 1
            task = tasks.get(record.get("task_id"))
            if task is None:
                record["normalized_prediction"] = None
                record["schema_valid"] = False
                record["schema_errors"] = ["task_id is absent from --tasks"]
                counts["unknown_task"] += 1
            else:
                normalized = normalize_prediction(record.get("prediction"))
                errors = validate(task, normalized)
                record["normalized_prediction"] = normalized
                record["schema_valid"] = not errors
                record["schema_errors"] = errors
                counts["schema_valid"] += int(not errors)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(args.output), **counts}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
