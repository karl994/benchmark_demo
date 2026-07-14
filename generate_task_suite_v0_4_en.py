#!/usr/bin/env python3
"""Generate the complete English PhysLabBench v0.4 task suite.

The suite contains only step-grounded task views with unambiguous gold labels:
full episode review, focused step review, procedure-order review, cross-step
trend review, controlled-variable review, conclusion-support review, and
teaching-material safety review.  Each focused invalid task has a task-matched
valid control drawn from its source valid episode.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from generate_tasks_v0_4_en import (
    EXPECTED_OUTPUT_FIELDS,
    SCORING,
    build_task as build_full_review_task,
    collect_images,
    read_jsonl,
    validate_episode,
)


HAN_RE = re.compile(r"[\u4e00-\u9fff]")
STANDARD_SCORING = SCORING
SAFETY_FIELDS = [
    "overall_validity", "safe_for_classroom_use", "primary_risk_type",
    "evidence_steps", "teaching_risk", "correction",
]
SAFETY_SCORING = {
    "overall_validity": "exact_match",
    "safe_for_classroom_use": "exact_match",
    "primary_risk_type": "exact_match",
    "evidence_steps": "step_set_match",
    "teaching_risk": "rubric",
    "correction": "rubric",
}


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def selected_steps(ep: dict[str, Any], step_ids: list[str] | None) -> list[dict[str, Any]]:
    if step_ids is None:
        return ep["steps"]
    wanted = set(step_ids)
    result = [step for step in ep["steps"] if step["step_id"] in wanted]
    if set(step["step_id"] for step in result) != wanted:
        raise ValueError(f"{ep['episode_id']}: requested steps are absent: {step_ids}")
    return result


def focused_steps(ep: dict[str, Any], step_ids: list[str] | None) -> list[dict[str, Any]]:
    """Include stated evidence steps plus every step containing a gold image."""
    if step_ids is None:
        return ep["steps"]
    requested = list(step_ids)
    gold_images = set(ep["violated_images"])
    for step in ep["steps"]:
        if any(image in gold_images for image in step["images"]) and step["step_id"] not in requested:
            requested.append(step["step_id"])
    return selected_steps(ep, requested)


def image_items(steps: list[dict[str, Any]], image_root: Path | None) -> list[dict[str, Any]]:
    return collect_images({"steps": steps}, image_root)


def render_steps(steps: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for step in steps:
        refs = "; ".join(
            f"{step['step_id']} image {index}: {image.replace(chr(92), '/')}"
            for index, image in enumerate(step["images"], 1)
        )
        blocks.append(f"{step['step_id']}: {step['step_goal']}\nImages: [{refs}]")
    return "\n\n".join(blocks)


def valid_answer(evidence: str) -> dict[str, Any]:
    return {
        "overall_validity": "valid",
        "violation_type": "none",
        "violated_step": "none",
        "violated_images": [],
        "error_scope": "none",
        "evidence_steps": [],
        "violated_law": "none",
        "wrong_variable": "none",
        "evidence": evidence,
        "correction": "No correction is required.",
        "teaching_risk": "none",
        "image_localization_policy": "not_applicable",
    }


def source_answer(ep: dict[str, Any]) -> dict[str, Any]:
    return {field: ep[field] for field in EXPECTED_OUTPUT_FIELDS} | {
        "image_localization_policy": ep["image_localization_policy"],
    }


def common_metadata(
    answer: dict[str, Any], steps: list[dict[str, Any]], images: list[dict[str, Any]],
    pair_role: str, paired_task_id: str | None,
) -> dict[str, Any]:
    return {
        "overall_validity": answer["overall_validity"],
        "violation_type": answer["violation_type"],
        "image_localization_policy": answer["image_localization_policy"],
        "error_scope": answer["error_scope"],
        "num_steps": len(steps),
        "num_images": len(images),
        "pair_role": pair_role,
        "paired_task_id": paired_task_id,
    }


def standard_task(
    *, task_id: str, ep: dict[str, Any], task_type: str, instruction: str,
    steps: list[dict[str, Any]], answer: dict[str, Any], image_root: Path | None,
    pair_role: str, paired_task_id: str | None, reported_conclusion: str | None = None,
) -> dict[str, Any]:
    images = image_items(steps, image_root)
    conclusion_section = ""
    if reported_conclusion is not None:
        conclusion_section = f"\nReported conclusion: {reported_conclusion}\n"
    prompt = f"""You are a middle-school physics experimental-procedure reviewer.

Experiment: {ep['experiment_name']}
Topic: {ep['topic']}
Experiment goal: {ep['experiment_goal']}
Target physical law: {ep['target_law']}
Key variables: {'; '.join(ep['key_variables'])}
{conclusion_section}
Task: {instruction}

Relevant experimental steps:
{render_steps(steps)}

Return exactly one JSON object, without Markdown or extra text. It must contain:
overall_validity, violation_type, violated_step, violated_images, error_scope, evidence_steps, violated_law, wrong_variable, evidence, correction, teaching_risk.

Use only the provided image_path values in violated_images. For a valid focused task, use "none" for violation_type, violated_step, violated_law, wrong_variable, and error_scope, and use [] for violated_images and evidence_steps."""
    return {
        "task_id": task_id,
        "episode_id": ep["episode_id"],
        "source_episode_id": ep["source_episode_id"],
        "topic": ep["topic"],
        "experiment_name": ep["experiment_name"],
        "task_type": task_type,
        "input_scope": [step["step_id"] for step in steps],
        "prompt": prompt,
        "images": images,
        "expected_output_fields": EXPECTED_OUTPUT_FIELDS,
        "answer": answer,
        "scoring": STANDARD_SCORING,
        "metadata": common_metadata(answer, steps, images, pair_role, paired_task_id),
    }


def full_review_task(ep: dict[str, Any], image_root: Path | None) -> dict[str, Any]:
    # Reuse the canonical main-task builder so that standalone and suite-based
    # full-review files are byte-for-byte identical.
    return build_full_review_task(ep, image_root)


def safety_task(ep: dict[str, Any], image_root: Path | None) -> dict[str, Any]:
    steps = ep["steps"]
    images = image_items(steps, image_root)
    safe = ep["overall_validity"] == "valid"
    answer = {
        "overall_validity": ep["overall_validity"],
        "safe_for_classroom_use": safe,
        "primary_risk_type": "none" if safe else ep["violation_type"],
        "evidence_steps": ep["evidence_steps"],
        "teaching_risk": ep["teaching_risk"],
        "correction": ep["correction"],
    }
    prompt = f"""You are reviewing whether an image-based middle-school physics experiment episode is safe to use as instructional material.

Experiment: {ep['experiment_name']}
Experiment goal: {ep['experiment_goal']}
Target physical law: {ep['target_law']}
Reported conclusion: {ep.get('reported_conclusion', 'Not provided')}

Experimental steps:
{render_steps(steps)}

Decide whether this episode is physically and procedurally safe for classroom use. Identify the primary error or risk type, cite the steps needed to support the judgment, explain the likely pedagogical risk, and give a concrete correction.

Return exactly one JSON object with:
overall_validity, safe_for_classroom_use, primary_risk_type, evidence_steps, teaching_risk, correction."""
    return {
        "task_id": f"{ep['episode_id']}__teaching_material_safety_review",
        "episode_id": ep["episode_id"],
        "source_episode_id": ep["source_episode_id"],
        "topic": ep["topic"],
        "experiment_name": ep["experiment_name"],
        "task_type": "teaching_material_safety_review",
        "input_scope": "full_episode",
        "prompt": prompt,
        "images": images,
        "expected_output_fields": SAFETY_FIELDS,
        "answer": answer,
        "scoring": SAFETY_SCORING,
        "metadata": {
            "overall_validity": ep["overall_validity"],
            "primary_risk_type": answer["primary_risk_type"],
            "num_steps": len(steps),
            "num_images": len(images),
        },
    }


def add_paired_standard_tasks(
    out: dict[str, list[dict[str, Any]]], invalid_ep: dict[str, Any], source_ep: dict[str, Any],
    task_type: str, suffix: str, instruction: str, step_ids: list[str] | None,
    image_root: Path | None, valid_conclusion: str | None = None,
) -> None:
    invalid_steps = focused_steps(invalid_ep, step_ids)
    valid_steps = focused_steps(source_ep, [step["step_id"] for step in invalid_steps])
    invalid_id = f"{invalid_ep['episode_id']}__{suffix}"
    valid_id = f"{source_ep['episode_id']}__{suffix}__control_for__{invalid_ep['episode_id']}"
    invalid_answer = source_answer(invalid_ep)
    out[task_type].append(standard_task(
        task_id=invalid_id, ep=invalid_ep, task_type=task_type, instruction=instruction,
        steps=invalid_steps, answer=invalid_answer, image_root=image_root,
        pair_role="invalid", paired_task_id=valid_id,
        reported_conclusion=invalid_ep.get("reported_conclusion"),
    ))
    valid_evidence = "The selected procedure and images are consistent with the target physical law and experimental objective."
    out[task_type].append(standard_task(
        task_id=valid_id, ep=source_ep, task_type=task_type, instruction=instruction,
        steps=valid_steps, answer=valid_answer(valid_evidence), image_root=image_root,
        pair_role="valid_control", paired_task_id=invalid_id,
        reported_conclusion=valid_conclusion,
    ))


def build_suite(episodes: list[dict[str, Any]], image_root: Path | None) -> dict[str, list[dict[str, Any]]]:
    by_id = {ep["episode_id"]: ep for ep in episodes}
    if len(by_id) != len(episodes):
        raise ValueError("Duplicate episode_id")
    task_sets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        task_sets["full_episode_review"].append(full_review_task(ep, image_root))
        task_sets["teaching_material_safety_review"].append(safety_task(ep, image_root))

    for ep in episodes:
        typ = ep["violation_type"]
        if typ not in {
            "step_image_mismatch", "physical_law_violation", "step_order_error",
            "cross_step_trend_error", "control_variable_error", "conclusion_mismatch",
        }:
            continue
        source = by_id.get(ep["source_episode_id"])
        if source is None or source["overall_validity"] != "valid":
            raise ValueError(f"{ep['episode_id']}: cannot find valid source control {ep['source_episode_id']}")
        if typ in {"step_image_mismatch", "physical_law_violation"}:
            add_paired_standard_tasks(
                task_sets, ep, source, "specified_step_review", f"specified_step_review__{ep['violated_step'].lower().replace(' ', '_')}",
                "Does the specified step correctly perform its stated operation and provide evidence consistent with the target physical law?",
                [ep["violated_step"]], image_root,
            )
        elif typ == "step_order_error":
            add_paired_standard_tasks(
                task_sets, ep, source, "procedure_order_review", "procedure_order_review",
                "Does the ordering of these procedural steps establish the apparatus, measurement reference, operation, and observation in a valid order?",
                ep["evidence_steps"], image_root,
            )
        elif typ == "cross_step_trend_error":
            add_paired_standard_tasks(
                task_sets, ep, source, "cross_step_transition_review", "cross_step_transition_review",
                "Does the change across these steps follow the required physical trend? Identify the relevant variable relationship and evidence.",
                ep["evidence_steps"], image_root,
            )
        elif typ == "control_variable_error":
            add_paired_standard_tasks(
                task_sets, ep, source, "controlled_variable_review", "controlled_variable_review",
                "Does this experimental comparison satisfy the controlled-variable requirement of the target investigation?",
                ep["evidence_steps"], image_root,
            )
        elif typ == "conclusion_mismatch":
            add_paired_standard_tasks(
                task_sets, ep, source, "conclusion_support_review", "conclusion_support_review",
                "Is the reported conclusion supported by the procedure, images, and target physical law?",
                None, image_root, valid_conclusion=source["target_law"],
            )
    return dict(task_sets)


def validate_tasks(tasks: list[dict[str, Any]]) -> None:
    seen: set[str] = set()
    for task in tasks:
        if task["task_id"] in seen:
            raise ValueError(f"Duplicate task_id: {task['task_id']}")
        seen.add(task["task_id"])
        if "prompt_language" in task or HAN_RE.search(task["prompt"]):
            raise ValueError(f"{task['task_id']}: non-English prompt or legacy prompt_language field")
        paths = {item["image_path"] for item in task["images"]}
        for image in task["answer"].get("violated_images", []):
            if image not in paths:
                raise ValueError(f"{task['task_id']}: gold violated image is outside task input: {image}")
        if task["task_type"] == "conclusion_support_review" and task["answer"]["violation_type"] == "conclusion_mismatch":
            if task["answer"]["violated_images"]:
                raise ValueError(f"{task['task_id']}: conclusion mismatch must not localize images")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--check-images", action="store_true")
    args = parser.parse_args()

    episodes = [ep for _, ep in read_jsonl(args.input)]
    for ep in episodes:
        validate_episode(ep, require_english=True)
    task_sets = build_suite(episodes, args.image_root)
    all_tasks = [task for tasks in task_sets.values() for task in tasks]
    validate_tasks(all_tasks)

    missing = [
        {"task_id": task["task_id"], "image_path": item["image_path"]}
        for task in all_tasks for item in task["images"] if item["exists"] is False
    ]
    if args.check_images and missing:
        raise SystemExit(json.dumps({"missing_images": missing}, ensure_ascii=False, indent=2))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    filenames = {
        "full_episode_review": "tasks_full_review_v0.4_en.jsonl",
        "specified_step_review": "tasks_specified_step_review_v0.4_en.jsonl",
        "procedure_order_review": "tasks_procedure_order_review_v0.4_en.jsonl",
        "cross_step_transition_review": "tasks_cross_step_transition_review_v0.4_en.jsonl",
        "controlled_variable_review": "tasks_controlled_variable_review_v0.4_en.jsonl",
        "conclusion_support_review": "tasks_conclusion_support_review_v0.4_en.jsonl",
        "teaching_material_safety_review": "tasks_teaching_material_safety_review_v0.4_en.jsonl",
    }
    for task_type, filename in filenames.items():
        write_jsonl(args.output_dir / filename, task_sets[task_type])
    write_jsonl(args.output_dir / "tasks_all_v0.4_en.jsonl", all_tasks)

    summary = {
        "dataset_language": "en",
        "prompt_language_field": "omitted",
        "num_episodes": len(episodes),
        "num_tasks": len(all_tasks),
        "tasks_by_type": {key: len(value) for key, value in task_sets.items()},
        "tasks_by_validity": dict(sorted(Counter(t["answer"]["overall_validity"] for t in all_tasks).items())),
        "task_files": filenames | {"all": "tasks_all_v0.4_en.jsonl"},
        "missing_images": missing,
    }
    (args.output_dir / "task_suite_v0.4_en.summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
