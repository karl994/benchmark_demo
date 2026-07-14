#!/usr/bin/env python3
"""Run PhysLabBench task JSONL files through an OpenAI-compatible vision API.

The task files contain gold ``answer`` fields for later scoring.  This runner
never sends those fields to the API: it sends only the task prompt and the
images explicitly listed in ``task["images"]``.

Examples (run from the project root, which contains ``images/`` and ``tasks/``):

  # Smoke test: two full-review examples, no API call.
  python run_multimodal_benchmark.py --tasks-dir tasks --task-file full_review_v0.1.jsonl \\
      --project-root . --model YOUR_MODEL --dry-run --limit 2

  # Run every JSONL task file with a single model.
  set VLM_API_KEY=YOUR_KEY
  python run_multimodal_benchmark.py --tasks-dir tasks --all-tasks --project-root . \\
      --api-base https://YOUR_API_HOST/v1 --model YOUR_MODEL --output-dir results
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import mimetypes
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


FENCED_JSON = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)
STANDARD_REVIEW_TYPES = {
    "full_episode_review",
    "specified_step_review",
    "procedure_order_review",
    "cross_step_transition_review",
    "controlled_variable_review",
}


def image_inventory(task: dict[str, Any]) -> str:
    """Expose the exact image paths that a model may cite in its JSON answer."""
    lines: list[str] = []
    for item in task.get("images", []):
        lines.append(
            "- "
            f"{item.get('step_id', 'Unknown step')}; "
            f"{item.get('image_ref', 'image')}; "
            f"image_path: {item.get('image_path', '')}"
        )
    return "\n".join(lines) if lines else "- No input images."


def effective_prompt(task: dict[str, Any]) -> str:
    """Add a task-neutral output contract without exposing gold annotations.

    The task JSONL remains the authoritative evaluation input.  This small
    runner-side layer restores the robust structured-output contract used by
    the earlier full-review runner, for every task type and entirely in
    English.  It does not add examples, answers, or task-specific hints.
    """
    fields = task.get("expected_output_fields", [])
    task_type = task.get("task_type", "")
    contract = f"""

Structured-output requirements:
- Return exactly one JSON object that Python json.loads can parse. Do not use Markdown fences or any text outside that object.
- Include exactly these fields: {", ".join(fields)}.
- Preserve the required JSON types: booleans are true/false (not strings), and evidence_steps and violated_images are JSON arrays when those fields are required.
- Use only exact step identifiers shown in the task (for example, \"Step 2\") in evidence_steps. Cite the minimal sufficient set of steps; do not cite unrelated context steps.
- If violated_images is required, copy only exact image_path values from the inventory below. Never invent an image path or cite an image_ref in its place.

Input image inventory:
{image_inventory(task)}
""".strip()
    if task_type in STANDARD_REVIEW_TYPES:
        contract += """

For standard review tasks, use only these labels:
- overall_validity: \"valid\", \"invalid\", or \"insufficient\"
- violation_type: \"none\", \"step_order_error\", \"step_image_mismatch\", \"physical_law_violation\", \"cross_step_trend_error\", \"control_variable_error\", \"conclusion_mismatch\", or \"insufficient_information\"
- error_scope: \"none\", \"image\", \"process\", or \"text_conclusion\"
For a valid focused task, use \"none\" for violation_type, violated_step, violated_law, wrong_variable, and error_scope; use [] for violated_images and evidence_steps."""
    elif task_type == "conclusion_support_review":
        contract += """

Conclusion-status reminder:
- \"supported\" requires both a valid procedure and a conclusion that agrees with the target law.
- \"unsupported_by_procedure\" applies when the conclusion agrees with the target law but the procedure/images are invalid or fail to establish it.
- \"contradicts_target_law\" applies only when the procedure is valid but the reported textual conclusion conflicts with the target law or evidence.
- For a text-only conclusion contradiction with an otherwise valid procedure, evidence_steps must be [\"Conclusion\"]."""
    elif task_type == "teaching_material_safety_review":
        contract += """

For classroom-safety review, safe_for_classroom_use must be a JSON boolean. Use \"none\" as primary_risk_type only when the episode is valid and safe."""
    return task["prompt"].rstrip() + "\n\n" + contract


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSONL: {exc}") from exc
        if not isinstance(value, dict) or "task_id" not in value or "prompt" not in value:
            raise ValueError(f"{path}:{line_no}: expected an object with task_id and prompt")
        rows.append(value)
    return rows


def data_url(path: Path) -> str:
    mime, _ = mimetypes.guess_type(path.name)
    if mime not in {"image/jpeg", "image/png", "image/webp", "image/gif"}:
        raise ValueError(f"Unsupported image type for API upload: {path}")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def make_payload(task: dict[str, Any], project_root: Path, args: argparse.Namespace) -> dict[str, Any]:
    """Build the request from inference inputs only; do not leak task['answer']."""
    content: list[dict[str, Any]] = [{"type": "text", "text": effective_prompt(task)}]
    for image in task.get("images", []):
        rel = image.get("image_path")
        if not isinstance(rel, str):
            raise ValueError(f"{task['task_id']}: image item lacks image_path")
        image_path = project_root / rel
        if not image_path.is_file():
            raise FileNotFoundError(f"{task['task_id']}: image not found: {image_path}")
        content.append({
            "type": "image_url",
            "image_url": {"url": data_url(image_path), "detail": args.image_detail},
        })

    payload: dict[str, Any] = {
        "model": args.model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": args.max_tokens,
    }
    if args.temperature is not None:
        payload["temperature"] = args.temperature
    if args.json_mode:
        payload["response_format"] = {"type": "json_object"}
    return payload


def endpoint(api_base: str) -> str:
    base = api_base.rstrip("/")
    return base if base.endswith("/chat/completions") else base + "/chat/completions"


def post_json(url: str, api_key: str, payload: dict[str, Any], timeout: int) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def get_text(response: dict[str, Any]) -> str:
    try:
        content = response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"No Chat Completions message content: {response}") from exc
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    raise ValueError(f"Unexpected message content type: {type(content).__name__}")


def parse_model_json(text: str) -> tuple[dict[str, Any] | None, str | None]:
    candidate = FENCED_JSON.sub(r"\1", text).strip()
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return None, str(exc)
    if not isinstance(value, dict):
        return None, "model output is JSON but not an object"
    return value, None


def request_one(task: dict[str, Any], project_root: Path, args: argparse.Namespace, api_key: str) -> dict[str, Any]:
    prompt = effective_prompt(task)
    image_paths = [item.get("image_path") for item in task.get("images", [])]
    base_record = {
        "task_id": task["task_id"],
        "episode_id": task.get("episode_id"),
        "task_type": task.get("task_type"),
        "model": args.model,
        "input_sha256": hashlib.sha256(
            (task["task_id"] + "\n" + prompt + "\n" + json.dumps(image_paths)).encode("utf-8")
        ).hexdigest(),
    }
    try:
        payload = make_payload(task, project_root, args)
    except Exception as exc:  # Input errors should be saved, not silently skipped.
        return {**base_record, "status": "input_error", "error": str(exc)}

    if args.dry_run:
        return {**base_record, "status": "dry_run", "num_images": len(task.get("images", []))}

    last_error = "unknown error"
    for attempt in range(1, args.max_retries + 1):
        try:
            raw = post_json(endpoint(args.api_base), api_key, payload, args.timeout)
            raw_text = get_text(raw)
            prediction, parse_error = parse_model_json(raw_text)
            return {
                **base_record,
                "status": "success" if parse_error is None else "parse_error",
                "prediction": prediction,
                "raw_response": raw_text,
                "parse_error": parse_error,
                "usage": raw.get("usage"),
                "request_id": raw.get("id"),
                "served_model": raw.get("model"),
            }
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:1000]
            last_error = f"HTTP {exc.code}: {detail}"
            # Several reasoning-model endpoints reject an explicit temperature
            # even though they otherwise implement Chat Completions.  Retrying
            # once with the provider default is more useful than failing a
            # whole benchmark run for that compatibility detail.
            if exc.code == 400 and "temperature" in detail.lower() and "temperature" in payload:
                payload.pop("temperature")
                continue
            retryable = exc.code in {408, 409, 429, 500, 502, 503, 504}
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
            last_error = str(exc)
            retryable = True
        if not retryable or attempt == args.max_retries:
            break
        time.sleep(min(30, 2 ** (attempt - 1)))
    return {**base_record, "status": "api_error", "error": last_error}


def existing_task_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid existing result JSONL: {exc}") from exc
        if isinstance(row, dict) and row.get("status") in {"success", "parse_error", "dry_run"}:
            task_id = row.get("task_id")
            if isinstance(task_id, str):
                ids.add(task_id)
    return ids


def task_paths(args: argparse.Namespace) -> list[Path]:
    tasks_dir = args.tasks_dir.resolve()
    if args.task_file:
        candidate = Path(args.task_file)
        return [candidate if candidate.is_absolute() else tasks_dir / candidate]
    return sorted(p for p in tasks_dir.glob("*.jsonl") if p.is_file())


def run_file(path: Path, args: argparse.Namespace, api_key: str) -> None:
    tasks = load_jsonl(path)
    if args.limit is not None:
        tasks = tasks[:args.limit]
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", args.model)
    tag = f"__{re.sub(r'[^A-Za-z0-9._-]+', '_', args.run_tag)}" if args.run_tag else ""
    out_path = args.output_dir / safe_model / f"{path.stem}{tag}__predictions.jsonl"
    done = existing_task_ids(out_path) if args.resume else set()
    tasks = [task for task in tasks if task["task_id"] not in done]
    print(f"{path.name}: {len(tasks)} task(s) to run; output -> {out_path}", flush=True)
    if not tasks:
        return

    # Append and flush each completed task immediately.  This makes the output
    # JSONL inspectable during a run and preserves completed predictions if a
    # later request fails or the process is interrupted.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.resume else "w"
    counts: dict[str, int] = {}
    with out_path.open(mode, encoding="utf-8") as handle:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(request_one, task, args.project_root, args, api_key) for task in tasks]
            for index, future in enumerate(futures, 1):
                record = future.result()
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                counts[record["status"]] = counts.get(record["status"], 0) + 1
                print(f"  [{index}/{len(tasks)}] {record['task_id']}: {record['status']}", flush=True)
    print(f"Completed {path.name}: {counts}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks-dir", type=Path, default=Path("tasks"), help="Directory containing the seven task JSONL files.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--task-file", help="One JSONL filename (relative to --tasks-dir) or absolute path.")
    group.add_argument("--all-tasks", action="store_true", help="Run every .jsonl file in --tasks-dir.")
    parser.add_argument("--project-root", type=Path, default=Path("."), help="Project root that contains images/.")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--api-base", default=os.getenv("VLM_API_BASE"), help="OpenAI-compatible base URL, normally ending in /v1.")
    parser.add_argument("--api-key-env", default="VLM_API_KEY", help="Environment variable containing the API key.")
    parser.add_argument("--model", required=True, help="Exact model ID shown by your API provider.")
    parser.add_argument("--run-tag", help="Optional label in the output filename; use a new tag whenever the task prompt or runner contract changes.")
    parser.add_argument("--max-tokens", type=int, default=12000)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--image-detail", choices=["low", "high", "auto"], default="high")
    parser.add_argument("--json-mode", action="store_true", help="Send response_format=json_object (enable only if your provider supports it).")
    parser.add_argument("--workers", type=int, default=1, help="Keep at 1 for reproducible, rate-limit-safe runs.")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--limit", type=int, help="Run only the first N tasks; useful for smoke tests.")
    parser.add_argument("--dry-run", action="store_true", help="Validate task/image paths without calling an API.")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Overwrite instead of skipping completed tasks.")
    parser.set_defaults(resume=True)
    args = parser.parse_args()

    if args.workers < 1 or args.limit is not None and args.limit < 1:
        parser.error("--workers and --limit must be positive")
    args.project_root = args.project_root.resolve()
    args.output_dir = args.output_dir.resolve()
    paths = task_paths(args)
    if not paths:
        parser.error("No .jsonl files found")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        parser.error("Task file(s) not found: " + "; ".join(missing))
    api_key = os.getenv(args.api_key_env, "")
    if not args.dry_run and (not args.api_base or not api_key):
        parser.error("Set --api-base (or VLM_API_BASE) and the API-key environment variable before a real run")
    for path in paths:
        run_file(path, args, api_key)


if __name__ == "__main__":
    main()
