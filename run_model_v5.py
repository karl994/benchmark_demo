#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_model_v5.py

Physics Experiment Process Review Benchmark runner.

Compared with run_model_v2.py:
1. Stronger prompt constraints for exact-match friendly outputs.
2. Explicit enum constraints for:
   - overall_validity
   - violation_type
   - violated_step
   - violated_images
3. Adds an image inventory into the prompt so the model can copy image_path.
4. Keeps debug-response saving for OpenAI-compatible APIs.

Recommended command:
  python run_model_v5.py --tasks smoke_tasks.jsonl --image-root . --provider openai_compatible --model gpt-5-mini --base-url https://api.vectorengine.ai/v1 --output outputs/raw/gpt5mini_smoke_3_v3.jsonl --limit 3 --max-tokens 4096 --sleep 1 --debug-response-dir outputs/debug/gpt5mini_smoke3_v3
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import requests


DEFAULT_EXPECTED_FIELDS = [
    "overall_validity",
    "violation_type",
    "violated_step",
    "violated_imagess",
    "error_scope",
    "evidence_steps",
    "violated_law",
    "wrong_variable",
    "evidence",
    "correction",
    "teaching_risk",
]

OVERALL_VALIDITY_ENUM = [
    "valid",
    "invalid",
    "insufficient",
]

VIOLATION_TYPE_ENUM = [
    "none",
    "step_order_error",
    "step_image_mismatch",
    "physical_law_violation",
    "cross_step_trend_error",
    "control_variable_error",
    "conclusion_mismatch",
    "insufficient_information",
]

VIOLATED_STEP_ENUM = [
    "Step 1",
    "Step 2",
    "Step 3",
    "Step 4",
    "Step 5",
    "Conclusion",
    "none",
]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
    return rows


def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def get_task_violation_type(task: Dict[str, Any]) -> str:
    if isinstance(task.get("metadata"), dict) and task["metadata"].get("violation_type"):
        return str(task["metadata"]["violation_type"])
    if isinstance(task.get("answer"), dict) and task["answer"].get("violation_type"):
        return str(task["answer"]["violation_type"])
    return str(task.get("violation_type", "unknown"))


def get_task_validity(task: Dict[str, Any]) -> str:
    if isinstance(task.get("metadata"), dict) and task["metadata"].get("overall_validity"):
        return str(task["metadata"]["overall_validity"])
    if isinstance(task.get("answer"), dict) and task["answer"].get("overall_validity"):
        return str(task["answer"]["overall_validity"])
    return str(task.get("overall_validity", "unknown"))


def select_tasks(tasks: List[Dict[str, Any]], args: argparse.Namespace) -> List[Dict[str, Any]]:
    rng = random.Random(args.seed)

    if args.task_ids_file:
        wanted = {
            line.strip()
            for line in Path(args.task_ids_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        selected = [t for t in tasks if t.get("task_id") in wanted]

    elif args.sample_preset == "smoke":
        targets = {
            "none": 2,
            "physical_law_violation": 3,
            "step_image_mismatch": 3,
            "conclusion_mismatch": 3,
            "cross_step_trend_error": 3,
            "control_variable_error": 3,
            "step_order_error": 3,
        }
        buckets: Dict[str, List[Dict[str, Any]]] = {}
        for t in tasks:
            buckets.setdefault(get_task_violation_type(t), []).append(t)

        selected = []
        for vt, n in targets.items():
            candidates = list(buckets.get(vt, []))
            rng.shuffle(candidates)
            selected.extend(candidates[:n])

        if not any(get_task_validity(t) == "valid" for t in selected):
            valid_candidates = [t for t in tasks if get_task_validity(t) == "valid"]
            rng.shuffle(valid_candidates)
            selected.extend(valid_candidates[:2])

        # Deduplicate and shuffle.
        dedup: Dict[str, Dict[str, Any]] = {}
        rng.shuffle(selected)
        for t in selected:
            dedup[t["task_id"]] = t
        selected = list(dedup.values())

    elif args.per_type is not None:
        buckets: Dict[str, List[Dict[str, Any]]] = {}
        for t in tasks:
            buckets.setdefault(get_task_violation_type(t), []).append(t)

        selected = []
        for vt, candidates in sorted(buckets.items()):
            candidates = list(candidates)
            rng.shuffle(candidates)
            selected.extend(candidates[: args.per_type])
        rng.shuffle(selected)

    elif args.random_sample is not None:
        selected = list(tasks)
        rng.shuffle(selected)
        selected = selected[: args.random_sample]

    else:
        selected = list(tasks)

    if args.limit is not None:
        selected = selected[: args.limit]

    return selected


def existing_done_task_ids(output_path: Path) -> set:
    if not output_path.exists():
        return set()
    done = set()
    with output_path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("task_id"):
                done.add(r["task_id"])
    return done


def resolve_image_path(image_root: Path, image_path: str) -> Path:
    p = Path(image_path)
    return p if p.is_absolute() else image_root / p


def image_to_data_url(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    mime_type, _ = mimetypes.guess_type(str(path))
    if mime_type is None:
        suffix = path.suffix.lower()
        if suffix in {".jpg", ".jpeg"}:
            mime_type = "image/jpeg"
        elif suffix == ".png":
            mime_type = "image/png"
        elif suffix == ".webp":
            mime_type = "image/webp"
        else:
            mime_type = "application/octet-stream"

    data = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:{mime_type};base64,{data}"


def task_image_inventory_text(task: Dict[str, Any]) -> str:
    """
    Put exact image_path values into prompt.
    This helps the model copy exact image paths for violated_images.
    """
    lines = []
    for item in task.get("images", []):
        step_id = item.get("step_id", "unknown_step")
        image_ref = item.get("image_ref") or f"{step_id} image"
        image_path = item.get("image_path", "")
        step_goal = item.get("step_goal", "")
        lines.append(
            f"- step_id: {step_id}; image_ref: {image_ref}; image_path: {image_path}; step_goal: {step_goal}"
        )

    if not lines:
        return "无图片清单。"

    return "\n".join(lines)


def build_prompt(task: Dict[str, Any]) -> str:
    base = task.get("prompt", "")
    fields = task.get("expected_output_fields") or DEFAULT_EXPECTED_FIELDS
    schema = {k: "..." for k in fields}

    image_inventory = task_image_inventory_text(task)

    constraints = f"""
【强制输出要求】
你必须严格只输出一个 JSON 对象。
不要输出 Markdown 代码块。
不要输出解释性前后缀。
不要在 JSON 外输出任何文字。
JSON 必须能被 Python json.loads() 直接解析。

【必须包含字段】
{", ".join(fields)}

【字段取值约束】
1. overall_validity 只能从以下标签中选择，必须原样输出英文标签：
{json.dumps(OVERALL_VALIDITY_ENUM, ensure_ascii=False)}

2. violation_type 只能从以下标签中选择，必须原样输出英文标签，不得翻译，不得添加括号解释，不得创造新标签：
{json.dumps(VIOLATION_TYPE_ENUM, ensure_ascii=False)}

标签含义：
- none：实验过程正确，无主要错误。
- step_order_error：步骤顺序或实验因果顺序错误。
- step_image_mismatch：步骤目标与该步骤图片内容不匹配；图片本身未必违反物理规律，但放错了步骤或不适合当前步骤。
- physical_law_violation：单步图像中的现象或变量明显违反目标物理规律。
- cross_step_trend_error：单张图未必明显错误，但跨步骤变量变化趋势不符合规律。
- control_variable_error：实验声称控制变量，但图中同时改变了非目标变量。
- conclusion_mismatch：图像过程基本正确或可观察，但给出的文字结论与图像过程/目标规律不一致。
- insufficient_information：信息不足，无法可靠判断。

3. violated_step 只能从以下标签中选择，必须原样输出：
{json.dumps(VIOLATED_STEP_ENUM, ensure_ascii=False)}

规则：
- 如果错误发生在某一步图片或该步骤操作中，填写对应 Step k。
- 如果错误发生在文字结论中，而不是某张图中，填写 Conclusion。
- 如果 overall_validity 为 valid，填写 none。
- 如果信息不足且无法定位，填写 none。

4. violated_imagess 的填写规则：
- violated_imagess 必须是 JSON 数组，不能是字符串。
- 如果错误发生在某张图片中，必须从下方【输入图片清单】中复制对应 image_path，尽量一字不差，例如 ["images/xxx/step_2.jpg"]。
- 如果错误需要比较多张图片或多个步骤，请输出相关 image_path 列表，例如 ["images/xxx/step_2.jpg", "images/xxx/step_3.jpg"]。
- 如果错误发生在文字结论中，而不是图片中，填写 []。
- 如果 overall_validity 为 valid，填写 []。
- 不要填写 “Step 4 image 1” 这类 image_ref，除非 image_path 缺失。
- 不要填写 unknown；如果无法定位到具体图片，填写 [] 并在 evidence 中说明原因。

5. error_scope 的填写规则：
- 只能从 none、image、process、text_conclusion 中选择。
- valid 样本填写 none。
- 单图图像错误或步骤图片不匹配填写 image。
- 多步骤趋势、控制变量、步骤顺序问题填写 process。
- 文字结论与图像证据不一致填写 text_conclusion。

6. evidence_steps 的填写规则：
- evidence_steps 必须是 JSON 数组。
- valid 样本填写 []。
- 单步错误填写对应步骤，例如 ["Step 2"]。
- 多步骤过程错误填写判断错误需要比较的步骤，例如 ["Step 2", "Step 3"]。
- 结论不一致填写 ["Conclusion"]。

7. violated_law 的填写规则：
- 可以填写被违反的物理规律、实验操作规范、控制变量原则或结论支持原则。
- 对 step_image_mismatch / step_order_error，如果不是传统物理定律，也要填写被违反的实验步骤规范或操作原则，不要简单填写 none，除非 overall_validity 为 valid。

8. wrong_variable 的填写规则：
- 填写最关键的错误变量、错误对象或错误环节。
- 如果 overall_validity 为 valid，填写 none。

9. evidence / correction / teaching_risk：
- evidence 必须引用可见图像证据或文字结论证据。
- correction 必须给出具体可操作的修正建议。
- teaching_risk 必须说明可能导致学生形成什么具体误解。
- 如果 overall_validity 为 valid，correction 填写“无需修正。”，teaching_risk 填写“无明显误导风险。”

【输入图片清单】
{image_inventory}

【标准 JSON 形状示例】
{json.dumps(schema, ensure_ascii=False)}

再次强调：最终回答只能是一个 JSON 对象，且 violation_type / overall_validity / violated_step 必须严格使用上面的枚举标签。
""".strip()

    return base.rstrip() + "\n\n" + constraints


def collect_images(task: Dict[str, Any], image_root: Path, max_images: Optional[int]) -> List[Tuple[str, Path]]:
    images = []
    for item in task.get("images", []):
        image_path = item.get("image_path")
        if not image_path:
            continue
        ref = item.get("image_ref") or item.get("step_id") or image_path
        images.append((str(ref), resolve_image_path(image_root, image_path)))
    if max_images is not None:
        images = images[:max_images]
    return images


def parse_json_from_text(text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if text is None:
        return None, "empty_output"

    raw = str(text).strip()
    if not raw:
        return None, "empty_output"

    # Remove common Markdown fences.
    fenced = re.search(r"```(?:json)?\s*(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        raw = fenced.group(1).strip()

    # Direct parse.
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj, None
        return None, "json_not_object"
    except Exception:
        pass

    # Extract first JSON object.
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = raw[start : end + 1]
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj, None
            return None, "json_not_object"
        except Exception as exc:
            return None, f"json_decode_error: {exc}"

    return None, "no_json_object_found"


def extract_openai_content(data: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    info: Dict[str, Any] = {}
    choices = data.get("choices") or []
    info["num_choices"] = len(choices)
    if not choices:
        return "", info

    choice0 = choices[0]
    info["finish_reason"] = choice0.get("finish_reason")

    msg = choice0.get("message", {})
    info["message_keys"] = list(msg.keys())
    content = msg.get("content", "")

    if isinstance(content, str):
        return content, info

    # Some compatible providers return content as blocks.
    if isinstance(content, list):
        texts = []
        for part in content:
            if isinstance(part, dict):
                if "text" in part:
                    texts.append(str(part["text"]))
                elif part.get("type") == "text" and "content" in part:
                    texts.append(str(part["content"]))
        return "\n".join(texts), info

    return str(content) if content is not None else "", info


def call_openai_compatible(task: Dict[str, Any], args: argparse.Namespace) -> Tuple[str, Dict[str, Any]]:
    api_key = args.api_key or os.getenv(args.api_key_env)
    if not api_key:
        raise RuntimeError(f"API key not found. Set env var {args.api_key_env} or pass --api-key.")

    content: List[Dict[str, Any]] = [{"type": "text", "text": build_prompt(task)}]

    for ref, path in collect_images(task, Path(args.image_root), args.max_images):
        content.append({"type": "text", "text": f"\n[{ref}]"})
        content.append({"type": "image_url", "image_url": {"url": image_to_data_url(path)}})

    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": content}],
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }

    url = args.base_url.rstrip("/") + "/chat/completions"
    resp = requests.post(
        url,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=args.timeout,
    )

    try:
        data = resp.json()
    except Exception:
        raise RuntimeError(f"HTTP {resp.status_code}, non-json response: {resp.text[:2000]}")

    debug_info = {"http_status": resp.status_code}

    if args.debug_response_dir:
        d = Path(args.debug_response_dir)
        d.mkdir(parents=True, exist_ok=True)
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(task.get("task_id", "unknown")))
        (d / f"{safe_id}.response.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    if resp.status_code >= 400:
        raise RuntimeError(f"HTTP {resp.status_code}: {json.dumps(data, ensure_ascii=False)[:2000]}")

    text, extract_info = extract_openai_content(data)
    debug_info.update(extract_info)

    # Useful token diagnostics if provider returns usage.
    usage = data.get("usage")
    if isinstance(usage, dict):
        debug_info["usage"] = usage

    return text, debug_info


def dry_run_output(task: Dict[str, Any], args: argparse.Namespace) -> Tuple[str, Dict[str, Any]]:
    images = collect_images(task, Path(args.image_root), args.max_images)
    missing = [str(p) for _, p in images if not p.exists()]
    obj = {
        "overall_validity": "dry_run",
        "violation_type": "dry_run",
        "violated_step": "dry_run",
        "violated_images": "dry_run",
        "violated_law": "dry_run",
        "wrong_variable": "dry_run",
        "evidence": f"Dry run only. image_count={len(images)}, missing_images={len(missing)}",
        "correction": "dry_run",
        "teaching_risk": "dry_run",
    }
    return json.dumps(obj, ensure_ascii=False), {"image_count": len(images), "missing_images": missing}


def call_model(task: Dict[str, Any], args: argparse.Namespace) -> Tuple[str, Dict[str, Any]]:
    if args.provider == "dry_run":
        return dry_run_output(task, args)
    if args.provider == "openai_compatible":
        return call_openai_compatible(task, args)
    raise ValueError(f"Unsupported provider in v3: {args.provider}")


def summarize(tasks: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_type, by_validity = {}, {}
    for t in tasks:
        vt, ov = get_task_violation_type(t), get_task_validity(t)
        by_type[vt] = by_type.get(vt, 0) + 1
        by_validity[ov] = by_validity.get(ov, 0) + 1
    return {
        "num_tasks": len(tasks),
        "by_violation_type": dict(sorted(by_type.items())),
        "by_overall_validity": dict(sorted(by_validity.items())),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Run multimodal model on benchmark tasks. v5 clean schema prompt.")
    p.add_argument("--tasks", required=True, help="Input tasks jsonl path.")
    p.add_argument("--image-root", default=".", help="Root directory for relative image paths.")
    p.add_argument("--output", required=True, help="Output jsonl path.")

    p.add_argument("--provider", default="dry_run", choices=["dry_run", "openai_compatible"])
    p.add_argument("--model", default="dry-run")
    p.add_argument("--base-url", default="https://api.openai.com/v1")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--api-key", default=None)

    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--sleep", type=float, default=0.0)
    p.add_argument("--max-images", type=int, default=None)

    # Selection.
    p.add_argument("--sample-preset", choices=["smoke"], default=None)
    p.add_argument("--per-type", type=int, default=None)
    p.add_argument("--random-sample", type=int, default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--task-ids-file", default=None)
    p.add_argument("--selected-out", default=None)

    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-on-error", action="store_true")
    p.add_argument("--debug-response-dir", default=None)

    args = p.parse_args()

    tasks = load_jsonl(Path(args.tasks))
    selected = select_tasks(tasks, args)

    if args.selected_out:
        write_jsonl(Path(args.selected_out), selected)

    print("[selection]", json.dumps(summarize(selected), ensure_ascii=False, indent=2), file=sys.stderr)

    output_path = Path(args.output)
    done = existing_done_task_ids(output_path) if args.resume else set()
    if done:
        print(f"[resume] skip existing outputs: {len(done)}", file=sys.stderr)

    for idx, task in enumerate(selected, 1):
        task_id = task.get("task_id", f"unknown_{idx}")
        if task_id in done:
            continue

        started = time.time()
        row = {
            "task_id": task_id,
            "episode_id": task.get("episode_id"),
            "source_episode_id": task.get("source_episode_id"),
            "provider": args.provider,
            "model": args.model,
            "expected_answer": task.get("answer"),
            "metadata": task.get("metadata", {}),
        }

        try:
            raw, debug_info = call_model(task, args)
            parsed, parse_error = parse_json_from_text(raw)
            row.update({
                "status": "success",
                "raw_output": raw,
                "parsed_output": parsed,
                "parse_success": parsed is not None,
                "parse_error": parse_error,
                "debug_info": debug_info,
                "elapsed_sec": round(time.time() - started, 3),
            })
            print(f"[{idx}/{len(selected)}] success {task_id} parse={parsed is not None} len={len(raw or '')}", file=sys.stderr)
        except Exception as exc:
            row.update({
                "status": "error",
                "error": repr(exc),
                "raw_output": None,
                "parsed_output": None,
                "parse_success": False,
                "parse_error": "runtime_error",
                "elapsed_sec": round(time.time() - started, 3),
            })
            print(f"[{idx}/{len(selected)}] ERROR {task_id}: {exc}", file=sys.stderr)
            if args.stop_on_error:
                append_jsonl(output_path, row)
                raise

        append_jsonl(output_path, row)

        if args.sleep:
            time.sleep(args.sleep)

    print(f"[done] outputs written to {output_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
