"""Perplexity and prompt-suite evaluation using Transformers."""

import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any


def _transformers():
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        raise RuntimeError("Evaluation requires torch and transformers. Install QuantLab with the eval extra.") from error
    return torch, AutoModelForCausalLM, AutoTokenizer


# Shared by every backend so GGUF and safetensors rows in one matrix are comparable.
DEFAULT_PERPLEXITY_CONTEXT = 2048


def perplexity_chunk_starts(token_count: int, context_length: int) -> list[int]:
    """Chunk starts for QuantLab's perplexity protocol, which mirrors llama.cpp's llama-perplexity.

    The text is cut into non-overlapping chunks of ``context_length`` tokens (a partial tail is dropped) and
    only the second half of each chunk is scored, so every scored token sees at least half a window of
    context. Like llama-perplexity, at least two full chunks are required.
    """
    if context_length < 4:
        raise ValueError("Perplexity context length must be at least 4 tokens.")
    chunk_count = token_count // context_length
    if chunk_count < 2:
        raise ValueError(
            f"Perplexity with a {context_length}-token context needs at least {2 * context_length} tokens of "
            f"evaluation text, but it encodes to {token_count}; use a longer text or a smaller context length."
        )
    return [chunk * context_length for chunk in range(chunk_count)]


def parse_llama_perplexity(output: str) -> float:
    matches = re.findall(r"(?:perplexity|ppl)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", output, re.IGNORECASE)
    if not matches:
        raise RuntimeError("Could not find a perplexity value in llama-perplexity output.")
    return float(matches[-1])


def evaluate_perplexity(model_path: str, text_path: str, context_length: int = DEFAULT_PERPLEXITY_CONTEXT) -> dict[str, float]:
    if Path(model_path).suffix.casefold() == ".gguf":
        executable = shutil.which("llama-perplexity")
        if not executable:
            raise RuntimeError("GGUF perplexity evaluation requires llama-perplexity on PATH (from llama.cpp).")
        completed = subprocess.run(
            [executable, "-m", model_path, "-f", text_path, "-c", str(context_length)],
            capture_output=True,
            stdin=subprocess.DEVNULL,
            text=True,
            check=False,
        )
        if completed.returncode:
            raise RuntimeError(f"llama-perplexity failed ({completed.returncode}): {completed.stderr[-4000:]}")
        perplexity = parse_llama_perplexity(completed.stdout + "\n" + completed.stderr)
        return {"perplexity": perplexity, "tokens": 0.0, "context_length": context_length}
    torch, AutoModelForCausalLM, AutoTokenizer = _transformers()
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto")
    model.eval()
    model_limit = getattr(model.config, "max_position_embeddings", None)
    if model_limit and context_length > model_limit:
        raise ValueError(f"Perplexity context length {context_length} exceeds the model maximum ({model_limit}).")
    text = Path(text_path).read_text(encoding="utf-8")
    token_ids = tokenizer(text, return_tensors="pt").input_ids
    starts = perplexity_chunk_starts(token_ids.size(1), context_length)
    # llama-perplexity starts every chunk with BOS when the tokenizer adds one; do the same.
    bos_id = tokenizer.bos_token_id
    add_bos = bos_id is not None and int(token_ids[0, 0]) == bos_id
    first = context_length // 2
    scored_per_chunk = context_length - 1 - first

    device = next(model.parameters()).device
    negative_log_likelihood = 0.0
    target_count = 0
    with torch.inference_mode():
        for start in starts:
            inputs = token_ids[:, start:start + context_length].clone()
            if add_bos:
                inputs[0, 0] = bos_id
            inputs = inputs.to(device)
            labels = inputs.clone()
            labels[:, :first + 1] = -100
            loss = model(inputs, labels=labels).loss
            negative_log_likelihood += float(loss) * scored_per_chunk
            target_count += scored_per_chunk
    mean_loss = negative_log_likelihood / target_count
    return {"perplexity": math.exp(mean_loss), "tokens": float(target_count), "mean_nll": mean_loss, "context_length": context_length}


def answer_matches(completion: str, expected: str) -> bool:
    """Case- and whitespace-insensitive match that also accepts the answer followed by more text.

    Greedy completions rarely stop right after the answer, so "Paris. It is the capital" matches
    "Paris", while "Parisian" does not.
    """
    answer = " ".join(completion.split()).casefold()
    reference = " ".join(expected.split()).casefold()
    if not reference:
        return not answer
    return answer.startswith(reference) and (len(answer) == len(reference) or not answer[len(reference)].isalnum())


def evaluate_prompt_suite(
    model_path: str,
    suite_path: str,
    max_new_tokens: int = 128,
    judge_model_path: str | None = None,
) -> dict[str, Any]:
    suite = json.loads(Path(suite_path).read_text(encoding="utf-8"))
    if not isinstance(suite, list) or not suite:
        raise ValueError("Prompt suite must be a non-empty JSON array of prompt objects.")
    if Path(model_path).suffix.casefold() == ".gguf":
        return _evaluate_gguf_prompt_suite(model_path, suite, max_new_tokens, judge_model_path)
    torch, AutoModelForCausalLM, AutoTokenizer = _transformers()
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto")
    model.eval()
    judge_tokenizer = None
    judge_model = None
    if judge_model_path:
        judge_tokenizer = AutoTokenizer.from_pretrained(judge_model_path, use_fast=True)
        judge_model = AutoModelForCausalLM.from_pretrained(judge_model_path, device_map="auto")
        judge_model.eval()
    results = []
    for index, item in enumerate(suite):
        if not isinstance(item, dict) or not isinstance(item.get("prompt"), str):
            raise ValueError(f"Prompt item {index} must be an object with a string 'prompt'.")
        encoded = tokenizer(item["prompt"], return_tensors="pt").to(next(model.parameters()).device)
        with torch.inference_mode():
            output = model.generate(**encoded, max_new_tokens=max_new_tokens, do_sample=False)
        completion = tokenizer.decode(output[0, encoded.input_ids.shape[1]:], skip_special_tokens=True).strip()
        expected = item.get("expected")
        exact_match = None
        if isinstance(expected, str):
            exact_match = answer_matches(completion, expected)
        judge_pass = None
        if judge_model is not None and isinstance(expected, str):
            judge_prompt = (
                "Decide whether the answer is correct and satisfies the reference. "
                "Reply with exactly PASS or FAIL.\n"
                f"Question: {item['prompt']}\nReference: {expected}\nAnswer: {completion}\nDecision:"
            )
            judge_device = next(judge_model.parameters()).device
            judge_inputs = judge_tokenizer(judge_prompt, return_tensors="pt").to(judge_device)
            with torch.inference_mode():
                judged = judge_model.generate(**judge_inputs, max_new_tokens=4, do_sample=False)
            verdict = judge_tokenizer.decode(judged[0, judge_inputs.input_ids.shape[1]:], skip_special_tokens=True).strip().casefold()
            judge_pass = verdict.startswith("pass")
        results.append({"id": item.get("id", str(index)), "completion": completion, "exact_match": exact_match, "judge_pass": judge_pass})
    scored = [row["exact_match"] for row in results if row["exact_match"] is not None]
    judged = [row["judge_pass"] for row in results if row["judge_pass"] is not None]
    return {
        "count": len(results),
        "exact_match_score": sum(scored) / len(scored) if scored else None,
        "scored_count": len(scored),
        "judge_score": sum(judged) / len(judged) if judged else None,
        "judge_scored_count": len(judged),
        "results": results,
    }


def _evaluate_gguf_prompt_suite(model_path: str, suite: list[Any], max_new_tokens: int, judge_model_path: str | None) -> dict[str, Any]:
    executable = shutil.which("llama-cli")
    if not executable:
        raise RuntimeError("GGUF prompt evaluation requires llama-cli on PATH (from llama.cpp).")
    results = []
    judge_tokenizer = None
    judge_model = None
    if judge_model_path:
        torch, AutoModelForCausalLM, AutoTokenizer = _transformers()
        judge_tokenizer = AutoTokenizer.from_pretrained(judge_model_path, use_fast=True)
        judge_model = AutoModelForCausalLM.from_pretrained(judge_model_path, device_map="auto")
        judge_model.eval()
    for index, item in enumerate(suite):
        if not isinstance(item, dict) or not isinstance(item.get("prompt"), str):
            raise ValueError(f"Prompt item {index} must be an object with a string 'prompt'.")
        completed = subprocess.run(
            [executable, "-m", model_path, "-p", item["prompt"], "-n", str(max_new_tokens), "--simple-io", "--no-display-prompt"],
            capture_output=True,
            stdin=subprocess.DEVNULL,
            text=True,
            check=False,
        )
        if completed.returncode:
            raise RuntimeError(f"llama-cli prompt evaluation failed ({completed.returncode}): {completed.stderr[-2000:]}")
        completion = completed.stdout.strip()
        expected = item.get("expected")
        exact_match = answer_matches(completion, expected) if isinstance(expected, str) else None
        judge_pass = None
        if judge_model is not None and isinstance(expected, str):
            judge_prompt = f"Decide whether the answer is correct and satisfies the reference. Reply exactly PASS or FAIL.\nQuestion: {item['prompt']}\nReference: {expected}\nAnswer: {completion}\nDecision:"
            judge_device = next(judge_model.parameters()).device
            judge_inputs = judge_tokenizer(judge_prompt, return_tensors="pt").to(judge_device)
            with torch.inference_mode():
                judged = judge_model.generate(**judge_inputs, max_new_tokens=4, do_sample=False)
            verdict = judge_tokenizer.decode(judged[0, judge_inputs.input_ids.shape[1]:], skip_special_tokens=True).strip().casefold()
            judge_pass = verdict.startswith("pass")
        results.append({"id": item.get("id", str(index)), "completion": completion, "exact_match": exact_match, "judge_pass": judge_pass})
    scored = [row["exact_match"] for row in results if row["exact_match"] is not None]
    judged = [row["judge_pass"] for row in results if row["judge_pass"] is not None]
    return {
        "count": len(results),
        "exact_match_score": sum(scored) / len(scored) if scored else None,
        "scored_count": len(scored),
        "judge_score": sum(judged) / len(judged) if judged else None,
        "judge_scored_count": len(judged),
        "results": results,
    }


def evaluate_tasks(model_path: str, tasks: list[str], limit: int | None = None, seed: int = 1234) -> dict[str, Any]:
    try:
        from lm_eval import simple_evaluate
    except ImportError as error:
        raise RuntimeError("Task benchmarks require lm-evaluation-harness. Install QuantLab with the lm-eval extra.") from error
    if not tasks or any(not task.strip() for task in tasks):
        raise ValueError("Specify at least one non-empty lm-evaluation-harness task.")
    raw = simple_evaluate(
        model="hf",
        model_args={"pretrained": model_path},
        tasks=[task.strip() for task in tasks],
        num_fewshot=0,
        batch_size="auto",
        limit=limit,
        random_seed=seed,
    )
    return {"results": raw.get("results", {}), "versions": raw.get("versions", {}), "seed": seed}
