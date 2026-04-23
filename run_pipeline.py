#!/usr/bin/env python3
"""
OpenCodeReasoning-2 end-to-end pipeline for a single A100 GPU.

Runs start-to-finish without Docker, Slurm, or nemo_skills orchestration:
  1. Download + prepare OCR-2 questions (~300 GB source datasets)
  2. Generate C++ solutions via NVIDIA NIM (DeepSeek-R1)
  3. Filter and validate solutions
  4. QLoRA fine-tune Qwen2.5-Coder-7B-Instruct
  5. Push adapter + merged model to HuggingFace Hub

Usage (fresh A100 instance):
    python run_pipeline.py --install               # one-time dep install
    python run_pipeline.py \\
        --nvidia_api_key <KEY> \\
        --hf_token       <TOKEN> \\
        [--hf_username   belaleatsbanana] \\
        [--output_dir    ./data] \\
        [--n_questions   0] \\       # 0 = all ~34k questions (default)
        [--num_seeds     1] \\
        [--resume]               # auto-skip stages whose output already exists

Resume a crashed run from a specific stage:
    python run_pipeline.py ... --skip questions generate filter --resume
"""

# ─────────────────────────────────────────────────────────────────────────────
# Bootstrap: install dependencies on first run, then re-exec so imports work.
# datasets MUST be pinned to 2.x because TACO / APPS / code_contests use
# dataset loading scripts written for the old GeneratorBasedBuilder API
# (removed in datasets 3.0).
# ─────────────────────────────────────────────────────────────────────────────
REQUIREMENTS = [
    "datasets==2.16.0",          # pinned — source datasets need old loader API
    "transformers>=4.40.0,<5.0.0",
    "accelerate>=0.28.0",
    "peft>=0.10.0",
    "trl>=0.8.6",
    "bitsandbytes>=0.43.0",
    "sentencepiece>=0.1.99",
    "openai>=1.0.0",
    "pyyaml>=6.0",
    "tqdm>=4.64",
    "huggingface_hub>=0.20.0",
    "fire>=0.5",
    "omegaconf>=2.3",
]

import argparse
import os
import sys

# Allow --help and --install to work before any heavy imports
_EARLY_EXIT = "--help" in sys.argv or "-h" in sys.argv or "--install" in sys.argv


def _do_install():
    import subprocess
    print("Installing dependencies …")
    # Install everything except datasets first so nothing auto-upgrades it
    non_ds = [r for r in REQUIREMENTS if not r.startswith("datasets")]
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q"] + non_ds, check=True
    )
    # Force datasets==2.16.0 last so trl / transformers can't bump it
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "datasets==2.16.0"],
        check=True,
    )
    print("Dependencies installed.")


def _check_installed() -> bool:
    try:
        import peft, trl, bitsandbytes, openai  # noqa: F401
        import datasets
        return datasets.__version__.startswith("2.")
    except ImportError:
        return False


# Handle --install flag before importing heavy packages
if "--install" in sys.argv:
    _do_install()
    print("Re-run without --install to start the pipeline.")
    sys.exit(0)

if not _EARLY_EXIT and not _check_installed():
    print(
        "Dependencies are not installed or datasets is the wrong version.\n"
        "Run:  python run_pipeline.py --install\n"
        "then re-run the pipeline command."
    )
    sys.exit(1)

# ─────────────────────────────────────────────────────────────────────────────
# Stdlib imports (always safe)
# ─────────────────────────────────────────────────────────────────────────────
import ast
import copy
import datetime
import gc
import json
import shutil
import time
from pathlib import Path
from typing import Optional

# Heavy ML imports are deferred to _import_ml() so that --help and --install
# work on machines where the packages aren't yet installed.
_ml: dict = {}   # populated by _import_ml()


def _import_ml():
    """Import ML packages after the package-check gate."""
    global _ml
    if _ml:
        return  # already done

    import torch
    import yaml
    from datasets import load_dataset
    from huggingface_hub import HfApi, login
    from openai import OpenAI
    from peft import AutoPeftModelForCausalLM, LoraConfig
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer,
        BitsAndBytesConfig, TrainingArguments,
        __version__ as _TF_VERSION,
    )
    from trl import SFTTrainer
    from tqdm import tqdm

    tf_major, tf_minor = (int(x) for x in _TF_VERSION.split(".")[:2])
    eval_key = "eval_strategy" if (tf_major, tf_minor) >= (4, 41) else "evaluation_strategy"

    _ml.update(dict(
        torch=torch, yaml=yaml, load_dataset=load_dataset,
        HfApi=HfApi, login=login, OpenAI=OpenAI,
        AutoPeftModelForCausalLM=AutoPeftModelForCausalLM, LoraConfig=LoraConfig,
        AutoModelForCausalLM=AutoModelForCausalLM, AutoTokenizer=AutoTokenizer,
        BitsAndBytesConfig=BitsAndBytesConfig, TrainingArguments=TrainingArguments,
        SFTTrainer=SFTTrainer, tqdm=tqdm,
        EVAL_STRATEGY_KEY=eval_key,
    ))


# ─────────────────────────────────────────────────────────────────────────────
# Logging helper
# ─────────────────────────────────────────────────────────────────────────────
def _log(msg: str):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _section(title: str):
    print(f"\n{'='*60}\n  {title}\n{'='*60}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# JSON helpers (replaces nemo_skills.utils.jload / jdump)
# ─────────────────────────────────────────────────────────────────────────────
def jload(path) -> list:
    path = str(path)
    with open(path) as f:
        first = f.read(1)
        f.seek(0)
        if first == "[":
            return json.load(f)
        return [json.loads(line) for line in f if line.strip()]


def jdump(data: list, path):
    with open(str(path), "w") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Solution validation (inlined from scripts/output_processing.py)
# ─────────────────────────────────────────────────────────────────────────────
def _check_generation(response: dict, keep_explanations: bool = False,
                      do_ast_check: bool = False) -> bool:
    """Return True if the response should be discarded."""
    if response.get("finish_reason") == "length":
        return True
    content: str = response.get("text", "")
    if not content or len(content.split()) <= 3:
        return True
    if not content[0].isascii():
        return True
    lc = content.lower()
    if "your code here" in lc:
        return True
    if "#instruction#" in lc or "#output#" in lc:
        return True

    response["original_text"] = content
    original = content
    content = content.replace("    ", "\t")

    # Strip trailing explanation after a def block
    if "explain" in content.lower():
        def_i = content.find("def ")
        exp_i = content.lower().find("explain")
        if def_i != -1 and exp_i != -1 and def_i < exp_i:
            response["text"] = content[:exp_i]
            content = response["text"]

    # Extract fenced code block
    content_header = None
    if "```" in content:
        a = content.find("```")
        b = content.find("```", a + 1)
        nl = content.find("\n", a + 3)
        if a != -1 and b != -1 and a < b:
            if nl != -1 and nl < b:
                content_header = content[a: nl + 1]
                response["text"] = content[nl + 1: b].strip()
            else:
                content_header = content[a: a + 3]
                response["text"] = content[a + 3: b].strip()
            if response["text"].startswith("python"):
                response["text"] = response["text"][6:].strip()
            content = response["text"]

    if "pass" in content:
        return True

    if do_ast_check and "def" in content:
        try:
            ast.parse(content)
        except Exception:
            return True

    if keep_explanations:
        response["text"] = original
    elif content_header is not None:
        response["text"] = content_header + response["text"] + "\n```"

    return False


def _post_process(response: Optional[dict], keep_explanations: bool = False,
                  do_ast_check: bool = False) -> Optional[dict]:
    if response is None:
        return None
    return None if _check_generation(response, keep_explanations, do_ast_check) else response


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 1 — Prepare questions
# ─────────────────────────────────────────────────────────────────────────────
def prepare_questions(output_dir: Path, cache_dir: str) -> Path:
    _section("STAGE 1 — Prepare questions")
    output_dir.mkdir(parents=True, exist_ok=True)
    load_dataset = _ml["load_dataset"]
    tqdm         = _ml["tqdm"]

    def _get_q_and_sol(ds_name, split, idx, cache):
        if ds_name not in cache:
            _log(f"Downloading source dataset: {ds_name} …")
            if ds_name == "taco":
                cache[ds_name] = load_dataset("BAAI/TACO", trust_remote_code=True)
            elif ds_name == "apps":
                cache[ds_name] = load_dataset("codeparrot/apps", trust_remote_code=True)
            elif ds_name == "code_contests":
                cache[ds_name] = load_dataset("deepmind/code_contests")
            elif ds_name == "open-r1/codeforces":
                cache[ds_name] = load_dataset("open-r1/codeforces")
            else:
                return None, None

        bench = cache[ds_name][split][int(idx)]
        q, sol = None, ""

        if ds_name == "code_contests":
            q = bench.get("description")
            if bench.get("solutions"):
                cpp = [s["solution"] for s in bench["solutions"] if s.get("language") == 2]
                sol = cpp[0] if cpp else bench["solutions"][0]["solution"]

        elif ds_name in ("taco", "apps"):
            q = bench.get("question")
            try:
                sols = json.loads(bench.get("solutions") or "[]")
                if sols:
                    sol = sols[0]
            except Exception:
                pass

        elif ds_name == "open-r1/codeforces":
            q = bench.get("description", "")
            if bench.get("input_format"):
                q += "\n\nInput\n\n" + bench["input_format"]
            if bench.get("output_format"):
                q += "\n\nOutput\n\n" + bench["output_format"]
            if bench.get("examples"):
                q += "\n\nExamples"
                for ex in bench["examples"]:
                    if "input" in ex:
                        q += "\n\nInput\n\n" + ex["input"]
                    if "output" in ex:
                        q += "\n\nOutput\n\n" + ex["output"]
            if bench.get("note"):
                q += "\n\nNote\n\n" + bench["note"]
            if bench.get("solutions"):
                sol = bench["solutions"][0]

        return q, sol

    _log("Loading nvidia/OpenCodeReasoning-2 metadata …")
    ocr2 = load_dataset("nvidia/OpenCodeReasoning-2")

    seen_ids: set = set()
    rows: list = []
    ds_cache: dict = {}
    current_ds: Optional[str] = None

    # Process both splits — OCR-2 has separate cpp/python question sets.
    # We generate C++ solutions for everything, so we want all unique questions
    # regardless of which split they originally came from.
    for split_name in ["cpp", "python"]:
        if split_name not in ocr2:
            continue

        items = sorted(list(ocr2[split_name]), key=lambda x: x["dataset"])
        _log(f"Processing {len(items)} OCR-2 entries (split={split_name}) …")

        for item in tqdm(items, desc="Building question set"):
            ds_name = item["dataset"]

            # Flush the previous dataset from RAM + disk cache when we move on
            if ds_name != current_ds:
                if current_ds and current_ds in ds_cache:
                    _log(f"Releasing RAM for: {current_ds}")
                    del ds_cache[current_ds]
                    gc.collect()
                    # Delete HF disk cache for that dataset to reclaim storage
                    ds_slug = current_ds.replace("/", "___")
                    for root, dirs, _ in os.walk(cache_dir):
                        for d in dirs:
                            if ds_slug in d or current_ds.split("/")[-1] in d:
                                shutil.rmtree(os.path.join(root, d), ignore_errors=True)
                current_ds = ds_name

            q, sol = _get_q_and_sol(ds_name, item["split"], item["index"], ds_cache)
            if q and item["question_id"] not in seen_ids:
                seen_ids.add(item["question_id"])
                row = copy.deepcopy(dict(item))
                row.update({"question": q, "solution": sol,
                             "r1_generation": "", "qwq_critique": ""})
                rows.append(row)

        ds_cache.clear()
        gc.collect()

    out = output_dir / "open_code_reasoning_questions.jsonl"
    jdump(rows, out)
    _log(f"Saved {len(rows)} unique questions → {out}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 1b — Filter questions by token length
# ─────────────────────────────────────────────────────────────────────────────
def filter_questions(q_file: Path, filter_len: int = 3200) -> Path:
    _log(f"Filtering questions (max {filter_len} tokens, DeepSeek-R1-0528 tokenizer) …")
    AutoTokenizer = _ml["AutoTokenizer"]
    tqdm          = _ml["tqdm"]
    tok = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-R1-0528")
    data = jload(q_file)
    kept = [s for s in tqdm(data, desc="Tokenising") if
            len(tok.encode(s["question"], add_special_tokens=True)) <= filter_len]
    _log(f"Dropped {len(data)-len(kept)} / {len(data)} (too long)")
    jdump(kept, q_file)
    _log(f"Saved {len(kept)} questions → {q_file}")
    return q_file


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 1c — Subsample (optional)
# ─────────────────────────────────────────────────────────────────────────────
def subsample_questions(q_file: Path, n_keep: int):
    q_full = q_file.with_stem(q_file.stem + "_full")
    if not q_full.exists():
        shutil.copy(q_file, q_full)
        _log(f"Saved full set → {q_full}")
    with q_full.open() as fin, q_file.open("w") as fout:
        for i, line in enumerate(fin):
            if i >= n_keep:
                break
            fout.write(line)
    _log(f"Subsampled to {n_keep} questions → {q_file}")


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 2 — Generate solutions via NVIDIA NIM
# ─────────────────────────────────────────────────────────────────────────────
def generate_solutions(
    q_file: Path,
    gen_dir: Path,
    nvidia_api_key: str,
    prompt_template: str,
    nim_model: str,
    max_tokens: int,
    temperature: float,
    num_seeds: int,
) -> Path:
    _section("STAGE 2 — Generate solutions via NVIDIA NIM")
    gen_dir.mkdir(parents=True, exist_ok=True)
    output_file = gen_dir / "output.jsonl"

    OpenAI = _ml["OpenAI"]
    tqdm   = _ml["tqdm"]
    client = OpenAI(
        base_url="https://integrate.api.nvidia.com/v1",
        api_key=nvidia_api_key,
    )
    questions = jload(q_file)
    total = len(questions) * num_seeds
    _log(f"Generating {len(questions)} questions × {num_seeds} seed(s) = {total} API calls")

    with open(output_file, "w") as fout:
        for q in tqdm(questions, desc="Generating"):
            prompt = prompt_template.format(question=q["question"])
            for seed in range(num_seeds):
                for attempt in range(3):          # retry up to 3× on transient errors
                    try:
                        resp = client.chat.completions.create(
                            model=nim_model,
                            messages=[{"role": "user", "content": prompt}],
                            max_tokens=max_tokens,
                            temperature=temperature,
                            seed=seed,
                        )
                        text   = resp.choices[0].message.content or ""
                        reason = resp.choices[0].finish_reason or "stop"
                        break
                    except Exception as exc:
                        _log(f"API error (qid={q.get('question_id','?')}, "
                             f"seed={seed}, attempt={attempt+1}/3): {exc}")
                        if attempt == 2:
                            text, reason = "", "error"
                        else:
                            time.sleep(5 * (attempt + 1))

                fout.write(json.dumps({**q, "output": text, "finish_reason": reason}) + "\n")

    _log(f"Solutions saved → {output_file}")
    return output_file


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 3 — Filter solutions
# ─────────────────────────────────────────────────────────────────────────────
def filter_solutions(gen_file: Path, dataset_dir: Path) -> Path:
    _section("STAGE 3 — Filter solutions")
    dataset_dir.mkdir(parents=True, exist_ok=True)

    data = [s for s in jload(gen_file) if s is not None]
    _log(f"Loaded {len(data)} generated samples")

    THINK_START, THINK_END = "<think>", "</think>"

    for sample in data:
        sample.setdefault("is_valid_sample", True)
        output = sample["output"]
        end_i  = output.find(THINK_END)

        if end_i == -1:
            # No closing </think> — reject
            sample["is_valid_sample"] = False
            continue

        checked = output[end_i + len(THINK_END):]
        if output.find(THINK_START) == -1:
            output = THINK_START + output   # prepend missing opening tag

        check = {"text": checked, "finish_reason": sample.get("finish_reason", "stop")}
        if _post_process(check, keep_explanations=True, do_ast_check=False) is None:
            sample["is_valid_sample"] = False
        else:
            sample["output"] = output

    valid = [s for s in data if s.get("is_valid_sample", False)]
    pct   = 100 * len(valid) / max(len(data), 1)
    _log(f"Valid: {len(valid)} / {len(data)} ({pct:.1f}%)")

    out = dataset_dir / "open_code_reasoning.jsonl"
    with open(out, "w") as f:
        for s in valid:
            f.write(json.dumps(s) + "\n")
    _log(f"Filtered dataset → {out}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 4 — Fine-tune (BF16 LoRA)
# ─────────────────────────────────────────────────────────────────────────────
def finetune(
    filtered_file: Path,
    ft_dir: Path,
    base_model: str,
) -> Path:
    _section("STAGE 4 — BF16 LoRA fine-tune")
    ft_dir.mkdir(parents=True, exist_ok=True)

    torch                = _ml["torch"]
    load_dataset         = _ml["load_dataset"]
    AutoTokenizer        = _ml["AutoTokenizer"]
    AutoModelForCausalLM = _ml["AutoModelForCausalLM"]
    TrainingArguments    = _ml["TrainingArguments"]
    LoraConfig           = _ml["LoraConfig"]
    SFTTrainer           = _ml["SFTTrainer"]
    EVAL_STRATEGY_KEY    = _ml["EVAL_STRATEGY_KEY"]

    # ── Data ─────────────────────────────────────────────────────────────────
    ds = load_dataset("json", data_files=str(filtered_file), split="train")
    ds = ds.filter(
        lambda x: isinstance(x.get("question"), str)
        and isinstance(x.get("output"), str)
        and len(x["output"].strip()) > 0
    )
    _log(f"Training samples after filter: {len(ds)}")
    if len(ds) == 0:
        raise RuntimeError(
            "No valid training samples — check the generation / filtering steps."
        )

    # ── Tokenizer ─────────────────────────────────────────────────────────────
    tok = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def _to_text(ex):
        msgs = [
            {"role": "system",    "content": "You are a helpful coding assistant."},
            {"role": "user",      "content": ex["question"]},
            {"role": "assistant", "content": ex["output"]},
        ]
        return {"text": tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False
        )}

    ds      = ds.map(_to_text, remove_columns=ds.column_names)
    n_eval  = max(1, int(len(ds) * 0.01))
    splits  = ds.train_test_split(test_size=n_eval, seed=42)
    _log(f"Train: {len(splits['train'])}  Eval: {len(splits['test'])}")

    # ── Model (bf16, no quantization) ────────────────────────────────────────
    # Full bf16 LoRA: base model weights in bfloat16, LoRA adapter weights also
    # in bfloat16. No 4-bit compression — uses ~14 GB VRAM for the 7B model,
    # well within an A100-80GB budget and avoids quantization noise.
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.config.use_cache = False

    # ── LoRA (adapter weights kept in bf16) ───────────────────────────────────
    peft_cfg = LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        lora_dtype=torch.bfloat16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )

    # ── TrainingArguments ─────────────────────────────────────────────────────
    training_kwargs = {
        "output_dir":                    str(ft_dir / "checkpoints"),
        "per_device_train_batch_size":   2,
        "per_device_eval_batch_size":    2,
        "gradient_accumulation_steps":   8,
        "learning_rate":                 2e-4,
        "num_train_epochs":              1,
        "bf16":                          True,
        "gradient_checkpointing":        True,
        "logging_steps":                 10,
        "save_steps":                    200,
        _EVAL_STRATEGY_KEY:              "steps",
        "eval_steps":                    200,
        "warmup_ratio":                  0.03,
        "lr_scheduler_type":             "cosine",
        "report_to":                     "none",
    }
    train_args = TrainingArguments(**training_kwargs)

    # ── Trainer ───────────────────────────────────────────────────────────────
    trainer = SFTTrainer(
        model=model,
        tokenizer=tok,
        train_dataset=splits["train"],
        eval_dataset=splits["test"],
        dataset_text_field="text",
        max_seq_length=4096,
        packing=True,
        peft_config=peft_cfg,
        args=train_args,
    )

    _log("Training …")
    trainer.train()

    adapter_dir = ft_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))
    _log(f"Adapter saved → {adapter_dir}")
    return adapter_dir


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 5 — Push to HuggingFace Hub
# ─────────────────────────────────────────────────────────────────────────────
def push_to_hub(
    adapter_dir: Path,
    ft_dir: Path,
    hf_token: str,
    hf_username: str,
    base_model: str,
) -> Path:
    _section("STAGE 5 — Push to HuggingFace Hub")

    torch                  = _ml["torch"]
    AutoTokenizer          = _ml["AutoTokenizer"]
    AutoPeftModelForCausalLM = _ml["AutoPeftModelForCausalLM"]
    HfApi                  = _ml["HfApi"]
    login                  = _ml["login"]

    login(token=hf_token)

    repo_adapter = f"{hf_username}/qwen2.5-coder-7b-ocr2-lora"
    repo_merged  = f"{hf_username}/qwen2.5-coder-7b-ocr2-sft"
    merged_dir   = ft_dir / "merged"

    tok = AutoTokenizer.from_pretrained(str(adapter_dir), use_fast=True)

    # Push LoRA adapter (small, fast)
    _log(f"Pushing LoRA adapter → {repo_adapter} …")
    api = HfApi()
    api.upload_folder(
        folder_path=str(adapter_dir),
        repo_id=repo_adapter,
        repo_type="model",
        commit_message="Add QLoRA adapter (OCR-2 C++ solutions)",
    )
    tok.push_to_hub(repo_adapter)
    _log(f"Adapter pushed → https://huggingface.co/{repo_adapter}")

    # Merge adapter into base weights
    _log("Merging LoRA into base weights …")
    peft_model = AutoPeftModelForCausalLM.from_pretrained(
        str(adapter_dir), torch_dtype=torch.bfloat16, device_map="auto"
    )
    merged = peft_model.merge_and_unload()

    merged_dir.mkdir(parents=True, exist_ok=True)
    _log("Saving merged model locally …")
    merged.save_pretrained(str(merged_dir), safe_serialization=True, max_shard_size="5GB")
    tok.save_pretrained(str(merged_dir))

    _log(f"Pushing merged model → {repo_merged} …")
    merged.push_to_hub(repo_merged, safe_serialization=True, max_shard_size="5GB")
    tok.push_to_hub(repo_merged)
    _log(f"Merged model pushed → https://huggingface.co/{repo_merged}")

    return merged_dir


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="OCR-2 end-to-end pipeline (single A100)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Credentials ───────────────────────────────────────────────────────────
    parser.add_argument(
        "--nvidia_api_key", default=os.environ.get("NVIDIA_API_KEY", ""),
        help="NVIDIA NIM API key (or set NVIDIA_API_KEY env var)",
    )
    parser.add_argument(
        "--hf_token", default=os.environ.get("HF_TOKEN", ""),
        help="HuggingFace token with write access (or set HF_TOKEN env var)",
    )

    # ── Identity ──────────────────────────────────────────────────────────────
    parser.add_argument("--hf_username", default="belaleatsbanana",
                        help="HF username — models are pushed here")

    # ── Paths ─────────────────────────────────────────────────────────────────
    parser.add_argument("--output_dir", default="./data",
                        help="Root directory for all pipeline outputs")

    # ── Data options ──────────────────────────────────────────────────────────
    parser.add_argument(
        "--n_questions", type=int, default=0,
        help="Questions to keep after downloading (0 = keep all ~34 k, default)",
    )
    parser.add_argument("--filter_len", type=int, default=3200,
                        help="Max question token length (DeepSeek-R1-0528 tokenizer)")

    # ── Generation options ────────────────────────────────────────────────────
    parser.add_argument(
        "--nim_model", default="deepseek-ai/deepseek-r1",
        help="NVIDIA NIM model for solution generation",
    )
    parser.add_argument("--max_tokens", type=int, default=8192,
                        help="Max tokens per NIM response")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument(
        "--num_seeds", type=int, default=1,
        help="Solution attempts per question (each uses a different seed)",
    )

    # ── Training options ──────────────────────────────────────────────────────
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-Coder-7B-Instruct",
                        help="Base model for fine-tuning")

    # ── Stage control ─────────────────────────────────────────────────────────
    parser.add_argument(
        "--skip", nargs="*", default=[],
        choices=["questions", "generate", "filter", "finetune", "push"],
        help="Explicitly skip these stages",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Auto-skip stages whose output files already exist",
    )

    args = parser.parse_args()

    # Load ML packages now (guaranteed installed)
    _import_ml()

    # ── Validate ──────────────────────────────────────────────────────────────
    if not args.nvidia_api_key:
        parser.error("--nvidia_api_key is required (or export NVIDIA_API_KEY=...)")
    if not args.hf_token:
        parser.error("--hf_token is required (or export HF_TOKEN=...)")

    os.environ["NVIDIA_API_KEY"] = args.nvidia_api_key
    os.environ["HF_TOKEN"]       = args.hf_token

    # ── Paths ─────────────────────────────────────────────────────────────────
    out_root     = Path(args.output_dir)
    q_file       = out_root / "open_code_reasoning_questions.jsonl"
    gen_dir      = out_root / "solution-sdg" / "generation"
    gen_file     = gen_dir  / "output.jsonl"
    dataset_dir  = out_root / "solution-sdg" / "filtered" / "dataset"
    filtered_file = dataset_dir / "open_code_reasoning.jsonl"
    ft_dir       = out_root / "finetune_qwen25coder7b"
    adapter_dir  = ft_dir   / "adapter"

    hf_home = out_root / ".hf_cache"
    hf_home.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(hf_home))
    cache_dir = str(hf_home)

    # ── Skip logic ────────────────────────────────────────────────────────────
    skip = set(args.skip)
    if args.resume:
        if q_file.exists():
            skip.add("questions")
            _log("--resume: questions output found, skipping.")
        if gen_file.exists():
            skip.add("generate")
            _log("--resume: generation output found, skipping.")
        if filtered_file.exists():
            skip.add("filter")
            _log("--resume: filter output found, skipping.")
        if adapter_dir.exists():
            skip.add("finetune")
            _log("--resume: adapter found, skipping finetune.")

    # ── Load prompt template ──────────────────────────────────────────────────
    script_dir    = Path(__file__).parent
    prompt_yaml   = script_dir / "prompts" / "generate_cpp_soln.yaml"
    if prompt_yaml.exists():
        import yaml as _yaml
        with open(prompt_yaml) as f:
            prompt_template = _yaml.safe_load(f)["user"]
    else:
        # Inline fallback so the script works outside the repo
        prompt_template = (
            "You are a helpful and harmless assistant. Think step-by-step.\n\n"
            "Use C++ only. Provide the final solution in a ```cpp block.\n\n"
            "{question}"
        )

    # ─────────────────────────────────────────────────────────────────────────
    start = time.time()

    # Stage 1 — Questions
    if "questions" not in skip:
        prepare_questions(out_root, cache_dir)
        filter_questions(q_file, args.filter_len)
        if args.n_questions > 0:
            subsample_questions(q_file, args.n_questions)
    else:
        _log("Skipping stage: questions")

    # Stage 2 — Generate
    if "generate" not in skip:
        generate_solutions(
            q_file=q_file,
            gen_dir=gen_dir,
            nvidia_api_key=args.nvidia_api_key,
            prompt_template=prompt_template,
            nim_model=args.nim_model,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            num_seeds=args.num_seeds,
        )
    else:
        _log("Skipping stage: generate")

    # Stage 3 — Filter
    if "filter" not in skip:
        filter_solutions(gen_file, dataset_dir)
    else:
        _log("Skipping stage: filter")

    # Stage 4 — Fine-tune
    if "finetune" not in skip:
        adapter_dir = finetune(
            filtered_file=filtered_file,
            ft_dir=ft_dir,
            base_model=args.base_model,
        )
    else:
        _log("Skipping stage: finetune")
        if not adapter_dir.exists():
            _log(f"WARNING: adapter not found at {adapter_dir} — push stage may fail.")

    # Stage 5 — Push
    if "push" not in skip:
        push_to_hub(
            adapter_dir=adapter_dir,
            ft_dir=ft_dir,
            hf_token=args.hf_token,
            hf_username=args.hf_username,
            base_model=args.base_model,
        )
    else:
        _log("Skipping stage: push")

    elapsed = datetime.timedelta(seconds=int(time.time() - start))
    _section(f"Pipeline complete  (total time: {elapsed})")


if __name__ == "__main__":
    main()
