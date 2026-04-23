# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

This is a **NVIDIA OpenCodeReasoning-2 (OCR-2) SFT pipeline** that:
1. Prepares competitive programming questions from multiple source datasets
2. Generates C++/Python solutions via NIM (NVIDIA Inference Microservices) using DeepSeek-R1
3. Filters and validates those solutions
4. Fine-tunes `Qwen/Qwen2.5-Coder-7B-Instruct` via QLoRA (4-bit) using TRL/PEFT
5. Evaluates the fine-tuned model with LiveCodeBench

The end-to-end flow is orchestrated in the Jupyter notebook `opencodereasoning2_single_a100_pipeline.ipynb`.

## Required Environment Variables

```bash
export NVIDIA_API_KEY=...   # for NIM solution generation
export HF_TOKEN=...         # for pushing model to Hugging Face (belaleatsbanana)
export HF_HOME=...          # optional, controls HF dataset/model cache location
```

## Pipeline Commands

### Step 1: Prepare questions

```bash
python pipeline/prepare_questions.py \
  --cluster local \
  --expname ocr2-single-a100 \
  --output_dir ./data
```

This runs `scripts/prepare_questions.py` (pulls from `nvidia/OpenCodeReasoning-2` + source datasets: TACO, APPS, code_contests, open-r1/codeforces) and then `scripts/filter_questions.py` (drops questions > 3200 tokens using DeepSeek-R1-0528 tokenizer).

### Step 2: Generate & filter solutions

```bash
python pipeline/prepare_solutions.py --mode demo
# or for a single A100:
python pipeline/prepare_solutions.py --mode demo_single_a100
# or full Slurm run:
python pipeline/prepare_solutions.py --mode r1
# run only specific stages:
python pipeline/prepare_solutions.py --mode demo --stages generate_solutions
```

Available modes map to YAML files in `configs/solution_sdg/`. The pipeline runs stages sequentially: `generate_solutions` → `filter_solutions`.

### Step 3: Prepare SFT data (optional pass-through)

```bash
python scripts/prepare_sft_data.py \
  --input_file data/solution-sdg-demo-a100/filtered/dataset/open_code_reasoning.jsonl \
  --output_file data/sft_ready.jsonl
```

### Step 4: Standalone filtering utilities (called by pipeline internally)

```bash
cd scripts
python functional_helpers.py filter_code_samples \
  --data_path='../data/generation/*.json*' \
  --output_dir=../data/filtered_temp \
  --output_filename=code \
  --do_ast_check=True

python functional_helpers.py filter_invalid_samples \
  --data_path='../data/filtered_temp/*.json*' \
  --output_dir=../data/filtered_final \
  --output_filename=filtered

python functional_helpers.py rename_files_to_json \
  --data_path='../data/filtered_final/*.json*'
```

## Architecture

```
pipeline/
  prepare_questions.py   # Orchestrates scripts/ via nemo_skills.pipeline.cli.run_cmd
  prepare_solutions.py   # Reads a YAML config, runs generate_solutions → filter_solutions stages

scripts/
  prepare_questions.py   # Pulls nvidia/OpenCodeReasoning-2, joins with source dataset text
  filter_questions.py    # Drops questions > 3200 tokens (DeepSeek-R1-0528 tokenizer)
  functional_helpers.py  # Fire CLI: filter_code_samples, filter_invalid_samples, rename_files_to_json
  output_processing.py   # check_generation / post_process_generation — validates model output format
  prepare_sft_data.py    # Pass-through JSONL formatter (placeholder for NeMo-Skills SFT prep)

configs/solution_sdg/
  demo.yaml              # Local cluster, NIM NVIDIA endpoint, 1 seed, cpp
  r1.yaml                # Slurm, local DeepSeek-R1 on H100s, 32 seeds, cpp

prompts/
  generate_cpp_soln.yaml    # System prompt requiring ```cpp code block + <think> reasoning
  generate_python_soln.yaml # System prompt requiring ```python code block + input()/print()
```

### Key dependency: NeMo-Skills

The pipeline/ scripts call `nemo_skills.pipeline.cli` (`run_cmd`, `generate`, `wrap_arguments`). These expect the repo to be mounted at `/nemo_run/code/recipes/opencodereasoning/` — the notebook creates this symlink automatically.

### Solution filtering logic (`functional_helpers.py` → `output_processing.py`)

`filter_code_samples` strips `<think>…</think>` reasoning, then calls `post_process_generation` which:
- Rejects on `finish_reason == "length"`, empty/too-short output, non-ASCII start, placeholder text
- Extracts the final fenced code block (` ```python ` / ` ```cpp `)
- Optionally runs `ast.parse()` for Python AST validity
- Sets `sample["is_valid_sample"] = False` for rejects

`filter_invalid_samples` then removes all records where `is_valid_sample` is falsy.

### QLoRA fine-tuning (notebook cell 15)

- Base model: `Qwen/Qwen2.5-Coder-7B-Instruct`
- 4-bit NF4 quantization via BitsAndBytes
- LoRA rank 64, alpha 128, all attention + MLP projection modules
- `SFTTrainer` with packing, max_seq_length 4096
- Adapter pushed to `belaleatsbanana/qwen2.5-coder-7b-ocr2-lora`; merged model to `belaleatsbanana/qwen2.5-coder-7b-ocr2-sft`

### Evaluation

LiveCodeBench is cloned and installed as a package; evaluated via:
```bash
python -m lcb_runner.runner.main \
  --model Qwen/Qwen2.5-Coder-7B-Instruct \
  --scenario codegeneration \
  --local_model_path ./data/finetune_qwen25coder7b/merged \
  --evaluate --release_version release_v6 --tensor_parallel_size 1 --n 1
```

## Adding a New Pipeline Config

Copy `configs/solution_sdg/demo.yaml`, rename it (e.g. `my_config.yaml`), then run:
```bash
python pipeline/prepare_solutions.py --mode my_config
```
The `--mode` argument is auto-discovered from YAML filenames in `configs/solution_sdg/`.
