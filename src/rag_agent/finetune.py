"""Export user feedback & traces into Unsloth SFT/DPO/GRPO datasets and Colab/Kaggle notebooks."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

from rag_agent.agent import SYSTEM_PROMPT
from rag_agent.chat_store import ChatStore


def collect_training_data(
    chat_store: ChatStore,
    logs_dir: Path,
    *,
    include_high_conf_traces: bool = False,
    min_trace_rerank: float = 0.85,
) -> dict[str, list[dict[str, Any]]]:
    """Build SFT, DPO, and GRPO training examples from saved feedback and optional traces."""
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    grpo_rows: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()

    for rec in chat_store.list_feedback_records():
        prompt = str(rec.get("question") or "").strip()
        original = str(rec.get("content") or "").strip()
        corrected = str(rec.get("corrected_answer") or "").strip()
        rating = int(rec.get("feedback_rating", 0))
        sources = rec.get("sources") or []
        expected_sources = sorted(
            {str(s.get("filename")) for s in sources if s.get("filename")}
        )
        if not prompt:
            continue

        chosen = corrected or (original if rating == 1 else "")
        if chosen:
            seen_prompts.add(prompt)
            sft_rows.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": chosen},
                    ],
                    "source": "correction" if corrected else "thumbs_up",
                    "workspace": rec.get("workspace", "default"),
                }
            )
            grpo_rows.append(
                {
                    "prompt": prompt,
                    "expected_sources": expected_sources,
                    "reference_answer": chosen,
                }
            )

        if rating == -1 and corrected and original and corrected != original:
            dpo_rows.append(
                {
                    "prompt": prompt,
                    "chosen": corrected,
                    "rejected": original,
                }
            )

    trace_path = logs_dir / "traces.jsonl"
    if include_high_conf_traces and trace_path.exists():
        for raw_line in trace_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not raw_line.strip():
                continue
            try:
                tr = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            q = str(tr.get("question") or "").strip()
            ans = str(tr.get("answer") or "").strip()
            score = float(tr.get("top_rerank_score") or 0.0)
            if not q or not ans or q in seen_prompts or score < min_trace_rerank:
                continue
            seen_prompts.add(q)
            expected = sorted(
                {
                    str(s.get("filename"))
                    for s in (tr.get("retrieved_sources") or [])
                    if s.get("filename")
                }
            )
            sft_rows.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": q},
                        {"role": "assistant", "content": ans},
                    ],
                    "source": "high_conf_trace",
                    "workspace": tr.get("workspace", "default"),
                }
            )
            grpo_rows.append(
                {
                    "prompt": q,
                    "expected_sources": expected,
                    "reference_answer": ans,
                }
            )

    return {"sft": sft_rows, "dpo": dpo_rows, "grpo": grpo_rows}


def _code_cell(lines: list[str]) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines else []),
    }


def _md_cell(lines: list[str]) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines else []),
    }


def build_unsloth_notebook(
    base_model: str = "unsloth/Qwen3-4B-unsloth-bnb-4bit",
    mode: str = "all",
) -> dict[str, Any]:
    """Generate a ready-to-run Colab/Kaggle Unsloth QLoRA + DPO/GRPO notebook."""
    cells = [
        _md_cell(
            [
                "# Nullis — Fine-Tune Your Local Model with Unsloth",
                "",
                "Upload `sft_dataset.jsonl`, `dpo_dataset.jsonl`, and `grpo_dataset.jsonl` from the exported ZIP into your Colab/Kaggle working directory, then run top-to-bottom on a free T4 GPU.",
            ]
        ),
        _code_cell(
            [
                "%%capture",
                "!pip install -U unsloth trl datasets accelerate bitsandbytes",
            ]
        ),
        _code_cell(
            [
                "from unsloth import FastLanguageModel",
                "import torch",
                "",
                f'BASE_MODEL = "{base_model}"',
                f'TRAINING_MODE = "{mode}"  # "sft", "dpo", "grpo", or "all"',
                "MAX_SEQ_LENGTH = 4096",
                "",
                "model, tokenizer = FastLanguageModel.from_pretrained(",
                "    model_name=BASE_MODEL,",
                "    max_seq_length=MAX_SEQ_LENGTH,",
                "    dtype=None,",
                "    load_in_4bit=True,",
                ")",
                "",
                "model = FastLanguageModel.get_peft_model(",
                "    model,",
                "    r=16,",
                "    target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],",
                "    lora_alpha=16,",
                "    lora_dropout=0,",
                "    bias='none',",
                "    use_gradient_checkpointing='unsloth',",
                ")",
            ]
        ),
        _code_cell(
            [
                "from datasets import load_dataset",
                "from trl import SFTTrainer, SFTConfig",
                "import os",
                "",
                "if os.path.exists('sft_dataset.jsonl') and TRAINING_MODE in ('sft', 'all'):",
                "    sft_ds = load_dataset('json', data_files='sft_dataset.jsonl', split='train')",
                "    if len(sft_ds) > 0:",
                "        def format_chat(ex):",
                "            return {'text': tokenizer.apply_chat_template(ex['messages'], tokenize=False, add_generation_prompt=False)}",
                "        sft_ds = sft_ds.map(format_chat)",
                "        trainer = SFTTrainer(",
                "            model=model,",
                "            tokenizer=tokenizer,",
                "            train_dataset=sft_ds,",
                "            dataset_text_field='text',",
                "            args=SFTConfig(output_dir='out_sft', per_device_train_batch_size=2, gradient_accumulation_steps=4, max_steps=60, learning_rate=2e-4, logging_steps=5),",
                "        )",
                "        trainer.train()",
            ]
        ),
        _code_cell(
            [
                "from trl import DPOTrainer, DPOConfig",
                "",
                "if os.path.exists('dpo_dataset.jsonl') and TRAINING_MODE in ('dpo', 'all'):",
                "    dpo_ds = load_dataset('json', data_files='dpo_dataset.jsonl', split='train')",
                "    if len(dpo_ds) > 0:",
                "        dpo_trainer = DPOTrainer(",
                "            model=model,",
                "            ref_model=None,",
                "            tokenizer=tokenizer,",
                "            train_dataset=dpo_ds,",
                "            args=DPOConfig(output_dir='out_dpo', per_device_train_batch_size=1, gradient_accumulation_steps=4, max_steps=40, learning_rate=5e-5, beta=0.1),",
                "        )",
                "        dpo_trainer.train()",
            ]
        ),
        _code_cell(
            [
                "import re",
                "from trl import GRPOTrainer, GRPOConfig",
                "",
                "def citation_reward_fn(completions, expected_sources=None, **kwargs):",
                "    rewards = []",
                "    for idx, comp in enumerate(completions):",
                "        text = comp if isinstance(comp, str) else str(comp)",
                "        r = 0.0",
                "        if re.search(r'\\[[^,\\]]+,\\s*p\\.\\d+\\]', text):",
                "            r += 1.0",
                "        if expected_sources and idx < len(expected_sources):",
                "            for src in expected_sources[idx]:",
                "                if src.lower() in text.lower():",
                "                    r += 1.0",
                "        rewards.append(r)",
                "    return rewards",
                "",
                "if os.path.exists('grpo_dataset.jsonl') and TRAINING_MODE in ('grpo', 'all'):",
                "    grpo_ds = load_dataset('json', data_files='grpo_dataset.jsonl', split='train')",
                "    if len(grpo_ds) > 0:",
                "        grpo_trainer = GRPOTrainer(",
                "            model=model,",
                "            processing_class=tokenizer,",
                "            reward_funcs=[citation_reward_fn],",
                "            train_dataset=grpo_ds,",
                "            args=GRPOConfig(output_dir='out_grpo', num_generations=4, per_device_train_batch_size=1, max_steps=30, learning_rate=5e-6),",
                "        )",
                "        grpo_trainer.train()",
            ]
        ),
        _code_cell(
            [
                "# Export Q4_K_M GGUF for Ollama",
                "model.save_pretrained_gguf('nullis_tuned_gguf', tokenizer, quantization_method='q4_k_m')",
                "print('Done! Download the .gguf file and run: ollama create nullis-tuned -f Modelfile.template')",
            ]
        ),
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
        },
        "cells": cells,
    }


def _to_jsonl(rows: list[dict[str, Any]]) -> str:
    return "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else "")


def build_finetune_bundle_zip(
    chat_store: ChatStore,
    logs_dir: Path,
    *,
    mode: str = "all",
    base_model: str = "unsloth/Qwen3-4B-unsloth-bnb-4bit",
    include_high_conf_traces: bool = False,
) -> tuple[bytes, dict[str, Any]]:
    """Package SFT/DPO/GRPO datasets, Unsloth notebook, and Ollama Modelfile template into ZIP bytes."""
    data = collect_training_data(
        chat_store,
        logs_dir,
        include_high_conf_traces=include_high_conf_traces,
    )
    notebook = build_unsloth_notebook(base_model=base_model, mode=mode)
    stats = {
        "sft_count": len(data["sft"]),
        "dpo_count": len(data["dpo"]),
        "grpo_count": len(data["grpo"]),
        "mode": mode,
        "base_model": base_model,
    }
    modelfile_template = (
        "FROM ./unsloth.Q4_K_M.gguf\n"
        "PARAMETER temperature 0.15\n"
        "PARAMETER num_ctx 8192\n"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("sft_dataset.jsonl", _to_jsonl(data["sft"]))
        zf.writestr("dpo_dataset.jsonl", _to_jsonl(data["dpo"]))
        zf.writestr("grpo_dataset.jsonl", _to_jsonl(data["grpo"]))
        zf.writestr("unsloth_finetune.ipynb", json.dumps(notebook, indent=2))
        zf.writestr("Modelfile.template", modelfile_template)
        zf.writestr("manifest.json", json.dumps(stats, indent=2))
    return buf.getvalue(), stats
