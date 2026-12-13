"""Export user feedback & traces into safe QLoRA GRPO / SEAL / DPO Unsloth datasets & notebooks."""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any

from rag_agent.agent import SYSTEM_PROMPT
from rag_agent.chat_store import ChatStore
from rag_agent.config import resolve_bundled_eval_dir

_PII_SCRUB_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"), "[REDACTED_IBAN]"),
    (re.compile(r"(?<!\d)(?:\d{4}[- ]?){3}\d{4}(?!\d)|\b\d{13,19}\b"), "[REDACTED_CARD]"),
    (
        re.compile(r"(?<!\d)(?:\+\d{1,3}[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?!\d)"),
        "[REDACTED_PHONE]",
    ),
)

_REFUSAL_HINTS = (
    "not found",
    "not mentioned",
    "insufficient evidence",
    "cannot find",
    "no information",
    "not specified",
    "unable to determine",
)
_CLARIFY_HINTS = (
    "clarify",
    "which workspace",
    "could you specify",
    "please specify",
    "more context",
    "ambiguous",
)


def _norm_prompt_hash(prompt: str) -> str:
    norm = re.sub(r"\s+", " ", (prompt or "").strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def scrub_pii_text_basic(text: str) -> tuple[str, int]:
    """Scrub sensitive client identifiers offline before writing Colab/Kaggle ZIPs."""
    out = str(text or "")
    hits = 0
    for pat, repl in _PII_SCRUB_PATTERNS:
        out, n = pat.subn(repl, out)
        hits += n
    return out, hits


def load_eval_prompt_hashes(eval_dir: Path | None = None) -> set[str]:
    """Load SHA-256 hashes of all local evaluation prompts to prevent benchmark leakage."""
    root = Path(eval_dir) if eval_dir is not None else resolve_bundled_eval_dir()
    hashes: set[str] = set()
    if not root.exists():
        return hashes
    for jf in list(root.glob("*.json")) + list((root / "pillars").glob("*.json")):
        if jf.name.startswith("results_"):
            continue
        try:
            payload = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        q_list = payload.get("questions") if isinstance(payload, dict) else payload
        if not isinstance(q_list, list):
            continue
        for item in q_list:
            if isinstance(item, dict) and item.get("question"):
                hashes.add(_norm_prompt_hash(str(item["question"])))
    return hashes


def analyze_dataset_balance(sft_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit dataset mix toward 1/3 tool/RAG, 1/3 clarify, 1/3 restraint/refusal."""
    total = len(sft_rows)
    counts = {"tool_or_rag": 0, "clarify": 0, "refusal": 0}
    for row in sft_rows:
        msgs = row.get("messages") or []
        ans = str(msgs[-1].get("content") or "").lower() if msgs else ""
        if any(h in ans for h in _REFUSAL_HINTS):
            counts["refusal"] += 1
        elif any(h in ans for h in _CLARIFY_HINTS):
            counts["clarify"] += 1
        else:
            counts["tool_or_rag"] += 1

    refusal_share = (counts["refusal"] / total) if total else 0.0
    warnings: list[str] = []
    if total >= 3 and refusal_share < 0.15:
        warnings.append(
            f"Low restraint/refusal share ({refusal_share:.0%}); add unanswerable/clarification "
            "examples toward a balanced ~1/3 split before training small 4B models."
        )
    return {
        "total": total,
        "counts": counts,
        "refusal_share": round(refusal_share, 4),
        "warnings": warnings,
    }


def build_seal_study_edits(sft_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Format atomic MIT SEAL-style self-edit study tuples from curated Q&A examples."""
    edits: list[dict[str, Any]] = []
    for row in sft_rows:
        msgs = row.get("messages") or []
        user_q = ""
        ans = ""
        for m in msgs:
            if m.get("role") == "user":
                user_q = str(m.get("content") or "")
            elif m.get("role") == "assistant":
                ans = str(m.get("content") or "")
        if not user_q or not ans:
            continue
        edits.append(
            {
                "study_prompt": f"Verify and retain grounded fact for query: {user_q}",
                "atomic_edit": ans,
                "source_type": row.get("source", "feedback"),
                "workspace": row.get("workspace", "default"),
            }
        )
    return edits


def collect_training_data(
    chat_store: ChatStore,
    logs_dir: Path,
    *,
    include_high_conf_traces: bool = False,
    min_trace_rerank: float = 0.85,
    scrub_pii: bool = True,
    decontaminate: bool = True,
    eval_dir: Path | None = None,
) -> dict[str, Any]:
    """Build decontaminated, PII-scrubbed SFT, DPO, GRPO, and SEAL datasets."""
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    grpo_rows: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    decontaminated_count = 0
    pii_scrubbed_count = 0
    eval_hashes = load_eval_prompt_hashes(eval_dir) if decontaminate else set()

    def _clean(text: str) -> str:
        nonlocal pii_scrubbed_count
        if not scrub_pii or not text:
            return text
        cleaned, n = scrub_pii_text_basic(text)
        pii_scrubbed_count += n
        return cleaned

    for rec in chat_store.list_feedback_records():
        raw_prompt = str(rec.get("question") or "").strip()
        raw_original = str(rec.get("content") or "").strip()
        raw_corrected = str(rec.get("corrected_answer") or "").strip()
        if not raw_prompt:
            continue
        if decontaminate and _norm_prompt_hash(raw_prompt) in eval_hashes:
            decontaminated_count += 1
            continue

        prompt = _clean(raw_prompt)
        original = _clean(raw_original)
        corrected = _clean(raw_corrected)
        rating = int(rec.get("feedback_rating", 0))
        sources = rec.get("sources") or []
        expected_sources = sorted(
            {str(s.get("filename")) for s in sources if s.get("filename")}
        )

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
            raw_q = str(tr.get("question") or "").strip()
            raw_ans = str(tr.get("answer") or "").strip()
            score = float(tr.get("top_rerank_score") or 0.0)
            if not raw_q or not raw_ans or score < min_trace_rerank:
                continue
            if decontaminate and _norm_prompt_hash(raw_q) in eval_hashes:
                decontaminated_count += 1
                continue
            q = _clean(raw_q)
            ans = _clean(raw_ans)
            if q in seen_prompts:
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

    seal_rows = build_seal_study_edits(sft_rows)
    balance_report = analyze_dataset_balance(sft_rows)
    return {
        "sft": sft_rows,
        "dpo": dpo_rows,
        "grpo": grpo_rows,
        "seal": seal_rows,
        "decontaminated_count": decontaminated_count,
        "pii_scrubbed_count": pii_scrubbed_count,
        "balance_report": balance_report,
    }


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
    mode: str = "grpo",
) -> dict[str, Any]:
    """Generate a ready-to-run Colab/Kaggle Unsloth QLoRA GRPO + SEAL + DPO notebook."""
    norm_mode = mode if mode in {"grpo", "sft", "dpo", "all"} else "grpo"
    base_model_lit = json.dumps(str(base_model or "unsloth/Qwen3-4B-unsloth-bnb-4bit"))
    mode_lit = json.dumps(norm_mode)
    cells = [
        _md_cell(
            [
                "# Nullis — Restraint-Safe Fine-Tuning with Unsloth (Default: QLoRA GRPO)",
                "",
                "Defaults to verifiable-reward **GRPO** (preserving general benchmarks and 4B refusal restraint). Upload `grpo_dataset.jsonl`, `seal_study_edits.jsonl`, `sft_dataset.jsonl`, and `dpo_dataset.jsonl` into Colab/Kaggle.",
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
                f"BASE_MODEL = {base_model_lit}",
                f'TRAINING_MODE = {mode_lit}  # Recommended default: "grpo" (or "sft", "dpo", "all")',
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
                "import json, os, re",
                "from datasets import load_dataset",
                "from trl import GRPOTrainer, GRPOConfig",
                "",
                "def verifiable_composite_reward(completions, expected_sources=None, reference_answer=None, **kwargs):",
                "    rewards = []",
                "    for idx, comp in enumerate(completions):",
                "        text = comp if isinstance(comp, str) else str(comp)",
                "        low = text.lower()",
                "        r = 0.0",
                "        # +0.3 citation + source fidelity",
                "        if re.search(r'\\[[^,\\]]+,\\s*p\\.\\d+\\]', text):",
                "            r += 0.15",
                "        if expected_sources and idx < len(expected_sources) and any(s.lower() in low for s in expected_sources[idx]):",
                "            r += 0.15",
                "        # +0.2 structural JSON/SQL validity when structured output appears",
                "        if '{' in text and '}' in text:",
                "            try:",
                "                json.loads(text[text.find('{'):text.rfind('}')+1])",
                "                r += 0.2",
                "            except Exception:",
                "                pass",
                "        else:",
                "            r += 0.2",
                "        # +0.5 numeric fidelity OR valid restraint when reference refuses",
                "        ref = str(reference_answer[idx]) if (reference_answer and idx < len(reference_answer)) else ''",
                "        ref_low = ref.lower()",
                "        if any(m in ref_low for m in ('not found', 'insufficient evidence')):",
                "            if any(m in low for m in ('not found', 'insufficient evidence', 'cannot find')):",
                "                r += 0.5",
                "        else:",
                "            ref_nums = set(re.findall(r'\\d+(?:\\.\\d+)?', ref))",
                "            if not ref_nums or ref_nums.issubset(set(re.findall(r'\\d+(?:\\.\\d+)?', text))):",
                "                r += 0.5",
                "        rewards.append(round(r, 4))",
                "    return rewards",
                "",
                "if os.path.exists('grpo_dataset.jsonl') and TRAINING_MODE in ('grpo', 'all'):",
                "    grpo_ds = load_dataset('json', data_files='grpo_dataset.jsonl', split='train')",
                "    if len(grpo_ds) > 0:",
                "        grpo_trainer = GRPOTrainer(",
                "            model=model,",
                "            processing_class=tokenizer,",
                "            reward_funcs=[verifiable_composite_reward],",
                "            train_dataset=grpo_ds,",
                "            args=GRPOConfig(output_dir='out_grpo', num_generations=4, per_device_train_batch_size=1, max_steps=100, learning_rate=5e-6),",
                "        )",
                "        grpo_trainer.train()",
            ]
        ),
        _code_cell(
            [
                "from trl import SFTTrainer, SFTConfig, DPOTrainer, DPOConfig",
                "import os",
                "",
                "if os.path.exists('sft_dataset.jsonl') and TRAINING_MODE in ('sft', 'all'):",
                "    sft_ds = load_dataset('json', data_files='sft_dataset.jsonl', split='train')",
                "    if len(sft_ds) > 0:",
                "        sft_ds = sft_ds.map(lambda ex: {'text': tokenizer.apply_chat_template(ex['messages'], tokenize=False, add_generation_prompt=False)})",
                "        SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=sft_ds, dataset_text_field='text', args=SFTConfig(output_dir='out_sft', max_steps=60)).train()",
                "",
                "if os.path.exists('dpo_dataset.jsonl') and TRAINING_MODE in ('dpo', 'all'):",
                "    dpo_ds = load_dataset('json', data_files='dpo_dataset.jsonl', split='train')",
                "    if len(dpo_ds) > 0:",
                "        DPOTrainer(model=model, ref_model=None, tokenizer=tokenizer, train_dataset=dpo_ds, args=DPOConfig(output_dir='out_dpo', max_steps=40, beta=0.1)).train()",
            ]
        ),
        _code_cell(
            [
                "# Export Q4_K_M GGUF for Nullis Models (HF) / Ollama",
                "model.save_pretrained_gguf('nullis_tuned_gguf', tokenizer, quantization_method='q4_k_m')",
                "print('Done! Load the .gguf in Nullis or run: ollama create nullis-tuned -f Modelfile.template')",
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
    mode: str = "grpo",
    base_model: str = "unsloth/Qwen3-4B-unsloth-bnb-4bit",
    include_high_conf_traces: bool = False,
    scrub_pii: bool = True,
    decontaminate: bool = True,
    eval_dir: Path | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Package GRPO/SEAL/SFT/DPO datasets, Unsloth notebook, and Modelfile template into ZIP bytes."""
    data = collect_training_data(
        chat_store,
        logs_dir,
        include_high_conf_traces=include_high_conf_traces,
        scrub_pii=scrub_pii,
        decontaminate=decontaminate,
        eval_dir=eval_dir,
    )
    notebook = build_unsloth_notebook(base_model=base_model, mode=mode)
    stats = {
        "sft_count": len(data["sft"]),
        "dpo_count": len(data["dpo"]),
        "grpo_count": len(data["grpo"]),
        "seal_count": len(data["seal"]),
        "decontaminated_count": data["decontaminated_count"],
        "pii_scrubbed_count": data["pii_scrubbed_count"],
        "balance_report": data["balance_report"],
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
        zf.writestr("grpo_dataset.jsonl", _to_jsonl(data["grpo"]))
        zf.writestr("seal_study_edits.jsonl", _to_jsonl(data["seal"]))
        zf.writestr("sft_dataset.jsonl", _to_jsonl(data["sft"]))
        zf.writestr("dpo_dataset.jsonl", _to_jsonl(data["dpo"]))
        zf.writestr("unsloth_finetune.ipynb", json.dumps(notebook, indent=2))
        zf.writestr("Modelfile.template", modelfile_template)
        zf.writestr("manifest.json", json.dumps(stats, indent=2))
    return buf.getvalue(), stats
