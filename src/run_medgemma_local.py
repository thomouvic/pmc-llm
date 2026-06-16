"""Run self-hosted MedGemma 4B (text-only) over the curated 500-case PMC sample.

MedGemma 4B IT is a Gemma3-based image+text model. For our use case we feed
text-only chat messages; the vision tower is untouched at inference because no
image content blocks are supplied. We use `AutoModelForImageTextToText` +
`AutoProcessor` per the model card's recommended pattern, with a defensive
fallback to `AutoModelForCausalLM` + `AutoTokenizer` if the multimodal classes
are unavailable in the installed transformers version.

Mirrors the CLI shape of src.run_extraction (--variant, --out), reads the same
curated parquet, builds prompts via src.prompts, and writes a parquet that
matches the OpenRouter output schema (cost_usd is 0.0, provider="fir_self_hosted").

Usage:
  python -m src.run_medgemma_local \
      --variant full \
      --out data/results/run_google-medgemma-4b-it_full.parquet
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import torch
import yaml
from tqdm import tqdm

from src.prompts import (
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_REDACTED,
    build_user_prompt,
    parse_response,
)


MODEL_ID = "google/medgemma-4b-it"
DEFAULT_MODEL_DIR = Path("/project/def-thomo/thomo/models/medgemma-4b-it")


def _load_multimodal(model_dir: Path):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_dir)
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()
    return processor, model, "multimodal"


def _load_causal(model_dir: Path):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()
    return tok, model, "causal"


def _load_model(model_dir: Path):
    try:
        return _load_multimodal(model_dir)
    except Exception as e:
        print(f"[medgemma] multimodal load failed ({e!r}); falling back to causal LM", flush=True)
        return _load_causal(model_dir)


def _build_inputs(tok_or_proc, mode: str, system: str, user: str, device):
    """Tokenize the chat with the proper template for whichever loader succeeded."""
    if mode == "multimodal":
        # MedGemma/Gemma3 processor expects content blocks. Use text-only blocks.
        msgs = [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": [{"type": "text", "text": user}]},
        ]
        try:
            inputs = tok_or_proc.apply_chat_template(
                msgs,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
        except Exception:
            # Some Gemma3 chat templates disallow a separate system turn — fold
            # the system prompt into the first user message.
            msgs2 = [
                {"role": "user", "content": [{"type": "text", "text": f"{system}\n\n{user}"}]},
            ]
            inputs = tok_or_proc.apply_chat_template(
                msgs2,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
        return {k: v.to(device) for k, v in inputs.items()}

    # causal-LM tokenizer path
    tok = tok_or_proc
    msgs = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    try:
        prompt_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        msgs2 = [{"role": "user", "content": f"{system}\n\n{user}"}]
        prompt_text = tok.apply_chat_template(msgs2, tokenize=False, add_generation_prompt=True)
    return tok(prompt_text, return_tensors="pt", truncation=True, max_length=8192).to(device)


@torch.inference_mode()
def _generate(tok_or_proc, model, inputs, max_new_tokens: int = 1024):
    t0 = time.time()
    input_ids = inputs["input_ids"]
    prompt_tokens = int(input_ids.shape[1])

    pad_id = None
    if hasattr(tok_or_proc, "pad_token_id"):
        pad_id = tok_or_proc.pad_token_id
    elif hasattr(tok_or_proc, "tokenizer"):
        pad_id = tok_or_proc.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = getattr(model.config, "eos_token_id", None)
        if isinstance(pad_id, list):
            pad_id = pad_id[0]

    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=pad_id,
    )
    new_tokens = out[0, prompt_tokens:]
    completion_tokens = int(new_tokens.shape[0])

    if hasattr(tok_or_proc, "decode"):
        text = tok_or_proc.decode(new_tokens, skip_special_tokens=True)
    else:
        text = tok_or_proc.tokenizer.decode(new_tokens, skip_special_tokens=True)

    latency_s = time.time() - t0
    return text, prompt_tokens, completion_tokens, latency_s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cases",
        type=Path,
        default=Path("data/cache/cases_curated_500.parquet"),
    )
    ap.add_argument("--variant", choices=["full", "redacted"], required=True)
    ap.add_argument("--phenotypes", type=Path, default=Path("configs/phenotypes.yaml"))
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    args = ap.parse_args()

    df = pd.read_parquet(args.cases)
    if args.limit:
        df = df.head(args.limit)

    narrative_col = "narrative_full" if args.variant == "full" else "narrative_redacted"
    if narrative_col not in df.columns:
        raise SystemExit(f"Column {narrative_col!r} not found in {args.cases}")

    system_prompt = SYSTEM_PROMPT if args.variant == "full" else SYSTEM_PROMPT_REDACTED
    pheno = yaml.safe_load(args.phenotypes.read_text(encoding="utf-8"))["phenotypes"]

    print(f"[medgemma] loading model from {args.model_dir} ...", flush=True)
    tok_or_proc, model, mode = _load_model(args.model_dir)
    device = next(model.parameters()).device
    print(
        f"[medgemma] loaded ({mode}). CUDA={torch.cuda.is_available()} "
        f"device={device} dtype={next(model.parameters()).dtype}",
        flush=True,
    )
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        props = torch.cuda.get_device_properties(0)
        print(
            f"[medgemma] CUDA-visible: {total_b/1e9:.1f} GB total, {free_b/1e9:.1f} GB free; "
            f"device name='{props.name}' total_memory={props.total_memory/1e9:.1f} GB",
            flush=True,
        )

    rows = []
    total = len(df)
    for i, row in enumerate(tqdm(df.itertuples(index=False), total=total,
                                  desc=f"medgemma-4b [{args.variant}]")):
        case_text = getattr(row, narrative_col)
        pmid = str(row.PMID)
        try:
            inputs = _build_inputs(tok_or_proc, mode, system_prompt,
                                    build_user_prompt(case_text, pheno), device)
            text, ptoks, ctoks, lat = _generate(
                tok_or_proc, model, inputs, max_new_tokens=args.max_new_tokens
            )
            parsed = parse_response(text, pheno)
            for pid, val in parsed.items():
                rows.append({
                    "case_idx": i,
                    "pmid": pmid,
                    "patient_uid": row.patient_uid,
                    "model": MODEL_ID,
                    "provider": "fir_self_hosted",
                    "variant": args.variant,
                    "phenotype": pid,
                    "present": str(val["present"]),
                    "evidence": val["evidence"],
                    "prompt_tokens": ptoks,
                    "completion_tokens": ctoks,
                    "cost_usd": 0.0,
                    "latency_s": lat,
                })
        except Exception as e:
            print(f"[medgemma] error case {i} pmid {pmid}: {e!r}", flush=True)
            for p in pheno:
                rows.append({
                    "case_idx": i,
                    "pmid": pmid,
                    "patient_uid": row.patient_uid,
                    "model": MODEL_ID,
                    "provider": "fir_self_hosted",
                    "variant": args.variant,
                    "phenotype": p["id"],
                    "present": "error",
                    "evidence": str(e)[:200],
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cost_usd": 0.0,
                    "latency_s": 0.0,
                })

        if (i + 1) % 50 == 0:
            print(f"[medgemma] done {i+1}/{total} cases", flush=True)
            # Checkpoint to a .partial file every 50 cases so TIMEOUT doesn't
            # wipe the run. Atomic rename at the end promotes it to final.
            args.out.parent.mkdir(parents=True, exist_ok=True)
            partial = args.out.with_suffix(args.out.suffix + ".partial")
            pd.DataFrame(rows).to_parquet(partial)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(args.out)
    partial = args.out.with_suffix(args.out.suffix + ".partial")
    if partial.exists():
        partial.unlink()
    print(f"[medgemma] wrote {args.out} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
