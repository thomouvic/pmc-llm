"""Build a frontier reference for the deployability paper by driving a frontier
*CLI* (Claude Code or Codex) headlessly, one single-turn call per PMC case.

Why a CLI and not the paid API: PLAN.md sec. 13. We run the bare model as an
adjudicator (no tools, no chain-of-thought trajectory, fixed prompt) and log the
exact model version + run date the tool reports, so the reference is reproducible
even though CLI version pinning is weaker than an API model id.

One call per case (the prompt asks for all six phenotypes at once). Output is a
resumable JSONL checkpoint (one record per case) plus a final tidy parquet with
one row per (case, phenotype) cell, matching the long shape used by the pipeline.

Usage (from repo root):
  python -m src.frontier_reference --judge claude --model claude-opus-4-8 \
      --out data/results/frontier_claude.parquet

  python -m src.frontier_reference --judge codex --model gpt-5 \
      --out data/results/frontier_codex.parquet

Compliance: PMC only. Never point this at i2b2/n2c2 text (PLAN.md sec. 6, 13).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

import pandas as pd

PHENOTYPES = ["t2dm", "ckd", "aki", "heart_failure", "hypertension", "obesity"]
VALID_LABELS = {"yes", "no", "uncertain"}


# --------------------------------------------------------------------------- #
# Judge adapters: each takes a fully-rendered prompt string, returns the raw
# model text plus provenance (the exact model version the tool reports).
# --------------------------------------------------------------------------- #
@dataclass
class JudgeResult:
    text: str                       # raw model output (expected: one JSON object)
    model_versions: list[str]       # exact version strings the tool reported
    cost_usd: float
    latency_s: float
    error: str = ""


def _resolve_exe(name: str) -> str:
    """Find a CLI executable, preferring the Windows .cmd wrapper from Python."""
    for cand in (name + ".cmd", name + ".exe", name):
        p = shutil.which(cand)
        if p:
            return p
    raise FileNotFoundError(
        f"Could not find {name!r} on PATH. "
        f"(codex is installed via `npm i -g @openai/codex` and needs auth.)"
    )


def run_claude(prompt: str, model: str, timeout: float) -> JudgeResult:
    """Drive `claude -p` headless: prompt on stdin, tools disabled, JSON envelope."""
    exe = _resolve_exe("claude")
    cmd = [exe, "-p", "--model", model, "--output-format", "json",
           "--allowedTools", ""]
    t0 = time.time()
    proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                          encoding="utf-8", timeout=timeout)
    dt = time.time() - t0
    if proc.returncode != 0:
        return JudgeResult("", [], 0.0, dt,
                           error=f"claude rc={proc.returncode}: {proc.stderr[:300]}")
    try:
        env = json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        return JudgeResult("", [], 0.0, dt, error=f"envelope parse: {e}; out={proc.stdout[:200]}")
    if env.get("is_error"):
        return JudgeResult("", [], 0.0, dt, error=f"claude is_error: {env.get('result','')[:200]}")
    # modelUsage lists every model the run touched (haiku appears for internal
    # bookkeeping); record them all so provenance is honest.
    versions = list((env.get("modelUsage") or {}).keys())
    return JudgeResult(
        text=env.get("result", ""),
        model_versions=versions,
        cost_usd=float(env.get("total_cost_usd", 0.0)),
        latency_s=dt,
    )


def run_codex(prompt: str, model: str, timeout: float) -> JudgeResult:
    """Drive `codex exec` headless (read-only sandbox, single turn).

    NOTE: codex is not installed in this environment yet; this adapter is written
    to the documented `codex exec` interface and needs one smoke test once the
    CLI is available + authed (see --smoke-test). Flags kept minimal so the model
    answers in one turn without touching the workspace.
    """
    exe = _resolve_exe("codex")
    cmd = [exe, "exec", "--model", model, "--sandbox", "read-only",
           "--skip-git-repo-check", "-"]
    t0 = time.time()
    proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                          encoding="utf-8", timeout=timeout)
    dt = time.time() - t0
    if proc.returncode != 0:
        stderr = proc.stderr or ""
        if len(stderr) > 4000:
            stderr = stderr[:2000] + "\n...[stderr truncated: middle omitted]...\n" + stderr[-2000:]
        return JudgeResult("", [], 0.0, dt,
                           error=f"codex rc={proc.returncode}: {stderr}")
    # codex exec prints the final assistant message to stdout (plus some log
    # lines on stderr). The JSON object is extracted downstream by parse_labels.
    return JudgeResult(text=proc.stdout, model_versions=[model], cost_usd=0.0, latency_s=dt)


JUDGES = {"claude": run_claude, "codex": run_codex}


# --------------------------------------------------------------------------- #
# Parsing the model's JSON into per-phenotype {label, evidence}.
# --------------------------------------------------------------------------- #
def parse_labels(raw: str) -> tuple[dict[str, dict[str, str]], str]:
    """Return (labels, parse_error). labels is keyed by phenotype id.

    Robust to code fences and to leading/trailing prose: grabs the outermost
    {...} block. Any phenotype missing or with an invalid label becomes
    'uncertain' (and is flagged via the returned parse_error)."""
    txt = (raw or "").strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-zA-Z]*\n?", "", txt)
        txt = re.sub(r"\n?```$", "", txt).strip()
    obj = None
    try:
        obj = json.loads(txt)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", txt, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
            except json.JSONDecodeError:
                obj = None
    if not isinstance(obj, dict):
        return ({p: {"label": "uncertain", "evidence": ""} for p in PHENOTYPES},
                f"unparseable: {txt[:150]!r}")
    out: dict[str, dict[str, str]] = {}
    bad = []
    for p in PHENOTYPES:
        entry = obj.get(p, {})
        if isinstance(entry, dict):
            label = str(entry.get("label", "")).strip().lower()
            evidence = str(entry.get("evidence", ""))
        else:  # tolerate {"t2dm": "no"} shorthand
            label = str(entry).strip().lower()
            evidence = ""
        if label not in VALID_LABELS:
            bad.append(f"{p}={label!r}")
            label = "uncertain"
        out[p] = {"label": label, "evidence": evidence}
    return out, ("; ".join(f"bad label {b}" for b in bad) if bad else "")


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
@dataclass
class Stats:
    ok: int = 0
    error: int = 0
    parse_warn: int = 0
    lock: Lock = field(default_factory=Lock)


def _load_done(jsonl_path: Path) -> set[str]:
    """patient_uids already recorded with a non-error result (for --resume)."""
    done: set[str] = set()
    if not jsonl_path.exists():
        return done
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not rec.get("error"):
            done.add(rec["patient_uid"])
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", choices=list(JUDGES), required=True)
    ap.add_argument("--model", required=True,
                    help="Model id to pin (e.g. claude-opus-4-8, gpt-5)")
    ap.add_argument("--cases", type=Path,
                    default=Path("data/cache/cases_curated_500.parquet"))
    ap.add_argument("--prompt-template", type=Path,
                    default=Path("configs/frontier_reference_prompt.txt"))
    ap.add_argument("--out", type=Path, required=True,
                    help="Final parquet (long: one row per case x phenotype)")
    ap.add_argument("--jsonl", type=Path, default=None,
                    help="Resumable checkpoint (default: <out>.jsonl)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true",
                    help="Skip cases already present (non-error) in the checkpoint")
    ap.add_argument("--smoke-test", type=int, default=0,
                    help="Run only the first N cases, single worker, verbose")
    args = ap.parse_args()

    if "{NARRATIVE}" not in args.prompt_template.read_text(encoding="utf-8"):
        raise SystemExit(f"{args.prompt_template} has no {{NARRATIVE}} placeholder")
    template = args.prompt_template.read_text(encoding="utf-8")

    df = pd.read_parquet(args.cases)
    if "narrative_full" not in df.columns:
        raise SystemExit("cases parquet missing narrative_full (need the UNREDACTED text)")
    if args.smoke_test:
        df = df.head(args.smoke_test)
        args.workers = 1
    elif args.limit:
        df = df.head(args.limit)

    jsonl_path = args.jsonl or args.out.with_suffix(".jsonl")
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    done = _load_done(jsonl_path) if args.resume else set()
    todo = [r for r in df.itertuples(index=False) if str(r.patient_uid) not in done]

    run_started = datetime.now(timezone.utc).isoformat()
    print(f"[frontier_reference] judge={args.judge} model={args.model} "
          f"cases={len(df)} todo={len(todo)} (skipped {len(df)-len(todo)} done) "
          f"workers={args.workers} started={run_started}", flush=True)

    judge_fn = JUDGES[args.judge]
    stats = Stats()
    write_lock = Lock()
    fh = jsonl_path.open("a", encoding="utf-8")

    def work(row) -> dict:
        narrative = getattr(row, "narrative_full")
        prompt = template.replace("{NARRATIVE}", narrative)
        jr = judge_fn(prompt, args.model, args.timeout)
        labels, parse_err = parse_labels(jr.text)
        rec = {
            "patient_uid": str(row.patient_uid),
            "pmid": str(row.PMID),
            "judge": args.judge,
            "model_requested": args.model,
            "model_versions": jr.model_versions,
            "run_started_utc": run_started,
            "run_finished_utc": datetime.now(timezone.utc).isoformat(),
            "labels": labels,
            "cost_usd": jr.cost_usd,
            "latency_s": round(jr.latency_s, 2),
            "error": jr.error,
            "parse_warn": parse_err,
            "raw": jr.text[:4000],
        }
        return rec

    def finalize(rec: dict) -> None:
        with write_lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
        with stats.lock:
            if rec["error"]:
                stats.error += 1
            else:
                stats.ok += 1
                if rec["parse_warn"]:
                    stats.parse_warn += 1
        n = stats.ok + stats.error
        if n % 10 == 0 or args.smoke_test:
            print(f"  progress {n}/{len(todo)}  ok={stats.ok} "
                  f"error={stats.error} parse_warn={stats.parse_warn} "
                  f"last={rec['patient_uid']} "
                  f"{'ERR '+rec['error'][:80] if rec['error'] else ''}", flush=True)

    try:
        if args.workers == 1:
            for row in todo:
                rec = work(row)
                finalize(rec)
                if args.smoke_test:
                    print("  labels:", json.dumps(rec["labels"]), flush=True)
                    if rec["error"]:
                        print("  ERROR:", rec["error"], flush=True)
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(work, row): row for row in todo}
                for fut in as_completed(futs):
                    try:
                        finalize(fut.result())
                    except Exception as e:  # belt-and-suspenders: never lose a case silently
                        row = futs[fut]
                        finalize({
                            "patient_uid": str(row.patient_uid), "pmid": str(row.PMID),
                            "judge": args.judge, "model_requested": args.model,
                            "model_versions": [], "run_started_utc": run_started,
                            "run_finished_utc": datetime.now(timezone.utc).isoformat(),
                            "labels": {p: {"label": "uncertain", "evidence": ""} for p in PHENOTYPES},
                            "cost_usd": 0.0, "latency_s": 0.0,
                            "error": f"worker exception: {e}", "parse_warn": "", "raw": "",
                        })
    finally:
        fh.close()

    # Explicit success/failure summary (silence is never success).
    print(f"[frontier_reference] DONE judge={args.judge} ok={stats.ok} "
          f"error={stats.error} parse_warn={stats.parse_warn}", flush=True)

    # Build the long parquet from the full checkpoint (all cases, this judge).
    records = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Resume can append later attempts for the same case. Prefer the latest
    # successful record; otherwise keep the latest error so failures remain visible.
    by_patient: dict[str, dict] = {}
    for rec in records:
        uid = rec["patient_uid"]
        prev = by_patient.get(uid)
        if prev is None or prev.get("error") or not rec.get("error"):
            by_patient[uid] = rec
    records = list(by_patient.values())
    rows = []
    for rec in records:
        for p in PHENOTYPES:
            cell = rec["labels"].get(p, {"label": "uncertain", "evidence": ""})
            rows.append({
                "patient_uid": rec["patient_uid"], "pmid": rec["pmid"],
                "judge": rec["judge"], "model_requested": rec["model_requested"],
                "model_versions": ",".join(rec.get("model_versions") or []),
                "phenotype": p, "label": cell["label"], "evidence": cell.get("evidence", ""),
                "error": rec.get("error", ""), "parse_warn": rec.get("parse_warn", ""),
                "run_finished_utc": rec.get("run_finished_utc", ""),
            })
    out_df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(args.out)
    print(f"[frontier_reference] wrote {args.out} ({len(out_df)} cells, "
          f"{out_df['patient_uid'].nunique()} cases)", flush=True)


if __name__ == "__main__":
    main()
