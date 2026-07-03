# pmc-llm

Code and data for the paper "How Close to the Frontier? Deployable Open-Weights
LLMs for Clinical Phenotype Extraction". Seven self-hostable open models (4B to
400B) scored against a Claude+GPT frontier-consensus reference and a keyword
floor, on 500 PMC-Patients cases and six cardiometabolic conditions.

`src/` is the pipeline: corpus prep, the panel runs, the frontier reference, the
ConText keyword floor, scoring, and `figures.py`. Run modules as
`python -m src.<name>` from the repo root. `configs/` holds the model list, the
phenotype criteria, the synonym lexicon, and the judge prompt.

`data/results/` has the per-model predictions (full, redacted, and
prompt-harmonized), the frontier reference with hard-case flags, the keyword-floor
predictions, and
`parse_failures.csv` (the 36 API-error cells, 18 each for two models, that were
dropped from those models' scoring). `data/cache/cases_curated_500.parquet` is the
500-case evaluation set (stratification seed 42), narratives included. `python
src/figures.py` builds the four paper figures from the results; `src/bootstrap_ci.py`
computes the case-level bootstrap confidence intervals; `python -m
src.compare_harmonized` reproduces the prompt-harmonization ablation (Table 5) from
the full and harmonized runs.

Environment: `pyproject.toml` lists dependencies and `requirements-lock.txt` pins
the exact versions used. The ConText keyword floor uses medspaCy 1.3.1 with spaCy
3.7.5 (default ConText rules on a blank English pipeline); those versions
regenerate `data/results/floor_context_preds.parquet` bit-for-bit via
`python -m src.floor_context`.

Code is MIT. Everything under `data/` derives from PMC-Patients (Zhao et al.,
Scientific Data, 2023) and carries its license, CC BY-NC-SA 4.0.
