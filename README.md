# pmc-llm

Code and data for the paper "How Close to the Frontier? Deployable Open-Weights
LLMs for Clinical Phenotype Extraction". Seven self-hostable open models (4B to
400B) scored against a Claude+GPT frontier-consensus reference and a keyword
floor, on 500 PMC-Patients cases and six cardiometabolic conditions.

`src/` is the pipeline: corpus prep, the panel runs, the frontier reference, the
ConText keyword floor, scoring, and `figures.py`. Run modules as
`python -m src.<name>` from the repo root. `configs/` holds the model list, the
phenotype criteria, the synonym lexicon, and the judge prompt.

`data/results/` has the per-model predictions (full and redacted), the frontier
reference with hard-case flags, and the keyword-floor predictions.
`data/subset/cases_500.parquet` is the 500-case evaluation set (stratification
seed 42), narratives included. `python src/figures.py` builds the four paper
figures from the results.

Code is MIT. Everything under `data/` derives from PMC-Patients (Zhao et al.,
Scientific Data, 2023) and carries its license, CC BY-NC-SA 4.0.
