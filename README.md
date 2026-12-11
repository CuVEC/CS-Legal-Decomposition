# Element-Guided Query Decomposition for Legal Retrieval (CS 646 Final Project)

Controlled comparison of query reformulations for legal retrieval:
legal-element search units vs. generic rewrites, under matched generation budget,
retrieval calls and fusion. Retriever: BM25 (BM25S, k1=0.9, b=0.4, English stopwords,
Porter stemming). Benchmarks: Housing Statute QA (primary, state-restricted pools) and
the public Historical MBE subset of Bar Exam QA (replication), both from Zheng et al. (2025).

| Condition | Query sent to BM25 | Calls | Combination |
|---|---|---|---|
| R0 | question | 1 | single ranking |
| R1 | question + free-form reasoning | 1 | single ranking |
| R2 | question + all 3 legal units | 1 | single ranking |
| R3 | question + each legal unit | 3 | RRF (k=60), top 100 |
| R4 | question + each generic rewrite | 3 | RRF (k=60), top 100 |
| R5 | question + all 3 generic rewrites | 1 | single ranking |
| RM3 | BM25 + RM3 (10 docs, 10 terms, weight 0.5) on the question | 1 | non-LLM reference |

Confirmatory contrasts (Housing test split, fractional Recall@10, group-level sign-flip
permutation test with 10,000 permutations, Holm over the two, group bootstrap 95% CI):
RQ1 = R3 - R4; RQ2 = (R3 - R2) - (R4 - R5).

## Setup

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...        # generator: gpt-4o, temperature 0
```

## Run, in this order

```bash
# 0. Reproduction gate (no API cost): R0 must match the milestone run
python retrieve.py --dataset housing && python analyze.py --dataset housing --stage all
python retrieve.py --dataset barexam && python analyze.py --dataset barexam --stage test
#    -> Housing R0 any10 ~= 40.6, all10 ~= 18.2; Bar Exam R0 frac10 = 0.75 (9 of 1,195). Stop if not.

# 1a. (Closed, do not run.) Rule (a) of Milestone 1 preferred gpt-3.5-turbo-0613, but the API
#     returned "404 - model deprecated" on 2026-12-11, so rule (c) applies: gpt-4o is the
#     generator and the default --model everywhere.

# 1. Dev pilot: generate for the dev split only (~20% of Housing question groups)
python generate.py --dataset housing --split dev
python retrieve.py --dataset housing   # adds R1-R5 for dev questions
python analyze.py  --dataset housing --stage dev
#    -> fill the last column of out/review/manipulation_review_housing.csv (Y/N, 20 rows)
#    -> pass = median top-100 Jaccard(R3,R4) <= 0.80 AND >= 15/20 rows marked Y
#    STATUS: v1 failed manual review (12/20). PROMPT_VERSION is now "v2" in common.py; all v2 files
#    carry a _v2 suffix, so the filled v1 review CSV and v1 results are kept unchanged.
#       (criteria fixed in analyze.py before any test generation). If it fails, one prompt
#       revision is allowed: edit PROMPTS in generate.py, set PROMPT_VERSION = "v2", rerun step 1.

# 2. Frozen prompts: generate for the test split and for Bar Exam
python generate.py --dataset housing --split test
python generate.py --dataset barexam

# 3. Retrieval for all conditions
python retrieve.py --dataset housing
python retrieve.py --dataset barexam

# 4. Analysis
python analyze.py --dataset housing --stage test
python analyze.py --dataset barexam --stage test
#    -> fill the category column of out/review/error_audit_housing.csv (50 rows)
```

Generation is cached in `out/gen_*.jsonl` and is resumable: rerunning skips finished calls.
Run files are TREC format in `out/runs/`. Results are written to `out/results_*.md` and `.json`.

Offline test with synthetic data (no network, no API key):
```bash
python generate.py --dataset housing --mock --fake-llm --split dev
python retrieve.py --dataset housing --mock
python analyze.py  --dataset housing --stage dev --mock
```

## Report

```bash
python make_tables.py          # reads out/results_*.json and the two filled review CSVs
```
This writes `report/results_macros.tex`. Upload `report/report.tex` and `report/results_macros.tex`
to Overleaf (it provides the ACM `acmart` class) and compile. Every number in the report comes from
that file; a missing value prints a red `??`, and text still to be written is marked in red `[TBD: ...]`.

## Files
- `common.py`: data loading, group-level dev/test split (seed 646), tokenization, BM25 index, RM3, RRF.
- `generate.py`: cached OpenAI generation of the free-form passage, 3 legal units and 3 generic rewrites.
- `retrieve.py`: BM25 retrieval for R0-R5 and RM3; one index per state for Housing.
- `analyze.py`: metrics, manipulation check, contrasts, permutation tests, review exports.
- `make_tables.py`: turns results into the values used by `report/report.tex`.

## External resources
Datasets `reglab/housing_qa` and `reglab/barexam_qa` (CC BY-SA 4.0); BM25S; PyStemmer;
Hugging Face `datasets`; OpenAI API (gpt-4o).
