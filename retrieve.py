"""Run BM25 retrieval for conditions R0-R5 (plus BM25+RM3 on R0) and write TREC run files.

Housing: one index per state (jurisdiction-restricted pool, as in Zheng et al.).
Bar Exam: one index over the full passage pool.

Usage:
  python retrieve.py --dataset housing
  python retrieve.py --dataset barexam
  python retrieve.py --dataset housing --mock        # offline test
"""
import argparse
import time
from collections import defaultdict

from common import (CONDITIONS, tag, Index, build_queries, load_barexam, load_generations, load_housing,
                    make_split, norm_state, rrf, write_run)
from generate import PROMPT_VERSION


def run_pool(index, items, gens, runs, with_rm3):
    """items: list of question dicts sharing this pool."""
    # batch every query string of every condition into one search call
    flat, owner = [], []
    for q in items:
        g = gens.get(q["qid"])
        conds = build_queries(q["text"], g) if g and all(k in g for k in ("free", "legal", "generic")) \
            else {"R0": [q["text"]]}
        for c, strs in conds.items():
            for s in strs:
                flat.append(s)
                owner.append((q["qid"], c))
    results = index.search(flat)
    per = defaultdict(lambda: defaultdict(list))
    for (qid, c), res in zip(owner, results):
        per[qid][c].append(res)
    for qid, conds in per.items():
        for c, lists in conds.items():
            if len(lists) == 1:
                runs[c][qid] = lists[0]
            else:
                runs[c][qid] = rrf([docs for docs, _ in lists])
    if with_rm3:
        for q in items:
            runs["RM3"][q["qid"]] = index.rm3(q["text"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["housing", "barexam"], required=True)
    ap.add_argument("--model", default="gpt-4o")
    ap.add_argument("--no-rm3", action="store_true")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    out_dir = "mock_out" if a.mock else "out"
    gens = load_generations(f"{out_dir}/gen_{a.dataset}_{a.model}_{PROMPT_VERSION}.jsonl")
    runs = defaultdict(dict)
    t0 = time.time()
    if a.dataset == "housing":
        questions, pools = load_housing(a.mock)
        make_split(questions, f"{out_dir}/housing_split.json")  # all questions are retrieved; analyze.py splits
        by_state = defaultdict(list)
        for q in questions:
            by_state[norm_state(q["state"])].append(q)
        for st, items in sorted(by_state.items()):
            if st not in pools:
                print(f"  WARNING: no statutes for state {st}; {len(items)} questions get empty runs")
                continue
            ids, texts = pools[st]
            idx = Index(ids, texts)
            run_pool(idx, items, gens, runs, not a.no_rm3)
            print(f"  {st:<20s} statutes={len(ids):>7,} questions={len(items):>5,} [{idx.backend}] "
                  f"{time.time()-t0:.0f}s")
    else:
        questions, (ids, texts) = load_barexam(a.mock)
        print(f"  indexing {len(ids):,} passages ...")
        idx = Index(ids, texts)
        run_pool(idx, questions, gens, runs, not a.no_rm3)
    n_gen = sum(1 for q in questions if q["qid"] in gens)
    print(f"questions with generations: {n_gen}/{len(questions)} (conditions R1-R5 need them)")
    for c, run in sorted(runs.items()):
        write_run(f"{out_dir}/runs/{a.dataset}{tag(a.model)}_{c}.trec", run, f"bm25_{c}")
        print(f"  wrote {c}: {len(run)} queries")
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
