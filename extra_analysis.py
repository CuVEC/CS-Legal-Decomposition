"""Post-hoc checks promised after the dev pilot (run after test generation; no API calls).

1. Length / vocabulary: tokens each condition adds to the question, and statute-citation
   markers per added text (Housing test questions; all Bar Exam questions).
2. Within-set diversity: mean pairwise token Jaccard among the 3 legal units vs. among the
   3 generic rewrites (lower = the three queries say more different things).
3. Run-level divergence: median top-100 Jaccard of fused vs. concatenated runs,
   (R3, R2) for legal units and (R4, R5) for generic rewrites.

Usage: python3 extra_analysis.py   -> prints a table and writes out/extra_analysis_v2.json
"""
import json
import re
import statistics as st
from itertools import combinations

from common import PROMPT_VERSION, _fallback_tokens, read_run

OUT = "out"
CITE = re.compile(r"§|\b\d+[A-Z]?(?:[-.:/]\d+[A-Za-z]?)+\b|\bRule\s+\d+|\bU\.S\.C\b|\bC\.F\.R\b")


def toks(t):
    return _fallback_tokens(t)


def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def load_gen(dataset):
    g = {}
    with open(f"{OUT}/gen_{dataset}_gpt-4o_{PROMPT_VERSION}.jsonl") as f:
        for line in f:
            r = json.loads(line)
            g.setdefault(str(r["qid"]), {})[r["kind"]] = r
    return g


def analyse(dataset, keep):
    gen = {q: v for q, v in load_gen(dataset).items() if keep(q) and len(v) == 3}
    rows = {k: [] for k in ["R1", "R2", "R3", "R4", "R5"]}
    cites = {k: [] for k in rows}
    jl, jg = [], []
    for q, v in gen.items():
        p, L, W = v["free"]["text"], v["legal"]["items"], v["generic"]["items"]
        texts = {"R1": [p], "R2": [" ".join(L)], "R3": L, "R4": W, "R5": [" ".join(W)]}
        for k, ts in texts.items():
            rows[k].append(st.mean(len(toks(t)) for t in ts))
            cites[k].append(st.mean(len(CITE.findall(t)) for t in ts))
        if len(L) >= 2:
            jl.append(st.mean(jac(toks(a), toks(b)) for a, b in combinations(L, 2)))
        if len(W) >= 2:
            jg.append(st.mean(jac(toks(a), toks(b)) for a, b in combinations(W, 2)))
    runs = {c: read_run(f"{OUT}/runs/{dataset}_{PROMPT_VERSION}_{c}.trec") for c in ["R2", "R3", "R4", "R5"]}
    qs = [q for q in gen if all(q in runs[c] for c in runs)]
    rl = [jac(runs["R3"][q][:100], runs["R2"][q][:100]) for q in qs]
    rg = [jac(runs["R4"][q][:100], runs["R5"][q][:100]) for q in qs]
    res = {
        "n": len(gen),
        "added_tokens_mean": {k: round(st.mean(v), 1) for k, v in rows.items()},
        "citations_per_query_mean": {k: round(st.mean(v), 2) for k, v in cites.items()},
        "within_set_token_jaccard_median": {"legal": round(st.median(jl), 3), "generic": round(st.median(jg), 3)},
        "fused_vs_concat_top100_jaccard_median": {"R3_R2": round(st.median(rl), 3), "R4_R5": round(st.median(rg), 3)},
    }
    return res


if __name__ == "__main__":
    split = json.load(open(f"{OUT}/housing_split.json"))
    out = {
        "housing_test": analyse("housing", lambda q: split.get(q) == "test"),
        "barexam": analyse("barexam", lambda q: True),
    }
    with open(f"{OUT}/extra_analysis_{PROMPT_VERSION}.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
