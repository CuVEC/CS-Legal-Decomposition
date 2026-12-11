"""Metrics, manipulation check, prespecified contrasts and audit exports.

Usage:
  python analyze.py --dataset housing --stage dev    # manipulation check (before running test generations)
  python analyze.py --dataset housing --stage test   # confirmatory contrasts on the test split
  python analyze.py --dataset barexam --stage test   # replication (all 1,195 questions)
Outputs go to out/results_<dataset>_<stage>.md / .json and out/review/*.csv
"""
import argparse
import csv
import json
import math
import os
import random
from collections import defaultdict

import numpy as np

from common import (CONDITIONS, tag, load_barexam, load_generations, load_housing, make_split, read_run,
                    tokenize)
from generate import PROMPT_VERSION

N_PERM = 10_000
N_BOOT = 10_000
SEED = 646
# Manipulation-check criteria, fixed before any test-split generation is run:
JACCARD_MAX = 0.80        # median top-100 Jaccard(R3, R4) on dev must be <= this
REVIEW_PASS_MIN = 15      # at least 15 of 20 reviewed dev groups must pass manual review


def metrics(ranked, gold):
    top10 = ranked[:10]
    hit = len(gold & set(top10))
    dcg = sum(1.0 / math.log2(r + 2) for r, d in enumerate(top10) if d in gold)
    idcg = sum(1.0 / math.log2(r + 2) for r in range(min(len(gold), 10)))
    return {"frac10": hit / len(gold), "any10": float(hit > 0), "all10": float(hit == len(gold)),
            "r100": len(gold & set(ranked[:100])) / len(gold), "ndcg10": dcg / idcg if idcg else 0.0}


def group_stats(diffs, groups, rng):
    """diffs: per-question differences; groups: group id per question.
    Statistic = mean over questions. Group-level sign-flip permutation and group bootstrap."""
    gs = defaultdict(lambda: [0.0, 0])
    for d, g in zip(diffs, groups):
        gs[g][0] += d
        gs[g][1] += 1
    S = np.array([v[0] for v in gs.values()])
    n = np.array([v[1] for v in gs.values()], dtype=float)
    obs = S.sum() / n.sum()
    signs = rng.choice([-1.0, 1.0], size=(N_PERM, len(S)))
    perm = (signs * S).sum(axis=1) / n.sum()
    p = (np.sum(np.abs(perm) >= abs(obs) - 1e-12) + 1) / (N_PERM + 1)
    idx = rng.integers(0, len(S), size=(N_BOOT, len(S)))
    boot = S[idx].sum(axis=1) / n[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return obs, p, lo, hi, len(S)


def holm(pvals):
    order = np.argsort(pvals)
    m, adj, running = len(pvals), [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["housing", "barexam"], required=True)
    ap.add_argument("--stage", choices=["dev", "test", "all"], required=True,
                    help="all = every question (use for the R0 reproduction check)")
    ap.add_argument("--model", default="gpt-4o")
    ap.add_argument("--metric", default="frac10")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    out_dir = "mock_out" if a.mock else "out"
    rng = np.random.default_rng(SEED)

    if a.dataset == "housing":
        questions, pools = load_housing(a.mock)
        split = make_split(questions, f"{out_dir}/housing_split.json")
        if a.stage != "all":
            questions = [q for q in questions if split[q["qid"]] == a.stage]
        text_of = {}
        for ids, texts in pools.values():
            text_of.update(zip(ids, texts))
    else:
        questions, (ids, texts) = load_barexam(a.mock)
        text_of = dict(zip(ids, texts))
    questions = [q for q in questions if q["gold"]]
    gens = load_generations(f"{out_dir}/gen_{a.dataset}_{a.model}_{PROMPT_VERSION}.jsonl")

    runs = {}
    for c in CONDITIONS + ["RM3"]:
        path = f"{out_dir}/runs/{a.dataset}{tag(a.model)}_{c}.trec"
        if os.path.exists(path):
            runs[c] = read_run(path)
    full = [q for q in questions if all(q["qid"] in runs.get(c, {}) for c in CONDITIONS)]
    print(f"{len(questions)} {a.stage} questions with gold; {len(full)} have all six conditions")

    M = {c: {q["qid"]: metrics(runs[c].get(q["qid"], []), q["gold"]) for q in questions}
         for c in runs}
    lines, out = [], {"dataset": a.dataset, "stage": a.stage, "n_questions": len(questions),
                      "n_full": len(full), "model": a.model, "prompt_version": PROMPT_VERSION}

    # ---- condition means (on questions that have all six conditions; R0/RM3 also on all) ----
    keys = ["frac10", "any10", "all10", "ndcg10", "r100"]
    lines.append(f"## {a.dataset} / {a.stage}: condition means (%) over {len(full)} questions\n")
    lines.append("| Condition | " + " | ".join(keys) + " |")
    lines.append("|---|" + "---|" * len(keys))
    out["means"] = {}
    for c in [c for c in CONDITIONS + ["RM3"] if c in M]:
        vals = {k: 100 * np.mean([M[c][q["qid"]][k] for q in full]) for k in keys} if full else {}
        out["means"][c] = vals
        lines.append(f"| {c} | " + " | ".join(f"{vals.get(k, float('nan')):.2f}" for k in keys) + " |")
    if "R0" in M:
        r0_all = {k: 100 * np.mean([M["R0"][q["qid"]][k] for q in questions]) for k in keys}
        out["R0_all_questions"] = r0_all
        lines.append(f"\nR0 over all {len(questions)} {a.stage} questions: " +
                     ", ".join(f"{k}={v:.2f}" for k, v in r0_all.items()))

    # ---- generation cost ----
    tin = sum(r.get("prompt_tokens", 0) for g in gens.values() for r in g.values())
    tout = sum(r.get("completion_tokens", 0) for g in gens.values() for r in g.values())
    fb = sum(int(r.get("fallback", False)) for g in gens.values() for r in g.values())
    models = sorted({r.get("model") for g in gens.values() for r in g.values()})
    out["generation"] = {"prompt_tokens": tin, "completion_tokens": tout, "json_fallbacks": fb,
                         "model_ids": models}
    lines.append(f"\nGeneration (all cached so far): {tin:,} prompt + {tout:,} completion tokens; "
                 f"JSON fallbacks={fb}; model ids={models}")

    # ---- manipulation check ----
    if full:
        tokJ = [jaccard(tokenize([" ".join(gens[q['qid']]['legal']['items'])])[0],
                        tokenize([" ".join(gens[q['qid']]['generic']['items'])])[0]) for q in full]
        runJ = [jaccard(runs["R3"][q["qid"]][:100], runs["R4"][q["qid"]][:100]) for q in full]
        out["manipulation"] = {"median_token_jaccard": float(np.median(tokJ)),
                               "median_top100_jaccard": float(np.median(runJ)),
                               "criterion_top100_max": JACCARD_MAX,
                               "auto_pass": bool(np.median(runJ) <= JACCARD_MAX)}
        lines.append(f"\n## Manipulation check ({a.stage})\nMedian token Jaccard(legal units, generic rewrites) "
                     f"= {np.median(tokJ):.3f}; median top-100 Jaccard(R3, R4) = {np.median(runJ):.3f} "
                     f"(criterion <= {JACCARD_MAX}: {'PASS' if np.median(runJ) <= JACCARD_MAX else 'FAIL'}). "
                     f"Manual review: need >= {REVIEW_PASS_MIN}/20 groups passing (see review CSV).")

    os.makedirs(f"{out_dir}/review", exist_ok=True)
    pyrng = random.Random(SEED)
    if a.stage == "dev" and full:
        by_group = defaultdict(list)
        for q in full:
            by_group[q["group"]].append(q)
        groups = sorted(by_group)
        pyrng.shuffle(groups)
        with open(f"{out_dir}/review/manipulation_review_{a.dataset}{tag(a.model)}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["group", "qid", "state", "question", "legal_unit_1", "legal_unit_2", "legal_unit_3",
                        "generic_1", "generic_2", "generic_3",
                        "PASS? (units name distinct conditions/exceptions, not paraphrases) Y/N"])
            for g in groups[:20]:
                q = pyrng.choice(by_group[g])
                G = gens[q["qid"]]
                w.writerow([g, q["qid"], q["state"], q["text"], *G["legal"]["items"], *G["generic"]["items"], ""])
        lines.append(f"Wrote {out_dir}/review/manipulation_review_{a.dataset}{tag(a.model)}.csv (20 groups).")

    # ---- contrasts ----
    if full:
        mt = a.metric
        v = {c: np.array([M[c][q["qid"]][mt] for q in full]) for c in CONDITIONS}
        grp = [q["group"] for q in full]
        primary = {"RQ1: R3-R4": v["R3"] - v["R4"],
                   "RQ2: (R3-R2)-(R4-R5)": (v["R3"] - v["R2"]) - (v["R4"] - v["R5"])}
        secondary = {"R2-R1": v["R2"] - v["R1"], "R2-R5": v["R2"] - v["R5"], "R3-R2": v["R3"] - v["R2"],
                     "R4-R5": v["R4"] - v["R5"], "R4-R0": v["R4"] - v["R0"], "R3-R0": v["R3"] - v["R0"],
                     "R1-R0": v["R1"] - v["R0"]}
        res = {name: group_stats(d, grp, rng) for name, d in {**primary, **secondary}.items()}
        adj = holm([res[n][1] for n in primary])
        label = "primary" if (a.dataset == "housing" and a.stage == "test") else (
            "replication" if a.dataset == "barexam" else "pilot, not confirmatory")
        out["contrasts"] = {}
        lines.append(f"\n## Contrasts on {mt} ({a.stage}; points; {res[next(iter(primary))][4]} groups)\n")
        lines.append("| Contrast | Diff (pts) | 95% CI | p (perm) | p (Holm) |")
        lines.append("|---|---|---|---|---|")
        for i, name in enumerate(list(primary) + list(secondary)):
            o, p, lo, hi, ng = res[name]
            ph = adj[i] if name in primary else None
            out["contrasts"][name] = {"diff": 100 * o, "ci": [100 * lo, 100 * hi], "p": p, "p_holm": ph,
                                      "groups": ng, "confirmatory": name in primary and label == "primary"}
            lines.append(f"| {name}{f' ({label})' if name in primary else ''} | {100*o:+.2f} | "
                         f"[{100*lo:+.2f}, {100*hi:+.2f}] | {p:.4f} | {'' if ph is None else f'{ph:.4f}'} |")

        # ---- error audit export (test only) ----
        if a.stage == "test":
            d = v["R3"] - v["R4"]
            gains = [q for q, x in zip(full, d) if x > 0]
            losses = [q for q, x in zip(full, d) if x < 0]
            pyrng.shuffle(gains); pyrng.shuffle(losses)
            sample = gains[:25] + losses[:25]
            with open(f"{out_dir}/review/error_audit_{a.dataset}{tag(a.model)}.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["qid", "R3_minus_R4", "question", "legal_units", "generic_rewrites",
                            "gold_excerpt (first 400 chars)",
                            "category: wrong issue / missed or wrong element / missed exception / "
                            "fusion pushed gold down / label issue / other"])
                for q in sample:
                    G = gens[q["qid"]]
                    gold_txt = " || ".join(text_of.get(gid, "")[:400] for gid in sorted(q["gold"])[:2])
                    w.writerow([q["qid"], f"{100*(M['R3'][q['qid']][mt]-M['R4'][q['qid']][mt]):+.1f}",
                                q["text"], " | ".join(G["legal"]["items"]),
                                " | ".join(G["generic"]["items"]), gold_txt, ""])
            out["audit"] = {"n_gain": len(gains), "n_loss": len(losses), "n_tie": len(full) - len(gains) - len(losses)}
            lines.append(f"\nR3 vs R4 per question: {len(gains)} gains, {len(losses)} losses, "
                         f"{out['audit']['n_tie']} ties. Wrote {out_dir}/review/error_audit_{a.dataset}{tag(a.model)}.csv.")

    md = f"{out_dir}/results_{a.dataset}_{a.stage}{tag(a.model)}.md"
    with open(md, "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(f"{out_dir}/results_{a.dataset}_{a.stage}{tag(a.model)}.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\n".join(lines))
    print(f"\nSaved {md}")


if __name__ == "__main__":
    main()
