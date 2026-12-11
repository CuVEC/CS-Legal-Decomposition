"""Turn out/results_*.json (+ the two hand-filled review CSVs) into report/results_macros.tex.

Every number in report.tex comes from \\res{key}; a missing key prints a red ?? so an
unfinished report cannot be mistaken for a finished one.

Usage:
  python make_tables.py --review-pass 17          # rows marked Y in manipulation_review_housing.csv
  (or omit --review-pass to count the Y's in the CSV automatically)
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import tag  # noqa: E402
from collections import Counter

OUT = "out"
DEST = "report/results_macros.tex"
CONDS = ["R0", "R1", "R2", "R3", "R4", "R5", "RM3"]
METRICS = ["frac10", "any10", "all10", "ndcg10", "r100"]
CONTRAST_KEYS = {"RQ1: R3-R4": "RQ1", "RQ2: (R3-R2)-(R4-R5)": "RQ2", "R2-R1": "R2R1", "R2-R5": "R2R5",
                 "R3-R2": "R3R2", "R4-R5": "R4R5", "R4-R0": "R4R0", "R3-R0": "R3R0", "R1-R0": "R1R0"}


def load(name):
    p = f"{OUT}/{name}"
    return json.load(open(p)) if os.path.exists(p) else None


def fmt(x, nd=1):
    return f"{x:.{nd}f}"


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--review-pass", type=int, default=None)
    ap.add_argument("--model", default="gpt-4o", help="the generator chosen in the dev pilot")
    a = ap.parse_args()
    T = tag(a.model)
    res = {}

    def put_means(prefix, js, nd=1):
        for c, vals in js.get("means", {}).items():
            for m, v in vals.items():
                res[f"{prefix}-{c}-{m}"] = fmt(v, nd)

    def put_contrasts(prefix, js, nd=1):
        for name, c in js.get("contrasts", {}).items():
            k = CONTRAST_KEYS.get(name)
            if not k:
                continue
            sg = lambda x: f"{x:+.{nd}f}".replace("-", "$-$")  # typographic minus
            res[f"C-{prefix}-{k}-diff"] = sg(c['diff'])
            res[f"C-{prefix}-{k}-ci"] = f"[{sg(c['ci'][0])}, {sg(c['ci'][1])}]"
            res[f"C-{prefix}-{k}-p"] = fmt_p(c["p"])
            if c.get("p_holm") is not None:
                res[f"C-{prefix}-{k}-ph"] = fmt_p(c["p_holm"])
            res[f"C-{prefix}-groups"] = str(c["groups"])

    ht = load(f"results_housing_test{T}.json")
    if ht:
        put_means("HT", ht)
        put_contrasts("HT", ht)
        res["HT-n"] = f"{ht['n_full']:,}"
        if "audit" in ht:
            for k in ("n_gain", "n_loss", "n_tie"):
                res[f"AUD-{k}"] = f"{ht['audit'][k]:,}"
    be = load(f"results_barexam_test{T}.json")
    if be:
        put_means("BE", be, nd=2)
        put_contrasts("BE", be, nd=2)
        res["BE-n"] = f"{be['n_full']:,}"
        if "R0_all_questions" in be:
            res["BEA-R0-frac10"] = fmt(be["R0_all_questions"]["frac10"], 2)
            res["BEA-R0-r100"] = fmt(be["R0_all_questions"]["r100"], 2)
    ha = load(f"results_housing_all{T}.json") or load("results_housing_all.json")
    if ha and "R0_all_questions" in ha:
        for m, v in ha["R0_all_questions"].items():
            res[f"HA-R0-{m}"] = fmt(v)
    hd = load(f"results_housing_dev{T}.json")
    if hd:
        res["DEV-n"] = f"{hd['n_full']:,}"
        if "manipulation" in hd:
            res["MD-tokJ"] = fmt(hd["manipulation"]["median_token_jaccard"], 2)
            res["MD-runJ"] = fmt(hd["manipulation"]["median_top100_jaccard"], 2)
            res["MD-auto"] = "passed" if hd["manipulation"]["auto_pass"] else "failed"

    # generation cost and model ids across datasets (the last file read has the cumulative cache)
    tin = tout = fb = 0
    models = set()
    for js in (ht, be):
        if js and "generation" in js:
            g = js["generation"]
            tin += g["prompt_tokens"]; tout += g["completion_tokens"]; fb += g["json_fallbacks"]
            models.update(m for m in g["model_ids"] if m)
    if models:
        res["GEN-model"] = ", ".join(sorted(models)).replace("_", "\\_")
        res["GEN-in"] = f"{tin/1e6:.1f}M"
        res["GEN-out"] = f"{tout/1e6:.1f}M"
        res["GEN-fallback"] = f"{fb:,}"

    # manual review (manipulation check)
    rev = f"{OUT}/review/manipulation_review_housing{T}.csv"
    if a.review_pass is not None:
        res["REV-pass"] = str(a.review_pass)
    elif os.path.exists(rev):
        rows = list(csv.reader(open(rev)))[1:]
        filled = [r[-1].strip().upper() for r in rows if r and r[-1].strip()]
        if filled:
            res["REV-pass"] = str(sum(1 for x in filled if x.startswith("Y")))
            res["REV-n"] = str(len(filled))

    # error audit categories
    aud = f"{OUT}/review/error_audit_housing{T}.csv"
    if os.path.exists(aud):
        rows = list(csv.reader(open(aud)))[1:]
        cats = Counter(r[-1].strip().lower() for r in rows if r and r[-1].strip())
        if not cats:
            cats = None
    if os.path.exists(aud) and cats:
        res["AUD-labeled"] = str(sum(cats.values()))
        for cat, n in cats.items():
            key = "".join(ch for ch in cat if ch.isalnum())[:20]
            res[f"AUD-cat-{key}"] = str(n)
        esc = lambda t: "".join("\\" + ch if ch in "&%#_$" else ch for ch in t)
        res["AUD-summary"] = "; ".join(f"{esc(c)}: {n}" for c, n in cats.most_common())

    # audit categories split by direction (R3 gain vs. R3 loss)
    if os.path.exists(aud) and cats:
        for r in rows:
            if not r or not r[-1].strip():
                continue
            side = "g" if float(r[1]) > 0 else "l"
            key = "".join(ch for ch in r[-1].strip().lower() if ch.isalnum())[:20]
            k = f"AUD-{side}-{key}"
            res[k] = str(int(res.get(k, "0")) + 1)

    # post-hoc length / diversity checks (extra_analysis.py)
    xa = load(f"extra_analysis{T}.json")
    if xa:
        for ds, pre in (("housing_test", "XA-HT"), ("barexam", "XA-BE")):
            d = xa.get(ds)
            if not d:
                continue
            for c, val in d["added_tokens_mean"].items():
                res[f"{pre}-tok-{c}"] = f"{val:.0f}"
            for c, val in d["citations_per_query_mean"].items():
                res[f"{pre}-cite-{c}"] = f"{val:.2f}"
            res[f"{pre}-wj-legal"] = f"{d['within_set_token_jaccard_median']['legal']:.2f}"
            res[f"{pre}-wj-generic"] = f"{d['within_set_token_jaccard_median']['generic']:.2f}"
            res[f"{pre}-rj-R3R2"] = f"{d['fused_vs_concat_top100_jaccard_median']['R3_R2']:.2f}"
            res[f"{pre}-rj-R4R5"] = f"{d['fused_vs_concat_top100_jaccard_median']['R4_R5']:.2f}"

    # blind second rater for the manipulation review (labels committed before seeing the author's)
    sr = f"{OUT}/review/second_rater{T}.csv"
    rv = f"{OUT}/review/manipulation_review_housing{T}.csv"
    if os.path.exists(sr) and os.path.exists(rv):
        a_lab = {r[0]: r[-1].strip().upper()[:1] for r in list(csv.reader(open(rv)))[1:] if r and r[-1].strip()}
        b_lab = {r[0]: r[1].strip().upper()[:1] for r in list(csv.reader(open(sr)))[1:] if r}
        common_g = [g for g in a_lab if g in b_lab]
        if common_g:
            n = len(common_g)
            po = sum(a_lab[g] == b_lab[g] for g in common_g) / n
            pa = sum(a_lab[g] == "Y" for g in common_g) / n
            pb = sum(b_lab[g] == "Y" for g in common_g) / n
            pe = pa * pb + (1 - pa) * (1 - pb)
            res["REV2-pass"] = str(sum(b_lab[g] == "Y" for g in common_g))
            res["REV2-agree"] = f"{100 * po:.0f}"
            res["REV2-kappa"] = f"{round((po - pe) / (1 - pe), 2) + 0.0:.2f}" if pe < 1 else "n/a"

    os.makedirs(os.path.dirname(DEST), exist_ok=True)
    with open(DEST, "w") as f:
        f.write("% generated by make_tables.py -- do not edit by hand\n")
        for k in sorted(res):
            f.write(f"\\setres{{{k}}}{{{res[k]}}}\n")
    print(f"wrote {len(res)} values to {DEST}")
    for k in sorted(res):
        print(f"  {k} = {res[k]}")


if __name__ == "__main__":
    main()
