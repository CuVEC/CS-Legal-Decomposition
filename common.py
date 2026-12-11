"""Shared data loading, splitting, tokenization and retrieval helpers.

Real runs use Hugging Face datasets + BM25S. `--mock` builds a tiny synthetic
benchmark so the whole pipeline can be tested without network access.
"""
import json
import math
import os
import random
import re
from collections import defaultdict

import numpy as np

SEED = 646
DEV_FRAC = 0.20
TOP_K = 100
RRF_K = 60
CONDITIONS = ["R0", "R1", "R2", "R3", "R4", "R5"]
DEFAULT_MODEL = "gpt-4o"
# v1 failed the manual half of the manipulation check (12/20 < 15); v2 is the one allowed revision.
PROMPT_VERSION = "v2"


def tag(model):
    """File-name suffix for runs/results/review files: _<model> for non-default generators and
    _<prompt version> after v1, so v1 records (e.g. the filled v1 review CSV) are never overwritten."""
    t = "" if model == DEFAULT_MODEL else "_" + model
    return t if PROMPT_VERSION == "v1" else t + "_" + PROMPT_VERSION


def norm_state(s):
    return re.sub(r"[^a-z]", "", str(s).lower())


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
def load_housing(mock=False):
    """Returns (questions, pools).
    questions: list of dict(qid, state, text, group, gold:set)
    pools: dict norm_state -> (ids list, texts list)
    """
    if mock:
        return _mock_housing()
    from datasets import load_dataset

    qs = load_dataset("reglab/housing_qa", "questions", split="test")
    st = load_dataset("reglab/housing_qa", "statutes", split="corpus")
    for col in ["idx", "state", "question", "question_group", "statutes"]:
        assert col in qs.column_names, f"housing questions missing column {col}"
    for col in ["idx", "state", "text"]:
        assert col in st.column_names, f"housing statutes missing column {col}"
    pools = defaultdict(lambda: ([], []))
    for sid, state, text in zip(st["idx"], st["state"], st["text"]):
        ids, texts = pools[norm_state(state)]
        ids.append(sid)
        texts.append(text or "")
    questions = []
    for r in qs:
        gold = {s["statute_idx"] for s in r["statutes"] if s.get("statute_idx") is not None}
        questions.append(dict(qid=str(r["idx"]), state=r["state"], text=r["question"],
                              group=str(r["question_group"]), gold={str(g) for g in gold}))
    pools = {k: ([str(i) for i in v[0]], v[1]) for k, v in pools.items()}
    return questions, pools


def load_barexam(mock=False):
    """Returns (questions, pool). Each question is its own group."""
    if mock:
        return _mock_barexam()
    import datasets
    from datasets import load_dataset

    qa_dd = load_dataset("reglab/barexam_qa", "qa")
    ps_dd = load_dataset("reglab/barexam_qa", "passages")
    qa = datasets.concatenate_datasets(list(qa_dd.values()))
    ps = datasets.concatenate_datasets(list(ps_dd.values()))
    for col in ["idx", "question", "gold_idx"]:
        assert col in qa.column_names, f"barexam qa missing column {col}"
    questions = []
    for r in qa:
        prompt = (r.get("prompt") or "").strip()
        text = f"{prompt} {r['question']}".strip()
        questions.append(dict(qid=str(r["idx"]), state=None, text=text, group=str(r["idx"]),
                              gold={str(r["gold_idx"])}))
    pool = ([str(i) for i in ps["idx"]], [t or "" for t in ps["text"]])
    return questions, pool


def _mock_housing():
    rng = random.Random(1)
    topics = ["eviction notice", "security deposit return", "rent withholding repairs",
              "lease termination domestic violence", "late fee limits", "landlord entry notice"]
    pools, questions = {}, []
    for st in ["alpha", "beta", "gamma"]:
        ids, texts = [], []
        for t_i, t in enumerate(topics):
            for k in range(3):
                sid = f"{st}-{t_i}-{k}"
                ids.append(sid)
                texts.append(f"{st} statute on {t} condition {k} exception notice tenant landlord days")
        for n in range(60):
            ids.append(f"{st}-noise-{n}")
            texts.append(" ".join(rng.choice(["court", "fee", "property", "county", "tax", "vehicle"]) for _ in range(8)))
        pools[st] = (ids, texts)
        for t_i, t in enumerate(topics):
            questions.append(dict(qid=f"{st}-q{t_i}", state=st, text=f"Can a landlord in {st} deal with {t}?",
                                  group=f"g{t_i}", gold={f"{st}-{t_i}-0", f"{st}-{t_i}-1"}))
    return questions, pools


def _mock_barexam():
    qs, ids, texts = [], [], []
    for i in range(20):
        ids.append(f"p{i}")
        texts.append(f"case law paragraph about doctrine {i} negligence contract hearsay")
        qs.append(dict(qid=f"b{i}", state=None, text=f"Facts involving doctrine {i}. Which rule applies?",
                       group=f"b{i}", gold={f"p{i}"}))
    for n in range(100):
        ids.append(f"n{n}")
        texts.append("unrelated passage about weather and sports")
    return qs, (ids, texts)


# ----------------------------------------------------------------------------
# Split by question group (deterministic)
# ----------------------------------------------------------------------------
def make_split(questions, path, dev_frac=DEV_FRAC, seed=SEED):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    groups = sorted({q["group"] for q in questions})
    rng = random.Random(seed)
    rng.shuffle(groups)
    size = defaultdict(int)
    for q in questions:
        size[q["group"]] += 1
    target, dev, n = dev_frac * len(questions), set(), 0
    for g in groups:
        if n >= target:
            break
        dev.add(g)
        n += size[g]
    split = {q["qid"]: ("dev" if q["group"] in dev else "test") for q in questions}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(split, f)
    return split


# ----------------------------------------------------------------------------
# Tokenization (shared by BM25 and RM3 statistics)
# ----------------------------------------------------------------------------
_STOP = set("""a an and are as at be but by for if in into is it no not of on or such that the their then
there these they this to was will with can may does do any what which who whom whose when where how""".split())


def _fallback_tokens(text):
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return [t[:-1] if t.endswith("s") and len(t) > 3 else t for t in toks if t not in _STOP]


def tokenize(texts):
    """List of token lists (strings). BM25S tokenizer + English Porter stemmer when available."""
    try:
        import bm25s
        import Stemmer
        stemmer = Stemmer.Stemmer("english")
        tok = bm25s.tokenize(texts, stopwords="en", stemmer=stemmer, return_ids=False, show_progress=False)
        return [list(t) for t in tok]
    except ImportError:
        return [_fallback_tokens(t) for t in texts]


class Index:
    """BM25 index over one pool. Uses BM25S (k1=0.9, b=0.4) when installed;
    otherwise a numpy BM25 with the same formula, used only for offline tests."""

    def __init__(self, ids, texts, k1=0.9, b=0.4):
        self.ids = np.asarray(ids, dtype=object)
        self.texts = texts
        self.doc_tokens = tokenize(texts)
        self.k1, self.b = k1, b
        try:
            import bm25s
            self.engine = bm25s.BM25(k1=k1, b=b)
            self.engine.index(self.doc_tokens, show_progress=False)
            self.backend = "bm25s"
        except ImportError:
            self._build_fallback()
            self.backend = "fallback"
        self.doc_tokens = None  # free memory; RM3 re-tokenizes only feedback docs

    def _build_fallback(self):
        vocab = {}
        rows, cols, vals = [], [], []
        for d, toks in enumerate(self.doc_tokens):
            counts = defaultdict(int)
            for t in toks:
                counts[vocab.setdefault(t, len(vocab))] += 1
            for t, c in counts.items():
                rows.append(d); cols.append(t); vals.append(c)
        from scipy.sparse import csc_matrix
        n = len(self.doc_tokens)
        self.vocab = vocab
        self.tfm = csc_matrix((vals, (rows, cols)), shape=(n, len(vocab)), dtype=np.float32)
        self.dl = np.array([len(t) for t in self.doc_tokens], dtype=np.float32)
        self.avgdl = float(self.dl.mean()) if n else 1.0
        df = np.diff(self.tfm.indptr)
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5))

    def term_scores(self, term):
        """BM25 contribution of one term for every document."""
        if self.backend == "bm25s":
            try:
                return np.asarray(self.engine.get_scores([term]), dtype=np.float32)
            except (KeyError, ValueError, IndexError):
                return np.zeros(len(self.ids), dtype=np.float32)
        out = np.zeros(len(self.ids), dtype=np.float32)
        j = self.vocab.get(term)
        if j is None:
            return out
        col = self.tfm.getcol(j)
        r, tf = col.indices, col.data
        denom = tf + self.k1 * (1 - self.b + self.b * self.dl[r] / self.avgdl)
        out[r] = self.idf[j] * tf * (self.k1 + 1) / denom
        return out

    def score_weighted(self, weights):
        s = np.zeros(len(self.ids), dtype=np.float32)
        for t, w in weights.items():
            s += w * self.term_scores(t)
        return s

    def search(self, query_texts, k=TOP_K):
        """Returns list of (doc_ids, scores) per query."""
        k = min(k, len(self.ids))
        qtok = tokenize(query_texts)
        if self.backend == "bm25s":
            res = []
            for qt in qtok:
                if not qt:
                    res.append(([], []))
                    continue
                try:
                    docs, scores = self.engine.retrieve([qt], k=k, show_progress=False)
                    res.append((list(self.ids[docs[0]]), list(scores[0])))
                except (KeyError, ValueError, IndexError):
                    res.append(([], []))
            return res
        res = []
        for qt in qtok:
            w = defaultdict(float)
            for t in qt:
                w[t] += 1.0
            s = self.score_weighted(w)
            top = np.argsort(-s, kind="stable")[:k]
            res.append((list(self.ids[top]), list(s[top])))
        return res

    # --- RM3 (relevance model on top of BM25 first pass) ---------------------
    def rm3(self, query_text, fb_docs=10, fb_terms=10, orig_weight=0.5, k=TOP_K):
        qt = tokenize([query_text])[0]
        if not qt:
            return [], []
        first_ids, first_scores = self.search([query_text], k=fb_docs)[0]
        if getattr(self, '_pos', None) is None:
            self._pos = {d: i for i, d in enumerate(self.ids)}
        pos = self._pos
        sc = np.asarray(first_scores, dtype=np.float64)
        wts = sc / sc.sum() if sc.sum() > 0 else np.ones_like(sc) / max(len(sc), 1)
        rel = defaultdict(float)
        fb_tokens = tokenize([self.texts[pos[d]] for d in first_ids])
        for toks, w in zip(fb_tokens, wts):
            if not toks:
                continue
            for t in toks:
                rel[t] += w / len(toks)
        top_terms = sorted(rel.items(), key=lambda x: -x[1])[:fb_terms]
        z = sum(v for _, v in top_terms) or 1.0
        orig = defaultdict(float)
        for t in qt:
            orig[t] += 1.0 / len(qt)
        weights = defaultdict(float)
        for t, v in orig.items():
            weights[t] += orig_weight * v
        for t, v in top_terms:
            weights[t] += (1 - orig_weight) * v / z
        s = self.score_weighted(weights)
        kk = min(k, len(self.ids))
        top = np.argsort(-s, kind="stable")[:kk]
        return list(self.ids[top]), list(s[top])


def rrf(ranked_lists, k=RRF_K, depth=TOP_K):
    score = defaultdict(float)
    for lst in ranked_lists:
        for r, d in enumerate(lst, 1):
            score[d] += 1.0 / (k + r)
    fused = sorted(score.items(), key=lambda x: (-x[1], x[0]))[:depth]
    return [d for d, _ in fused], [s for _, s in fused]


# ----------------------------------------------------------------------------
# Generation cache
# ----------------------------------------------------------------------------
def load_generations(path):
    gens = {}
    if not os.path.exists(path):
        return gens
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            gens.setdefault(r["qid"], {})[r["kind"]] = r
    return gens


def build_queries(q, gen):
    """Query strings per condition. `gen` holds kinds free / legal / generic."""
    p = gen["free"]["text"]
    L = gen["legal"]["items"]
    W = gen["generic"]["items"]
    return {
        "R0": [q],
        "R1": [f"{q} {p}"],
        "R2": [f"{q} {' '.join(L)}"],
        "R3": [f"{q} {u}" for u in L],
        "R4": [f"{q} {w}" for w in W],
        "R5": [f"{q} {' '.join(W)}"],
    }


def write_run(path, run, tag):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for qid, (docs, scores) in run.items():
            for r, (d, s) in enumerate(zip(docs, scores), 1):
                f.write(f"{qid} Q0 {d} {r} {float(s):.6f} {tag}\n")


def read_run(path):
    run = defaultdict(list)
    with open(path) as f:
        for line in f:
            qid, _, d, r, s, _ = line.split()
            run[qid].append((int(r), d))
    return {q: [d for _, d in sorted(v)] for q, v in run.items()}
