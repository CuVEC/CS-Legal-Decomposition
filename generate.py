"""Generate the three query-side texts per question (cached, resumable).

  free    : one free-form reasoning passage            -> R1
  legal   : 3 legal search units (condition/exception) -> R2, R3
  generic : 3 generic, legally informed rewrites       -> R4, R5

Usage (real):
  export OPENAI_API_KEY=...
  python generate.py --dataset housing --split dev        # pilot + manipulation check first
  python generate.py --dataset housing --split test       # only after prompts are frozen
  python generate.py --dataset barexam
Offline test:
  python generate.py --dataset housing --mock --fake-llm
"""
import argparse
import asyncio
import json
import os
import random
import re

from common import load_barexam, load_housing, load_generations, make_split

from common import PROMPT_VERSION  # noqa: E402  (single source of truth)
MAX_TOKENS = 400  # one shared output cap for all three kinds
NO_JSON_MODE = {"gpt-3.5-turbo-0613"}  # older snapshots lack JSON mode; the prompt still asks for JSON

PROMPTS = {
    "free": ("Question: {q}{jur}\n"
             "Briefly reason about which legal rules and facts a relevant statute or authority "
             "would contain. Do not answer the question."),
    "legal": ("Question: {q}{jur}\n"
              "List exactly 3 search units. Each unit names one legal condition, exception or statutory/"
              "procedural requirement that could govern the question, followed by the facts from the question "
              "that bear on it. Each unit must add a requirement that the question itself does not state; do "
              "not restate the question. If the question asks which court hears a case or what a legal term "
              "means, name the specific statutory provisions or procedural requirements that would answer it "
              "(for example, the court's statutory jurisdiction over evictions, or the name the eviction "
              "statute gives the order), not general angles such as 'terminology' or 'jurisdiction'. Do not "
              "invent facts or statute numbers; write 'uncertain' if unsure.\n"
              'Return JSON: {{"items": ["unit 1", "unit 2", "unit 3"]}}'),
    "generic": ("Question: {q}{jur}\n"
                "Write exactly 3 alternative search queries for finding the relevant law. Use legal vocabulary "
                "where helpful, but do not organize them by conditions or exceptions. Do not invent facts or "
                "statute numbers.\n"
                'Return JSON: {{"items": ["query 1", "query 2", "query 3"]}}'),
}


def parse_items(text):
    """Returns (items, used_fallback)."""
    try:
        obj = json.loads(text)
        items = [str(x).strip() for x in obj.get("items", []) if str(x).strip()]
        if len(items) >= 3:
            return items[:3], False
    except (json.JSONDecodeError, AttributeError):
        pass
    lines = [re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", l).strip() for l in text.splitlines()]
    lines = [l for l in lines if l and not l.startswith(("{", "}", "[", "]"))]
    items = (lines + ["uncertain"] * 3)[:3]
    return items, True


async def call_openai(client, model, prompt, kind):
    kwargs = dict(model=model, temperature=0, max_tokens=MAX_TOKENS,
                  messages=[{"role": "user", "content": prompt}])
    if kind != "free" and model not in NO_JSON_MODE:
        kwargs["response_format"] = {"type": "json_object"}
    for attempt in range(6):
        try:
            r = await client.chat.completions.create(**kwargs)
            return (r.choices[0].message.content or "", r.model, getattr(r, "system_fingerprint", None),
                    r.usage.prompt_tokens, r.usage.completion_tokens)
        except Exception as e:  # rate limits / transient errors
            wait = min(60, 2 ** attempt + random.random())
            print(f"  retry {attempt+1} after {type(e).__name__}: waiting {wait:.0f}s")
            await asyncio.sleep(wait)
    raise RuntimeError("OpenAI call failed after retries")


def fake_llm(prompt, kind):
    q = prompt.split("\n")[0].replace("Question: ", "")
    if kind == "free":
        return f"Relevant authority covers {q} and the notice conditions.", "fake", None, 0, 0
    if kind == "legal":
        return json.dumps({"items": [f"condition: statute on {q} condition 0", f"exception: {q} exception",
                                     f"condition: notice days for {q}"]}), "fake", None, 0, 0
    return json.dumps({"items": [f"{q} law", f"rules about {q}", f"{q} statute"]}), "fake", None, 0, 0


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["housing", "barexam"], required=True)
    ap.add_argument("--split", choices=["dev", "test", "all"], default="all")
    ap.add_argument("--model", default="gpt-4o")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="only first N questions (smoke test)")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--fake-llm", action="store_true")
    a = ap.parse_args()

    out_dir = "mock_out" if a.mock else "out"
    if a.dataset == "housing":
        questions, _ = load_housing(a.mock)
        split = make_split(questions, f"{out_dir}/housing_split.json")
        if a.split != "all":
            questions = [q for q in questions if split[q["qid"]] == a.split]
    else:
        questions, _ = load_barexam(a.mock)
    if a.limit:
        questions = questions[:a.limit]

    path = f"{out_dir}/gen_{a.dataset}_{a.model}_{PROMPT_VERSION}.jsonl"
    os.makedirs(out_dir, exist_ok=True)
    done = load_generations(path)
    todo = [(q, k) for q in questions for k in PROMPTS if k not in done.get(q["qid"], {})]
    print(f"{len(questions)} questions; {len(todo)} generations to run -> {path}")

    client = None
    if not a.fake_llm:
        from openai import AsyncOpenAI
        client = AsyncOpenAI()
    sem = asyncio.Semaphore(a.concurrency)
    lock = asyncio.Lock()
    stats = {"n": 0, "in": 0, "out": 0, "fallback": 0}

    async def one(q, kind):
        jur = f"\nJurisdiction: {q['state']}" if q["state"] else ""
        prompt = PROMPTS[kind].format(q=q["text"], jur=jur)
        async with sem:
            if a.fake_llm:
                text, model, fp, tin, tout = fake_llm(prompt, kind)
            else:
                text, model, fp, tin, tout = await call_openai(client, a.model, prompt, kind)
        rec = {"qid": q["qid"], "kind": kind, "prompt_version": PROMPT_VERSION, "model": model,
               "system_fingerprint": fp, "prompt_tokens": tin, "completion_tokens": tout, "raw": text}
        if kind == "free":
            rec["text"] = text.strip()
        else:
            rec["items"], rec["fallback"] = parse_items(text)
            stats["fallback"] += int(rec["fallback"])
        async with lock:
            with open(path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            stats["n"] += 1; stats["in"] += tin; stats["out"] += tout
            if stats["n"] % 200 == 0:
                print(f"  {stats['n']}/{len(todo)} done")

    await asyncio.gather(*(one(q, k) for q, k in todo))
    print(f"finished {stats['n']} calls; tokens in={stats['in']:,} out={stats['out']:,}; "
          f"JSON fallbacks={stats['fallback']}")


if __name__ == "__main__":
    asyncio.run(main())
