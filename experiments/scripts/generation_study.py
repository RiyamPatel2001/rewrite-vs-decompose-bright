"""Generation study (experiments/protocol.md, "Generation study"). One stage per call, in this order:

    python -m experiments.scripts.generation_study sample      [--out-dir D] [--queries leetcode=ID stackoverflow=ID]
    python -m experiments.scripts.generation_study generate    [--out-dir D]   # Qwen3.5-4B, conditions A/B/C
    python -m experiments.scripts.generation_study score       [--out-dir D]   # LeetCode, Docker sandbox
    python -m experiments.scripts.generation_study judge       [--out-dir D]   # StackOverflow, Qwen3.5-9B
    python -m experiments.scripts.generation_study verify      [--out-dir D]   # app VerifierAgent
    python -m experiments.scripts.generation_study hand-sheet  [--out-dir D]   # blank sheet of 30 + separate key
    python -m experiments.scripts.generation_study stats       [--out-dir D]

--queries replaces the drawn sample with explicit ids (smoke test only; recorded as such in sample.json).
Run from the repo root after `source ~/research/codeqa/env.sh`.
"""
import sys

sys.dont_write_bytecode = True  # same effect as PYTHONDONTWRITEBYTECODE: importing the verifier must not touch app/

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
from importlib.metadata import version  # noqa: E402
from pathlib import Path  # noqa: E402

from experiments.src import generation as G  # noqa: E402
from experiments.src.bright_data import load_config, load_corpus, load_label_sets  # noqa: E402
from experiments.src.evaluation import load_run, run_metadata  # noqa: E402
from experiments.src.failure_labelling import fenced  # noqa: E402
from experiments.src.leetcode_match import load_leetcodedataset  # noqa: E402
from experiments.src.sandbox import check_image, program, run  # noqa: E402

CONFIG = "experiments/configs/generation.yaml"


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


class Ctx:
    def __init__(self, out_dir: str | None):
        self.cfg = load_config(CONFIG)
        self.study = self.cfg["study"]
        self.out = Path(out_dir or self.cfg["output_dir"])
        self.data_cfg = load_config(self.cfg["data_config"])
        self.llm_cfg = load_config(self.cfg["llm_config"])
        self._queries = {}

    def queries(self, domain: str) -> dict:
        if domain not in self._queries:
            qs = load_label_sets(self.data_cfg, domain)[self.cfg["labels"]].queries
            self._queries[domain] = {q.id: q for q in qs}
        return self._queries[domain]

    def sample(self) -> dict:
        return json.loads((self.out / "sample.json").read_text())

    def answers(self, domain: str) -> list[dict]:
        return read_jsonl(self.out / "answers" / f"{domain}.jsonl")

    def problems_by_query(self) -> dict[str, dict]:
        lcd = self.cfg["leetcodedataset"]
        by_id = {p["question_id"]: p for p in load_leetcodedataset(lcd["repo"], lcd["revision"], lcd["files"])}
        m = json.loads((Path(self.cfg["output_dir"]) / "leetcode_matching.json").read_text())["per_query"]
        return {q: by_id[v["question_id"]] for q, v in m.items() if "question_id" in v}

    def reference(self) -> dict:
        return json.loads((Path(self.cfg["output_dir"]) / "reference_check.json").read_text())


# ---------- stages ----------

def stage_sample(ctx: Ctx, explicit: list[str] | None) -> None:
    ref = ctx.reference()
    populations = {"leetcode": ref["population_for_sampling"],
                   "stackoverflow": list(ctx.queries("stackoverflow"))}
    if explicit:
        ids = dict(e.split("=", 1) for e in explicit)
        drawn = G.draw_samples(populations, ctx.study["sample"]["size"], ctx.study["sample"]["seed"])
        for d, q in ids.items():
            if q not in populations[d]:
                raise SystemExit(f"{d} {q} is not in the population")
            if q in drawn[d]:
                raise SystemExit(f"{d} {q} is in the drawn sample; the smoke test must use a query outside it")
        samples, kind = {d: [q] for d, q in ids.items()}, "explicit (smoke test, not the study sample)"
        hand = None
    else:
        samples = G.draw_samples(populations, ctx.study["sample"]["size"], ctx.study["sample"]["seed"])
        kind = "drawn"
        hc = ctx.study["hand_check"]
        hand = [{"condition": c, "query_id": q} for c, q in
                G.hand_check_items(samples["stackoverflow"], hc["per_condition"], hc["seed"])]
    write_json(ctx.out / "sample.json", {
        "kind": kind, "rule": "experiments/protocol.md, Generation study", "sample_rule": ctx.study["sample"],
        "population_size": {d: len(p) for d, p in populations.items()},
        "sampled_in_draw_order": samples, "hand_check_items": hand, "metadata": run_metadata()})
    print(json.dumps({"kind": kind, "sampled_in_draw_order": samples}, indent=2))


def stage_generate(ctx: Ctx) -> None:
    import mlx.core as mx
    from mlx_lm import load

    from experiments.src.reformulation import mlx_generate

    st, m = ctx.study, ctx.llm_cfg["models"][ctx.study["answer_model"]]
    mx.random.seed(ctx.llm_cfg["generation"]["seed"])
    model, tok = load(m["repo"], revision=m["revision"])
    encode = lambda t: tok.encode(t, add_special_tokens=False)  # noqa: E731
    settings = {"model": st["answer_model"], "repo": m["repo"], "revision": m["revision"], "sampler": "greedy",
                "enable_thinking": False, "seed": ctx.llm_cfg["generation"]["seed"],
                "max_new_tokens": st["answer_max_new_tokens"], "doc_max_tokens": st["doc_max_tokens"],
                "docs_per_condition": st["docs_per_condition"], "system": G.SYSTEM,
                "versions": {p: version(p) for p in ("mlx", "mlx-lm", "transformers")}}
    settings_sha = sha(settings)
    sample = ctx.sample()["sampled_in_draw_order"]
    problems = ctx.problems_by_query() if "leetcode" in sample else {}
    for domain, qids in sample.items():
        queries = ctx.queries(domain)
        corpus = load_corpus(ctx.data_cfg["dataset"], domain, ctx.data_cfg["revision"])
        docs = dict(zip(corpus.ids, corpus.contents))
        r3 = load_run(Path(ctx.cfg["r3_run"]) / domain / "run.json")[domain]
        path = ctx.out / "answers" / f"{domain}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        done = {}
        for r in read_jsonl(path):
            if r["settings_sha256"] != settings_sha:
                raise SystemExit(f"{path} was written with different settings; use a new out dir")
            done[(r["query_id"], r["condition"])] = r
        with path.open("a", encoding="utf-8") as f:
            for qid in qids:
                q = queries[qid]
                starter = problems[qid]["starter_code"] if domain == "leetcode" else None
                for cond in G.CONDITIONS:
                    if (qid, cond) in done:
                        continue
                    ids, dropped = G.condition_doc_ids(cond, [d for d, _ in r3[qid]], q.gold_ids)
                    shown = [G.truncate_doc(docs[d], encode, tok.decode, st["doc_max_tokens"]) for d in ids]
                    msgs = G.answer_messages(q.query, [s[0] for s in shown], starter)
                    prompt_ids = list(tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False))
                    g = mlx_generate(model, tok, prompt_ids, st["answer_max_new_tokens"])
                    row = {"domain": domain, "query_id": qid, "condition": cond, "doc_ids": ids,
                           "gold_dropped": dropped, "doc_truncated": [s[1] for s in shown],
                           "doc_tokens": [s[2] for s in shown], "doc_texts": [s[0] for s in shown],
                           "messages": msgs, "prompt_tokens": g["prompt_tokens"], "answer": g["raw"],
                           "finish_reason": g["finish_reason"], "generation_tokens": g["generation_tokens"],
                           "truncated": g["finish_reason"] == "length", "gen_s": round(g["gen_s"], 2),
                           "settings_sha256": settings_sha}
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    print(domain, qid, cond, g["finish_reason"], g["generation_tokens"], f"{g['gen_s']:.1f}s", flush=True)
    write_json(ctx.out / "answers" / "settings.json", settings | {"settings_sha256": settings_sha,
                                                                  "metadata": run_metadata()})


def stage_score(ctx: Ctx) -> None:
    sb, ref = ctx.cfg["sandbox"], ctx.reference()
    check_image(sb["image_tag"], ref["image"]["image_id"])
    problems = ctx.problems_by_query()
    rows = []
    for a in ctx.answers("leetcode"):
        code = G.extract_code(a["answer"])
        if a["truncated"]:
            res = {"status": "truncated", "passed": None}
        elif code is None:
            res = {"status": "no_code_block", "passed": None}
        else:
            res = run(sb, program(problems[a["query_id"]], code))
        rows.append({"query_id": a["query_id"], "condition": a["condition"], "truncated": a["truncated"],
                     "code_found": code is not None, **res,
                     "correct": G.leetcode_correct(a["truncated"], code, res["passed"])})
        print(a["query_id"], a["condition"], res["status"], flush=True)
    write_json(ctx.out / "scores" / "leetcode.json", {"image": ref["image"], "sandbox": sb, "rows": rows,
                                                       "metadata": run_metadata()})


def stage_judge(ctx: Ctx) -> None:
    import mlx.core as mx
    from mlx_lm import load

    from experiments.src.reformulation import mlx_generate

    st, m = ctx.study, ctx.llm_cfg["models"][ctx.study["judge_model"]]
    answers = ctx.answers("stackoverflow")
    queries = ctx.queries("stackoverflow")
    order = G.judge_order(len(answers), st["judge_order_seed"])
    mx.random.seed(ctx.llm_cfg["generation"]["seed"])
    model, tok = load(m["repo"], revision=m["revision"])
    rows = []
    for i in order:
        a = answers[i]
        q = queries[a["query_id"]]
        msgs = G.judge_messages(q.query, q.gold_answer, a["answer"])
        ids = list(tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False))
        g = mlx_generate(model, tok, ids, st["judge_max_new_tokens"])
        verdict = G.parse_verdict(g["raw"])
        rows.append({"query_id": a["query_id"], "condition": a["condition"], "judge_position": len(rows),
                     "raw": g["raw"], "verdict": verdict, "parsed": verdict is not None,
                     "truncated_answer": a["truncated"], "prompt_tokens": g["prompt_tokens"],
                     "correct": G.stackoverflow_correct(a["truncated"], verdict)})
        print(a["query_id"], a["condition"], repr(g["raw"]), flush=True)
    write_json(ctx.out / "judge" / "stackoverflow.json", {
        "model": st["judge_model"], "repo": m["repo"], "revision": m["revision"], "sampler": "greedy",
        "enable_thinking": False, "max_new_tokens": st["judge_max_new_tokens"], "system": G.JUDGE_SYSTEM,
        "user_template": G.JUDGE_USER, "order_seed": st["judge_order_seed"], "rows": rows,
        "metadata": run_metadata() | {"versions": {p: version(p) for p in ("mlx", "mlx-lm", "transformers")}}})


def stage_verify(ctx: Ctx) -> None:
    rows = []
    for domain in ctx.sample()["sampled_in_draw_order"]:
        answers = ctx.answers(domain)
        b_docs = {a["query_id"]: a["doc_texts"] for a in answers if a["condition"] == "B"}
        queries = ctx.queries(domain)
        for a in answers:
            v = G.run_verifier(queries[a["query_id"]].query, a["answer"], b_docs[a["query_id"]])
            rows.append({"domain": domain, "query_id": a["query_id"], "condition": a["condition"], **v})
    write_json(ctx.out / "verifier" / "verifier.json", {
        "agent": "app/agents/verifier_agent.py VerifierAgent() defaults", "documents": "condition B's five truncated "
        "R3 documents, as shown in B's prompt, for every condition", "rows": rows, "metadata": run_metadata()})


def stage_hand_sheet(ctx: Ctx) -> None:
    s = ctx.sample()
    if not s["hand_check_items"]:
        raise SystemExit("no hand-check items in this sample (smoke test?)")
    answers = {(a["query_id"], a["condition"]): a for a in ctx.answers("stackoverflow")}
    judge = {(r["query_id"], r["condition"]): r for r in
             json.loads((ctx.out / "judge" / "stackoverflow.json").read_text())["rows"]}
    queries = ctx.queries("stackoverflow")
    sheet_dir, key_dir = ctx.out / "hand_check", ctx.out / "hand_check_key"
    if (sheet_dir / "sheet.csv").exists():
        raise SystemExit(f"{sheet_dir / 'sheet.csv'} exists; refusing to overwrite")
    (sheet_dir / "items").mkdir(parents=True, exist_ok=True)
    key = []
    with (sheet_dir / "sheet.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["order", "item_file", "verdict", "note"])
        for n, it in enumerate(s["hand_check_items"], 1):
            q, a = queries[it["query_id"]], answers[(it["query_id"], it["condition"])]
            name = f"items/{n:02d}.md"
            (sheet_dir / name).write_text(
                f"# Item {n:02d}\n\n## Question\n\n{fenced(q.query)}\n\n## Reference answer (gold_answer)\n\n"
                f"{fenced(q.gold_answer)}\n\n## Candidate answer\n\n{fenced(a['answer'])}\n", encoding="utf-8")
            w.writerow([n, name, "", ""])
            j = judge[(it["query_id"], it["condition"])]
            key.append({"order": n, "query_id": it["query_id"], "condition": it["condition"],
                        "judge_verdict": j["verdict"], "judge_raw": j["raw"]})
    (sheet_dir / "README.md").write_text(
        "# Judge hand check\n\nFor each item, read the question, the reference answer and the candidate answer. "
        "In sheet.csv write `CORRECT` or `INCORRECT` in the verdict column: does the candidate answer correctly "
        "answer the question, consistent with the reference answer? It may differ from the reference in wording "
        "or approach. Notes are optional. Do not look at anything outside this folder while checking.\n",
        encoding="utf-8")
    write_json(key_dir / "key.json", {"note": "Do not show to the hand checker.", "items": key,
                                      "metadata": run_metadata()})
    print(f"Wrote {sheet_dir} and {key_dir / 'key.json'}")


def stage_stats(ctx: Ctx) -> None:
    sample = ctx.sample()["sampled_in_draw_order"]
    bs = ctx.study["bootstrap"]
    out = {"sample_kind": ctx.sample()["kind"], "domains": {}}
    verifier = json.loads((ctx.out / "verifier" / "verifier.json").read_text())["rows"]
    for domain, qids in sample.items():
        answers = ctx.answers(domain)
        if domain == "leetcode":
            rows = json.loads((ctx.out / "scores" / "leetcode.json").read_text())["rows"]
        else:
            rows = json.loads((ctx.out / "judge" / "stackoverflow.json").read_text())["rows"]
        correct = {(r["query_id"], r["condition"]): r["correct"] for r in rows}
        if set(correct) != {(q, c) for q in qids for c in G.CONDITIONS}:
            raise SystemExit(f"{domain}: scored rows do not cover every query and condition")
        per_cond = {c: [correct[(q, c)] for q in qids] for c in G.CONDITIONS}
        trunc = {(a["query_id"], a["condition"]): a["truncated"] for a in answers}
        per_cond_trunc = {c: [trunc[(q, c)] for q in qids] for c in G.CONDITIONS}
        d = {"stats": G.condition_stats(per_cond, bs["resamples"], bs["seed"]),
             "exploratory_nontruncated_differences": G.nontruncated_differences(
                 per_cond, per_cond_trunc, bs["resamples"], bs["seed"]),
             "truncated_answers": {c: sum(a["truncated"] for a in answers if a["condition"] == c)
                                   for c in G.CONDITIONS},
             "gold_documents_dropped": {"queries_with_drops": sum(a["gold_dropped"] > 0 for a in answers
                                                                  if a["condition"] == "C"),
                                        "documents_dropped": sum(a["gold_dropped"] for a in answers
                                                                 if a["condition"] == "C")},
             "documents_truncated": {c: sum(sum(a["doc_truncated"]) for a in answers if a["condition"] == c)
                                     for c in ("B", "C")}}
        if domain == "leetcode":
            d["outcomes"] = {c: {s: sum(r["status"] == s for r in rows if r["condition"] == c)
                                 for s in ("pass", "fail", "timeout", "truncated", "no_code_block")}
                             for c in G.CONDITIONS}
        else:
            d["judge"] = {c: {"CORRECT": sum(r["verdict"] == "CORRECT" for r in rows if r["condition"] == c),
                              "INCORRECT": sum(r["verdict"] == "INCORRECT" for r in rows if r["condition"] == c),
                              "unparsed": sum(not r["parsed"] for r in rows if r["condition"] == c)}
                          for c in G.CONDITIONS}
        vrows = {(r["query_id"], r["condition"]): r for r in verifier if r["domain"] == domain}
        d["verifier_flag_rates"] = {c: G.flag_rates([vrows[(q, c)] | {"correct": correct[(q, c)]} for q in qids])
                                    for c in G.CONDITIONS}
        out["domains"][domain] = d
    write_json(ctx.out / "stats.json", out | {"metadata": run_metadata()})
    print(json.dumps(out, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["sample", "generate", "score", "judge", "verify", "hand-sheet", "stats"])
    p.add_argument("--out-dir")
    p.add_argument("--queries", nargs="+", help="domain=query_id; smoke test only")
    a = p.parse_args()
    ctx = Ctx(a.out_dir)
    if a.queries and a.stage != "sample":
        raise SystemExit("--queries only applies to the sample stage")
    {"sample": lambda: stage_sample(ctx, a.queries), "generate": lambda: stage_generate(ctx),
     "score": lambda: stage_score(ctx), "judge": lambda: stage_judge(ctx), "verify": lambda: stage_verify(ctx),
     "hand-sheet": lambda: stage_hand_sheet(ctx), "stats": lambda: stage_stats(ctx)}[a.stage]()


if __name__ == "__main__":
    main()
