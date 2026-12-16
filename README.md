# Query rewriting, failure analysis and retrieval-augmented generation on BRIGHT (LeetCode and StackOverflow)

Author: Riyam Patel

This repository extends a course project at NYU. It contains the code, configuration, pre-registered protocol
and results for retrieval experiments (BM25, SBERT and fused retrieval, plus LLM query rewriting) on the
BRIGHT LeetCode and StackOverflow domains. It also contains a failure analysis of the queries where retrieval
missed, and a generation study comparing answers written with no documents, with retrieved documents and with
gold documents.

The analysis rules, including every amendment and the choices made after seeing results, are in
`experiments/protocol.md`.

## Layout

- `experiments/configs/`: YAML configs for every stage, and the Dockerfile for the code sandbox.
- `experiments/src/`: library code (data loading, retrieval, evaluation, fusion, generation, sandbox).
- `experiments/scripts/`: one entry point per stage; each script's docstring gives its usage.
- `experiments/tests/`: tests (`pytest`).
- `experiments/results/`: saved runs, metrics, labels and analysis outputs, each with the config and metadata
  that produced it.
- `app/`: the two files from the original course project that the experiments use: the verifier
  (`app/agents/verifier_agent.py`) and the query reformulator that R4 reproduces
  (`app/featurization/feature_pipeline_bright.py`).

## Quick start

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), and Docker for the code sandbox. The
LLM stages run locally with MLX, so they need an Apple silicon Mac.

```bash
uv sync                                   # create .venv from pyproject.toml / uv.lock
source .venv/bin/activate
python -m pytest experiments/tests        # some tests need the data download and Docker; see below

# Data: BRIGHT is fetched from Hugging Face at the pinned revision on first use
# (experiments/configs/bright_data.yaml). Set HF_HOME to choose the cache location.

# Retrieval
python -m experiments.scripts.run_bm25
python -m experiments.scripts.run_sbert
python -m experiments.scripts.run_rrf

# LLM query rewriting (R4-R7) and retrieval with the rewritten queries
python -m experiments.scripts.generate_queries_flan
python -m experiments.scripts.generate_queries --model qwen3.5-4b --domain leetcode
python -m experiments.scripts.run_llm_retrieval --domain leetcode

# Generation study: LeetCode matching and reference check, then one stage per call
docker build -t codeqa-sandbox:1 -f experiments/configs/sandbox.Dockerfile experiments/configs
python -m experiments.scripts.leetcode_match_and_reference
python -m experiments.scripts.generation_study sample      # then: generate, score, judge, verify, hand-sheet, stats
```

Each script reads its defaults from `experiments/configs/`; check a script's docstring before running it. The
LeetCode scoring stage refuses to run unless the sandbox image id matches the one recorded in
`experiments/results/generation/reference_check.json`. A rebuilt image gets a new id, so re-run the reference
check after rebuilding.

Some tests check files against git (for example that a file is tracked). They fail in a copy without git
history; this does not affect the code.

## Notes on the released data

- `experiments/results/generation/answers/*.jsonl` are stripped copies: they keep the query id, condition,
  model answer, outcome fields, document ids and token counts, and drop the full prompts and document text.
  They were made with `experiments/scripts/strip_answers.py`. The verifier stage needs the document text, so it
  cannot be re-run from these files; regenerate the answers to do that. The statistics stage reads only the
  kept fields.
- The failure-labelling sheets that showed queries and documents, and the hand-check item files, are not
  included. The labels, the key, `runs.json` and the agreement outputs are included.
- The failure-labelling run A labels were produced by an LLM; `experiments/protocol.md` and
  `experiments/results/failure_labelling/labels/runs.json` record which model.
- `experiments/results/related_work/` is a dated snapshot of OpenAlex citation data.

## Data sources and attribution

- **BRIGHT**: "BRIGHT: A Realistic and Challenging Benchmark for Reasoning-Intensive Retrieval",
  arXiv:2407.12883; dataset `xlangai/BRIGHT` on Hugging Face. Queries, documents and gold answers belong to
  their owners under the dataset's licence; see the dataset card.
- **LeetCode**: problem statements in the BRIGHT LeetCode domain, and the starter code and tests used for
  scoring, are LeetCode's. Tests and starter code come from `newfacade/LeetCodeDataset` on Hugging Face; see
  its dataset card for its licence.
- **StackOverflow**: questions and answers in the BRIGHT StackOverflow domain come from Stack Overflow
  (Stack Exchange), where users contribute them under CC BY-SA. Some generated answers in
  `experiments/results/generation/answers/stackoverflow.jsonl` quote parts of these questions.
- **OpenAlex**: citation metadata in `experiments/results/related_work/` comes from OpenAlex (CC0).

## Licence

[LICENCE TO BE CHOSEN]
