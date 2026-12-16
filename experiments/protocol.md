# Protocol (fixed before any LLM retrieval results; baselines R1-R3 already seen)

Model: Qwen3.5-4B 4-bit, greedy, thinking off, max 200 new tokens. 9B is a sensitivity check with identical prompts.
Input: the full query field. Never the reasoning field. Same prompts for both domains, no examples.

R5 (rewrite):
"Rewrite the programming question below as a search query for finding documents that help solve it. Name the underlying problem and the concepts, algorithms, data structures, APIs or likely error causes involved. Do not solve it or write code. Reply with the query only, at most 80 words."

R5b (noise control, same task reworded):
"Turn the programming question below into a query a search engine could use to find helpful reference material. Focus on the core problem and the techniques, concepts, APIs or probable error causes behind it. No solution and no code. Output only the query, 80 words maximum."

R6 (decompose):
"Break the programming question below into exactly 3 search queries, each targeting a different concept or piece of knowledge needed to answer it. Do not solve it or write code. Reply with 3 lines, one query per line, at most 30 words each."

R7: apply the R6 prompt to the R5 output.
R4: the existing Flan-T5 reformulation as in app/, with sampling off.

Parsing: strip numbering and blank lines; use the first 3 lines. If output is empty, use the original query. Count fallbacks, short outputs and outputs that hit the token limit.

Retrieval: for each query text, BM25 and SBERT top 100, fused with RRF k=60. For R6 and R7, fuse the sub-query results with RRF k=60. Report BM25-only and SBERT-only too. Primary = fused.

Analysis: primary metric nDCG@10, per domain. Oracle = per-query max(R5, R6). Noise control = per-query max(R5, R5b). Routing headroom = oracle gain minus noise-control gain, both over the better fixed strategy. Paired bootstrap, 10,000 resamples, seed 0, 95% intervals.

Prompts may be checked for output format on made-up questions only.

## Clarifications (before any LLM results)

1. A "short output" is a query with fewer than 5 words. It is only counted, not replaced.
2. R5/R5b: join all non-blank lines into one query.
3. R6/R7: use the first 3 non-blank lines. With 1 or 2 lines, fuse what there is. With none, use the input of that step (original query for R6, R5 query for R7). An empty R5 output means R7 starts from the original query.
4. Candidates for the oracle are R5 and R6 only; R3 is reported alongside. This replaces the headroom formula:
   routing gain = mean(max(R5,R6) per query) - max(mean R5, mean R6)
   noise gain   = mean(max(R5,R5b) per query) - max(mean R5, mean R5b)
   headroom     = routing gain - noise gain
   Per domain, fused retriever, nDCG@10. Recompute the whole formula inside each bootstrap resample.
5. R4: reproduce QueryReformulator in app/featurization/feature_pipeline_bright.py: google/flan-t5-base (pin the revision), same prompt, query[:300], input max_length 512, output max_length 100, num_beams=4, early_stopping=True, no sampling, and the same keyword check with its query[:200] fallback. Run in float32 and record that the original used float16. Report the fallback rate.
6. StackOverflow: main labels are primary; also report pre_2026_11_07.
7. Numbering: remove one leading marker per line only when followed by whitespace, matching ^\s*(\d+[.):]|[-*•])\s+ . Nothing else is removed (so "3.5 ..." and "-1 index ..." stay intact).

## Exploratory analysis (declared after inspecting query outputs, before any scoring)

For LeetCode R5, R5b and R7, also score queries with matches of (?i)leetcode\s*(problem\s*)?#?\s*\d+ removed. Primary results are unchanged. Problem titles without numbers are not covered.

## Secondary analysis (declared before any LLM-query scoring; baselines R1-R3 already seen)

Secondary analysis: router choosing R5 or R6 per query.
- Label: R6 if nDCG@10(R6) > nDCG@10(R5), else R5. Training weight = absolute nDCG@10 difference, so ties have no weight.
- Feature sets, all reported:
  S: original query word count; (score1 - score10) / score1 for BM25 and for SBERT on the original query.
  S+A: S plus top-10 overlap between BM25 and SBERT for the original query.
  S+A+B: S+A plus top-10 overlap between fused R5 and fused R5b results. B needs one extra LLM call; report that cost.
- Overlap = shared documents / 10, after removing excluded_ids.
- scikit-learn LogisticRegression, default settings, features standardised on training folds only. 5-fold, shuffled, seed 0. If a training fold has one class, predict it.
- Per domain, fused retrieval, main labels, 4B primary and 9B sensitivity.
- Compare with always-R5, always-R6 and the oracle. Report gain over the better fixed method with a paired bootstrap (10,000 resamples, seed 0). Report the share of oracle headroom captured only if the headroom interval is above zero.
- Report whether or not it helps.

## Clarifications for retrieval, analysis and router (before any LLM-query scoring)

8. R6/R7: two-level fusion. Fuse each sub-query's BM25 and SBERT, then RRF across sub-queries (k=60).
9. Number removal: collapse whitespace after removal. Drop a sub-query that becomes empty. If the query or all sub-queries become empty, use the original query with the same regex applied.
10. Score-gap feature: 0 when score1 <= 0. Report how often this happens.
11. "One class" counts only training rows with weight above 0.
12. Share of headroom captured = router gain / headroom (routing gain minus noise gain), only when the headroom interval is above zero. Also report router gain / routing gain, labelled as the share of the uncorrected oracle gap. Do not cap either ratio; either can be negative or above 1.

## Exploratory, added after seeing the primary results

For R5, R5b, R6 and R7, both models and both domains, fuse the saved fused R3 top-100 with the saved fused method top-100 (RRF, k=60, equal weight). Report nDCG@10 and recalls, and the difference from R3 with the same paired bootstrap. Report all 16 comparisons, whatever the outcome. Primary results unchanged.

## Failure labelling (rule fixed before the sample is drawn)

Population: per domain, queries whose fused R3 top 10 (original query, main labels, excluded_ids removed) contains no gold document. Order the population by integer query id and draw numpy.random.default_rng(0).choice(n, size=min(30, n), replace=False), separately per domain, each with a fresh generator seeded 0. Files are numbered in draw order.

Shown to the annotator: the question (query field only, never reasoning), the gold documents (first 6,000 characters each), BRIGHT's gold_answer where it is not N/A, and the R3 fused top 10 in rank order (first 1,500 characters each). Every truncation says how many characters are shown out of how many. Method outcomes are never shown.

Categories: vocabulary mismatch; needs an algorithmic insight; doubtful gold label; duplicate or degenerate passage; under-specified query; other (with a note). One primary category per query, plus an optional secondary. Only the primary category is used for counts and agreement.

One annotator (this replaces two-annotator labelling; the second annotator is not available). Round 1: all 60 sampled queries, in labels_round1.csv. Round 2 (relabel set, fixed now): with one generator numpy.random.default_rng(1), draw rng.choice(30, size=10, replace=False) over the LeetCode sample in draw order, then the same over the StackOverflow sample, then shuffle the combined 20 with rng.permutation(20). Round 2 is labelled in labels_round2.csv in that order, after round 1 is finished and without looking at round 1 labels. Agreement between rounds is reported on the primary category (percent agreement and Cohen's kappa).

Which methods retrieve a gold document for each sampled query is saved separately (key/), not shown to the annotator, and not committed until both rounds are done.

Amendment, written after the labels were made and before any agreement or method outcomes were computed: an LLM labelled all 60 queries (run A, one run, in Claude Code; isolation from key/ was not enforced). One author labelled the pre-specified 20 without seeing model labels. This replaces single-human labelling. Report Cohen's kappa, author vs run A. The failure analysis is exploratory. Disagreements are not edited.

## Generation study (rules fixed before LeetCode matching and before any generation)

Data. BRIGHT main labels only (StackOverflow pre_2026_11_07 is not used here). LeetCodeDataset: newfacade/LeetCodeDataset, revision 215604aeed660029df7de2fea5a4d7b6ed476a08, train and test files pooled (2,869 problems).

LeetCode matching. Normalise text: lowercase, delete backslashes, replace every run of characters other than a-z and 0-9 with one space, strip. Statement = the normalised text before the first "example 1" (the whole normalised text if absent). A BRIGHT query matches a dataset problem if the statements are equal and exactly one problem has that statement. Otherwise, it matches if exactly one problem has difflib.SequenceMatcher(None, a, b).ratio() >= 0.90 on the statements. Anything else (no candidate, or several) is unmatched. Report matched (exact and fuzzy, with the fuzzy ratios), unmatched, and any dataset problem matched by more than one query.

Reference check. Every matched problem's reference solution is run through the same harness as model answers: program = the problem's prompt field + "\n" + code + "\n" + the problem's test field + "\ncheck(" + entry_point + ")\n". Pass = exit code 0 within 30 seconds wall time. Problems whose reference fails are excluded before sampling and reported.

Sandbox. All dataset and generated code runs only in Docker: --network none, --read-only, a tmpfs /tmp, non-root user, --cpus 1, --memory 512m, --pids-limit 128, one fresh container per program, 30 s wall timeout (container killed). Image: python:3.12-slim pinned by digest, plus sortedcontainers (the only non-standard-library import in the dataset's prompts and tests) pinned by version. Record the base and built image digests.

Sample. Per domain, order the population by integer query id and draw numpy.random.default_rng(0).choice(n, size=min(50, n), replace=False), a fresh generator per domain. LeetCode population: matched queries whose reference passes. StackOverflow population: all 117 queries (all have gold_answer).

Conditions. A: no documents. B: the first 5 documents of the saved fused R3 run (original query, excluded_ids removed). C: gold documents in BRIGHT's order, at most 5; report how many gold documents are dropped. For LeetCode, C is called "gold documents (related solutions)": these are solutions to other problems, never an oracle answer. Each document is cut to its first 1,200 tokens (Qwen3.5-4B tokenizer), so at most 6,000 document tokens; a cut document ends with the line "[document truncated]".

Answering model. Qwen3.5-4B (llm.yaml, MLX 4-bit, pinned revision), thinking off, greedy, seed 0, max 1,024 new tokens. An answer that reaches 1,024 tokens without ending is truncated and counts as incorrect; report how many.

System message (all conditions, both domains):
"You are a helpful programming assistant. Answer the user's question. Any documents provided may or may not be relevant to the question."

User message, conditions B and C ({k} = 1..number of documents):
"Documents:\n\n[1]\n{document 1}\n\n[2]\n{document 2}\n\n...\n\nQuestion:\n{BRIGHT query}"
User message, condition A: "Question:\n{BRIGHT query}"
LeetCode, all three conditions, append to the user message:
"\n\nWrite a Python 3 solution using this starter code:\n```python\n{starter_code}\n```\nGive the complete solution in one ```python code block."

LeetCode scoring. Code = the last fenced block in the answer whose info string is python, py, python3 or empty. No such block counts as incorrect; report how many. Correct = the program above passes.

StackOverflow judge. Qwen3.5-9B (llm.yaml, MLX 4-bit), thinking off, greedy, seed 0, max 8 new tokens. All 150 answers judged in an order shuffled with numpy.random.default_rng(0).permutation(150); the prompt never states the condition.
System: "You grade answers to programming questions."
User: "Question:\n{BRIGHT query}\n\nReference answer:\n{gold_answer}\n\nCandidate answer:\n{answer}\n\nDoes the candidate answer correctly answer the question, consistent with the reference answer? It may differ from the reference in wording or approach. Reply with exactly one word: CORRECT or INCORRECT."
Verdict = first word of the output, uppercased, with punctuation stripped; anything other than CORRECT or INCORRECT counts as incorrect and is reported.

Hand check. One generator numpy.random.default_rng(1): rng.choice(50, size=10, replace=False) over the StackOverflow sample for A, then B, then C, then shuffle the 30 with rng.permutation(30). A blank sheet shows question, gold_answer and answer only (no condition, no judge verdict). Report percent agreement and Cohen's kappa, author vs judge.

Verifier. app/agents/verifier_agent.VerifierAgent (default settings, app/ unchanged), run on every answer with the same five truncated R3 documents as condition B, for all conditions. Primary flag: is_hallucinating. Also report suggest_regeneration. Report flag rates on correct and on incorrect answers, per domain and condition. It is a keyword-overlap heuristic, not a fact checker.

Analysis. Per domain: accuracy per condition, and paired differences B-A, C-A, C-B with a paired bootstrap over queries (10,000 resamples, seed 0, 95% percentile interval). All comparisons are reported, whatever the outcome.

Amendment before any sampled query was run: max new tokens raised from 1,024 to 2,048 for all conditions and both domains, because 2 of 3 StackOverflow smoke-test answers (1 out-of-sample query) reached the cap. Truncated answers still count as incorrect.

Exploratory, added after seeing truncation counts but before any accuracy was computed: for each pairwise condition comparison, also report the paired difference on queries where neither answer was truncated, with n. The primary analysis is unchanged.

Decided after the generation run (after accuracies, judge verdicts and verifier rates were computed); these choices were not fixed above:
1. Hand-check validation: a verdict counts only if it is exactly CORRECT or INCORRECT; case and whitespace are not normalised, and the sheet is not edited.
2. Hand-check agreement: Cohen's kappa via scikit-learn cohen_kappa_score with both labels fixed (the same method as the failure-labelling agreement); the 2x2 tables have the author as rows and the judge as columns.
3. Exploratory non-truncated comparison: each pairwise comparison uses its own bootstrap index matrix (10,000 resamples, seed 0), because n differs by pair; the accuracies within each subset are also reported.
4. Verifier flag rates: correct versus incorrect uses the primary correctness definition, so truncated answers count as incorrect.
