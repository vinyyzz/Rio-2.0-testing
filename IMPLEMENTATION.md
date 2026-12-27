# Scientific-paper QA

This project asks which ways of splitting and searching English NLP papers recover human-marked evidence, and how that affects answer accuracy and faithfulness.

## Step 1 · Trace one question

In this handmade example, the **paper** is the source text, the **question** asks for a detail from that text, the **reference answer** is the expected response, and the **gold evidence** is the exact passage marked by the annotator as supporting that response. The example is for practice only. Step 1 uses Python’s standard library and runs offline.

Open this project folder in VS Code. If `.venv` needs to be rebuilt, open **Terminal → New Terminal** and run the setup command below.

```zsh
python3.12 -m venv .venv
```

Open the Command Palette with `Cmd+Shift+P` and search for `Python: Select Interpreter`. Check that `.venv (3.12.5)` is selected. If it’s missing from the list, choose **Enter interpreter path** and select `.venv/bin/python` in this project. Open a new integrated terminal and verify the Python version and executable path. The version should start with `3.12` and the path should end in `/.venv/bin/python`.

```zsh
python -c 'import sys; print(sys.version.split()[0]); print(sys.executable)'
```

If the new terminal did not activate `.venv`, run `source .venv/bin/activate` and repeat the check.

Run the example from the project folder with this command.

```zsh
./.venv/bin/python trace_question.py
```

The terminal shows the question, two passages in paper order, the reference answer `span-level F1`, and gold evidence ID `p2`.

### Follow the data

1. Open `examples/teaching_question.jsonl` and turn on word wrap with `Option+Z` if needed. Find the paper, its two passages, the question, and the two reference labels.
2. Open `trace_question.py`. `json.loads` turns the line into Python data. The `for` loop prints passages in the order they appear in the file. The last two lines of output come from the labels in the fixture.
3. Open `the local project log` for the setup and verification record.

First read the question and stop before looking at the last line of output. Choose the shortest phrase that answers it and write down its passage ID. Then check your choices against the printed labels. The phrase `span-level F1` appears in `p2`. Passage `p1` is a distractor because it describes training data size.

For a quick experiment, swap the two passage objects in the fixture, rerun the command, and restore their order. The printed passages change order and the gold evidence ID stays `p2`, since it identifies the passage itself. If a search method returned only `p1`, what would be missing from its results?

## Step 2 · Build and freeze the QASPER benchmark

The benchmark uses Ai2's QASPER v0.3 release of questions, human answers, and evidence for NLP papers. The dataset card describes the corpus as English. We also checked the abstracts and opening text of the selected papers for English prose. [QASPER dataset card](https://huggingface.co/datasets/allenai/qasper) · [Dasigi et al., 2021](https://aclanthology.org/2021.naacl-main.365/)

### Run in the VS Code terminal

The two source archives are already in `data/raw/` in this workspace. To reproduce from a fresh copy, download the pinned release once.

```zsh
mkdir -p data/raw
curl -fL -o data/raw/qasper-train-dev-v0.3.tgz https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz
curl -fL -o data/raw/qasper-test-and-evaluator-v0.3.tgz https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz
```

Prepare or restore the frozen local JSONL files, then open the development example. Both commands run offline with the archives in place.

```zsh
./.venv/bin/python benchmark.py prepare
./.venv/bin/python benchmark.py inspect
```

### Selection and freeze

| Benchmark split | Official QASPER split | Papers | Questions | Human references |
| --- | --- | ---: | ---: | ---: |
| Development | Dev (281 candidates) | 50 | 166 | 297 |
| Held-out | Test (416 candidates) | 125 | 438 | 1,051 |
| Total | | 175 | 604 | 1,348 |

Within each official split, sort the arXiv paper IDs by the SHA-256 of `42:<paper_id>`, breaking ties by paper ID. Take the first 50 or 125 and keep every question for each chosen paper. Use development for method choices. The manifest records membership down to the original question IDs, the source archive checksums, and the checksums for the prepared files. `prepare` reproduces those files and stops if the generated snapshot would change the freeze.

| File in `data/benchmark/` | Contents |
| --- | --- |
| `manifest.json` | Release, seed, split counts, paper and question IDs, and checksums |
| `papers.jsonl` | Paper titles, abstracts, section headings and paragraphs in source order |
| `questions.jsonl` | Question text and its paper ID, question ID, and split |
| `references.jsonl` | One row per question with all human answers, their types, unanswerable flags, and evidence |
| `evidence_issues.jsonl` | Empty evidence lists and items without a unique paragraph match |

The retriever will use a question and its paper's body passages with section locations. Reference answers and evidence are for evaluation. The `inspect` command joins all three files so you can trace the human labels back to the paper.

### How the evidence maps

Each source paragraph gets an ID made from the paper ID, section position, and paragraph position. For example, `1707.06806:s005:p001` is the first paragraph of the fifth section. QASPER stores paragraph evidence as text. The preparation code first tries exact text, then collapses runs of whitespace and tries again. If multiple paragraphs still match, it records the candidate IDs without choosing a location. Headings and `FLOAT SELECTED` figure or table markers are separately logged when they do not map to a body paragraph. The stored paragraph text comes directly from the source.

The frozen dataset has 1,706 exact matches and 111 whitespace matches. The 425 audit rows include 171 references with empty evidence lists, 194 figure or table items, 55 heading-only items, and 5 ambiguous items. There were zero blank evidence items and zero otherwise unmatched items. The list count is per reference. The remaining counts are per evidence item.

### Walk through one question

1. Open `benchmark.py` and find `prepare_paper`, `map_evidence`, and `inspect_question`. Follow an evidence string from its reference to the paragraph ID, then back to the original section.
2. Open `data/benchmark/manifest.json` and search for `1707.06806` to see the development paper and its question IDs.
3. Run `benchmark.py inspect` with the project interpreter. The question asks which pretrained word vectors the authors used. One reference points to **Text Representation** and the other points to **Embeddings**. Both identify GloVe, and the second gives the pretraining corpora.
4. Open `the local project log` for the checks and actual run counts.

For a small experiment, inspect another question from the same paper. Its reference is marked unanswerable and has an empty evidence list. If a search returns only the paragraph in **Embeddings** for the default question, which human reference's passage did it recover?

```zsh
./.venv/bin/python benchmark.py inspect --question-id 252a645af9876241fb166e5822992ce17fec6eb6
```

## Step 3 · Score saved predictions

Run the evaluator from the VS Code terminal. Start with the GloVe question from Step 2. The question and human references are real QASPER records. The saved ranking and answer in `examples/` are handmade for practice.

```zsh
./.venv/bin/python evaluate.py score examples/qasper_dev_teaching_prediction.jsonl \
  --question-id ed67359889cf61fa11ee291d6c378cccf83d599d
```

The result is a JSON report with a summary and per-question rows. The top three results recover the complete **Embeddings** alternative at rank 2, so Recall@3 is `1.0` and MRR@3 is `0.5` for this single question. The answer matches an extractive reference after normalization, giving exact match and token F1 of `1.0`.

### Prediction format

Save one JSON object per question in a UTF-8 JSONL file. Use the frozen `question_id`. In `retrieved`, list chunks in rank order. Each chunk has a `spans` list mapping it to source paragraphs in that question's paper. For a whole paragraph, supply only `paragraph_id`. For a partial paragraph, also supply `start` and `end` as zero-based Python string offsets into the original paragraph. A span contains `start` and ends just before `end`. A chunk can contain spans from several paragraphs.

Use `answer` for a text string or a list of answer spans. Set `abstained` to `true` for a deliberate refusal to answer. A missing or null `retrieved` means retrieval is unavailable, and `[]` means the retriever ran and returned nothing. A missing or null `answer` with `abstained` absent or false means an answer is unavailable. Extra fields can record provenance. Duplicate questions, out-of-scope predictions, incorrect paragraph IDs and invalid offsets raise errors.

`score` evaluates the full development split by default. Use `--question-id` for a one-question check or `--split held_out` when scoring a held-out prediction file. For full-split scoring, missing prediction rows remain in eligible denominators and receive zero. Each summary slice reports the eligible question count, the number of those questions with predictions for that stage, and their ratio. Answer coverage includes explicit abstentions. Metrics are `null` where their denominator is zero.

### Retrieval and answer rules

- **Recall@k.** Use the first `k` ranked chunks (`k=3` by default). An evidence unit is one unique nonblank paragraph with a QASPER `exact` or `whitespace` mapping. Within each answerable reference, divide recovered units by eligible units. Use the highest fraction across the nonempty human evidence sets, with ties resolved by reference order. For instance, if the human sets are `{p2, p3}` and `{p4}`, recovering only `p4` gives recall `1/1`. If a reference also marks a figure, a heading, or ambiguous text, that item stays in the Step 2 audit and does not enter its paragraph denominator.
- **Coverage and MRR@k.** A gold paragraph counts once the union of retrieved spans covers every non-whitespace character in its source text. Partial coverage alone earns zero. Overlap and duplicates earn no additional credit. The reciprocal rank is `1/r` at the first rank `r` that completes any gold paragraph from an eligible reference, possibly using earlier chunks. A miss within `k` gives zero. Recall and reciprocal rank are averaged across questions with at least one eligible evidence set. Questions with no usable gold are counted separately.
- **Extractive answers.** Apply Unicode NFKC, case-fold, replace Unicode punctuation with spaces, split on whitespace, and remove `a`, `an` and `the`. Join multiple spans in their listed order before normalization. Exact match compares the resulting token sequences. Token F1 uses multiset overlap, `2 × shared tokens / (prediction tokens + reference tokens)`, and ignores order. For each metric, take the best score over nonempty normalized extractive references for that question.
- **Other answers.** Yes/no accuracy requires a normalized `yes` or `no` matching a reference. Either qualifies if annotators gave both labels, and the report counts those disagreements. Free-form answers have coverage counts only. Unanswerable accuracy measures explicit abstention on questions where every reference is unanswerable. Mixed answerability is counted separately. The extractive, yes/no and free-form slices can overlap when human references use different types.
- **Faithfulness.** Each question row has a `faithfulness` field, set to `null` in Step 3. It is reserved for judging whether the retrieved text supports the generated answer's claims in Step 6.

### Score one by hand

1. Open `examples/teaching_evaluation.json`. Rank 1 is a distractor. Ranks 2 and 3 together cover `p2`, one of the two paragraphs in the first reference. The alternative reference needs `p4`, which was missed. Recall@3 is `1/2` and the first complete supporting paragraph arrives at rank 3, so reciprocal rank is `1/3`.
2. The saved answer is `F1`, while the reference normalizes to `span level f1`. One of the reference's three tokens matched the prediction's one token. Exact match is `0` and token F1 is `2/(1+3) = 0.5`.
3. Open `evaluate.py` at `score_retrieval`, then `score_answers` and `summarize`. Run the commands below to compare the printed values with the hand calculation and check the rules in `tests/test_evaluate.py`.
4. Open `the local project log` to see the runs and their results.

Install pytest once when setting up the checks in a fresh environment. The evaluator itself uses only the Python standard library. [pytest 9.2.0 on PyPI](https://pypi.org/project/pytest/9.2.0/)

```zsh
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python evaluate.py demo
./.venv/bin/python -m pytest -q
```

Try `./.venv/bin/python evaluate.py demo --k 2`. What coverage is still missing at rank 2, and what happens to the reciprocal rank?

## Step 4 · Run the local BM25 baseline

The baseline searches the question's own paper body. It cuts consecutive 160-word windows with zero overlap, uses BM25 (`k1=1.5`, `b=0.75`) to select three chunks, and asks the confirmed local `qwen2.5:3b` model for a short answer and citations. The window size, BM25 settings, and three-chunk limit are starting choices for the baseline. The paper title is used in the trace, and the prompt contains the question and retrieved chunks with IDs.

### Check Ollama in the VS Code terminal

This workspace has the Ollama v0.40.21 macOS app bundle in `.tools/`. The command below adds its bundled CLI to the current terminal's path. If you're setting up a fresh machine with Ollama already on your path, begin with the service check. [Ollama macOS setup](https://docs.ollama.com/macos)

```zsh
export PATH="$PWD/.tools/Ollama.app/Contents/Resources:$PATH"
curl -fsS http://127.0.0.1:11434/api/version
```

If no service is listening, launch the Ollama app or run the following in a terminal tab and keep that tab open. This command binds Ollama to this Mac's loopback address and allows one inference at a time.

```zsh
export PATH="$PWD/.tools/Ollama.app/Contents/Resources:$PATH"
OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NUM_PARALLEL=1 OLLAMA_NO_CLOUD=1 ollama serve
```

In another integrated terminal, check `ollama list`. If the model is missing, check disk space and download it once. The cache is normally in `~/.ollama/models`. The model is about 1.9 GB, and the verified short ID for this run is `357c53fb659c`. [Ollama model listing](https://ollama.com/library/qwen2.5:3b)

```zsh
export PATH="$PWD/.tools/Ollama.app/Contents/Resources:$PATH"
ollama list
# Run the next two commands only when qwen2.5:3b is missing.
df -h .
ollama pull qwen2.5:3b
```

The Python check below sends one short HTTP request with streaming disabled. `127.0.0.1` routes the request back to your own Mac. The process listening on port `11434` runs the locally stored model and returns one JSON response. With the model cached, the check and baseline run offline. [Ollama chat API](https://docs.ollama.com/api/chat)

```zsh
./.venv/bin/python baseline.py check
```

### Run and inspect the walkthrough

```zsh
./.venv/bin/python baseline.py demo
```

1. Open `retrieval.py` and follow `fixed_chunks` and `rank_bm25`. Chunk `1707.06806:c0013` spans the end of **Baselines**, the full **Embeddings** paragraph, and the start of **Results**. It ranks first for the question about pretrained word vectors.
2. Open `baseline.py` at `build_request`, then `ollama_client.py` at `chat`. Follow what the model sees and what the response reports. The local run answered `GloVe word vectors` and cited `1707.06806:c0013`.
3. Open the saved `traces/<question_id>.json`. Compare the ranked spans with `gold_references` and `scores`. The full **Embeddings** paragraph satisfies one human evidence set, so Recall@3 and reciprocal rank are both `1.0`. The short answer omitted `pre-trained`, giving extractive exact match `0` and F1 `0.75`. References are read only after generation, and citation validation checks that the IDs were supplied. Faithfulness stays `null`.
4. Open `the local project log` for the measured timings, checks, and captured output locations.

### Run the development pilot

The pilot chooses the first question from each of ten distinct development papers in frozen order, skipping the walkthrough paper. The ten calls run sequentially. To measure a cold call followed by warm calls, unload the walkthrough model first. This releases it from memory and preserves the cached weights.

```zsh
export PATH="$PWD/.tools/Ollama.app/Contents/Resources:$PATH"
ollama stop qwen2.5:3b
./.venv/bin/python baseline.py pilot
```

Each run prints its folder under `runs/step4/`. The `predictions.jsonl` file works with the Step 3 format. Each trace contains the request, ranked text with source offsets, model reply, citations, scores, and any error. `summary.json` records the attempted question count, failures, and cold and warm timing groups. Each trace stores Ollama's input and output token counts, prompt and output lengths in characters, load time, prompt processing time, generation time, and Python wall time. An `answer_format` error means the model replied and its response failed validation. An `ollama` error records the service or model problem. If retrieval succeeded, those ranks still receive retrieval scores.

For a quick experiment, run the baseline on the other Step 2 question from the GloVe paper and compare its trace with the walkthrough. Why can the walkthrough recover all gold paragraphs for one reference and still score zero on exact match?

```zsh
./.venv/bin/python baseline.py demo --question-id 252a645af9876241fb166e5822992ce17fec6eb6
```

## Step 5 · Compare retrieval methods

Run this from the VS Code terminal in the project folder. The two MiniLM snapshots are already cached here. The comparison runs on the CPU and works offline with Ollama stopped.

```zsh
./.venv/bin/python compare.py show --k 1
```

The command prints two columns for the same development question. Each rank shows the chunk ID, score, section headings, original paragraph IDs, character offsets and passage text. The last lines show Recall@k and reciprocal rank (RR) for that question. The program verifies each displayed passage against its source text. Both rankings are complete before it opens the references for scoring.

### Walk through the GloVe question

1. In `compare.py`, follow `compare` from the question ID to the paper. The default settings use the same 160-word windows and change the search method.
2. In `retrieval.py`, follow `retrieve` to the ranking functions. BM25 places `c0013` first, including all of the **Embeddings** paragraph `1707.06806:s012:p001`. MiniLM-L6 puts `c0007` first. It includes the answer words but only characters `[263:419]` of the **Text Representation** paragraph. Under Step 3's full-paragraph rule, BM25 gets Recall@1 of 1 and L6 gets 0.
3. Try the same command with `--k 2`. L6 finds `c0013` at rank 2, so its recall rises to 1 and its reciprocal rank is 1/2. Why does finding the answer phrase at rank 1 still leave part of the human evidence uncovered?
4. In `embeddings.py`, inspect `cached_vectors`. L6 and L12 both produce 384 values per vector, so the cache key includes the exact model name and revision. Open `tests/test_retrieval.py` for the checks and `the local project log` for the results.

### Choose a comparison

Each side takes a chunker followed by a search method. Use `--model l6` or `--model l12` for both search columns and `--right-model` to override one. The default cutoff is 3. Use `--size` to change the word limit or `--question-id` to choose another frozen development question.

```zsh
# Change only the search encoder.
./.venv/bin/python compare.py show --left fixed dense --right fixed dense --right-model l12 --k 1
# Change only the chunk boundaries.
./.venv/bin/python compare.py show --left section dense --right semantic dense
# Inspect how rank fusion changes the results.
./.venv/bin/python compare.py show --left fixed dense --right fixed hybrid
```

| Choice | Rule |
| --- | --- |
| `fixed` | Walk the whole paper body in nonoverlapping word windows, allowing a window to cross headings. |
| `section` | Restart the window at each source section ID, including untitled sections. |
| `semantic` | Use MiniLM-L6 to compare adjacent sentences. Start a group below cosine 0.35 or before the next sentence would cross the word limit. |
| `bm25` | Use the Step 4 keyword score within this paper. |
| `dense` | Rank by NumPy dot products between normalized question and chunk vectors, which gives cosine similarity. |
| `hybrid` | Add `1/(60 + BM25 rank)` and `1/(60 + dense rank)` for each chunk, then take the best k. Both lists use ranks starting at 1. |

The semantic splitter uses a punctuation and paragraph-end heuristic. Abbreviations can cause extra boundaries. Overlong sentences are divided at the word limit. The boundary encoder stays on L6 for both search models. For text over the encoder's subword limit, the code averages normalized subwindow vectors and normalizes the result again. The 0.35 threshold and fusion constant of 60 are starting settings for development.

### Set up a fresh environment

Check free space before downloading. The L6 and L12 weight files are about 91 MB and 133 MB, respectively. Python packages, particularly PyTorch, need additional space. Setup reuses pinned snapshots from the Hugging Face cache. [MiniLM-L6 files](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/main) · [MiniLM-L12 files](https://huggingface.co/sentence-transformers/all-MiniLM-L12-v2/tree/main)

```zsh
df -h .
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python compare.py setup
./.venv/bin/python -m pytest -q
```

Reusable sentence and chunk matrices live under `~/Library/Caches/rio-scientific-qa/vectors/`. The key includes the frozen papers checksum, paper ID, chunking settings, vector role, ordered input text, model revision and encoding details. The question and cutoff can change while reusing the same passage vectors. Each search still embeds its own question. Run `compare.py show --help` with the project interpreter for all options.

## Step 6 · Independent evidence review

### Label the answers

From the project folder in the VS Code terminal, run

```zsh
open -a "Microsoft Excel" outputs/rio-review-v1/faithfulness_review.xlsx
```

1. Save a copy with your initials. Read **Rubric** first. It contains the rules and four handmade examples from `faithfulness_rubric.json`.
2. Go to **Review**. For each case, read the question and answer. Break the answer into claims and look for evidence in the three passages. Choose **Supported**, **Partial**, **Unsupported** or **Abstained** in **Your label**. You may add a note identifying a decisive phrase or missing fact. Leave the source text and IDs intact.
3. Work independently using the workbook alone. Each reviewer should save a separate copy before discussing results. Return the completed workbook or give its local path. The counter should show 24 of 24 labels entered.

**Practice.** Suppose the passage says “Training lasted five epochs.” The answer “Five epochs with 92% accuracy” makes two claims. The duration has evidence. The score has none. This is **Partial**. Try removing the accuracy claim and check how your label changes.

**Viva question.** If the full paper confirms that Adam was the optimizer and the retrieved text only mentions batch size, how would you explain the difference between correctness and faithfulness?

### How the sample works

Read `faithfulness.py` after labeling. It uses a fixed ordering from SHA-256 of `rio-review-v1|purpose|identifier` with separate purposes for paper, question, draw and display. Exclude the Step 4 demo and ten pilot papers. Pick the first 36 remaining development papers by this order, one question per paper, and cycle through BM25, dense and hybrid retrieval. Each method receives 12 distinct papers. Use three fixed 160-word windows per question, MiniLM L6 for dense and hybrid, and the unchanged Step 4 Qwen prompt and settings. The final window of a paper can be shorter.

Use valid answers with three passages. Within each method, aim for six substantive answers and two abstentions using the generator flag. Fill shortages from the other group. Reserve one answer and one abstention for calibration when two or more refusals are selected. Otherwise reserve two answers. Use the remaining six cases per method for validation. Shuffle display order independently and assign opaque IDs. No reference answers, judgments, retrieval scores or method names enter the workbook. Paper sets are disjoint. This small, deliberately stratified development sample is for judge validation. Its rates do not estimate full benchmark performance or compare methods on matched questions.

The following maintainer commands resume answer generation and reproduce the blinded JSON. They require the Step 4 server and cached Step 5 models for generation. They leave the workbook untouched.

```zsh
./.venv/bin/python faithfulness.py generate
./.venv/bin/python faithfulness.py sample
./.venv/bin/python -m pytest -q
```

Keep the local traces and mapping in `runs/step6/private/` away from reviewers. The workbook builder reads only `runs/step6/cases.json` and the rubric. The mapping records every candidate file checksum. Sampling refuses to replace a changed draw.

### Reproduce the human–judge comparison

Run `./.venv/bin/python judge.py report` from the project folder to rebuild the metrics offline. The report checks the workbook, original traces, frozen prompt and saved calls. It never sends a new model request. Read `review_labels.py` for the Excel import, `judge.py` for the prompt and phase checks, then `agreement.py` for the denominators.

The original run used these commands in order, with prompt revision limited to calibration. Calibration closes after the freeze. The raw requests, responses, timings, `frozen.json` and `summary.json` live under `runs/step6/private/judge/`.

```zsh
./.venv/bin/python review_labels.py
./.venv/bin/python judge.py calibrate
./.venv/bin/python judge.py freeze
./.venv/bin/python judge.py validate
./.venv/bin/python judge.py report
./.venv/bin/python -m pytest -q
```

**Protocol.** During calibration the program checks every text field and fingerprints all labels, but displays and compares only the six calibration labels. Qwen receives the same rubric v1.0 as the human and a fresh question, passages and answer for each judgment. It never receives labels, reference answers, method names, the generator's refusal flag or prior conversations.

**Calibration.** The first prompt requested an explanation and a label. The third response was truncated. Two label-only variants each matched 1 of 6, including a version with the rules repeated after the passages. Asking first whether the answer was a refusal and then how many claims had support matched 4 of 6. We froze this version. The rubric stayed unchanged. Three Supported and three Abstained calibration labels left Partial and Unsupported untested during tuning.

**Frozen judge.** Qwen2.5 3B Q4_K_M in Ollama uses temperature 0, seed 42, a 4,096-token context and a 48-token output limit. The judge's refusal decision maps to Abstained. For factual answers, all, some and none map to Supported, Partial and Unsupported. The generator and judge use identical weights and may repeat the same mistakes. The structured output contains no explanation. Disagreement analysis comes from manually reading the passages.

**Interpretation.** Read each human label's row to see where the judge placed those cases. Agreement is the diagonal count divided by all validation cases. Cohen's kappa corrects for agreement expected from the two label distributions. It is undefined when chance agreement is one. The answer-only comparison uses the original generator flag, so the judge cannot remove its own errors by predicting refusal. A system that always abstains has zero answer coverage and undefined agreement on substantive answers.

### Step 6 retest

Read [the paired retest](STEP6_RETEST.md) alongside the [original validation](STEP6_RESULTS.md). Replay the saved comparison from the project folder without starting Ollama.

```zsh
./.venv/bin/python compare_judges.py --case R20
./.venv/bin/python claim_checks.py --offline
./.venv/bin/python -m pytest -q
```

The original execution order was `./.venv/bin/python claim_judge.py` for claim extraction, `./.venv/bin/python verify_claims.py` for individual evidence checks and `./.venv/bin/python claim_checks.py` for separate handmade checks. These commands require the same local Ollama runtime and reuse saved requests. The original judge and workbook stay intact. Under `runs/step6/private/claim_judge/`, open the specification directory and then `review/individual/comparison.json` for final paired metrics and `review/individual/results.json` for verbatim evidence. Parent directories retain experimental grouped decisions.

## Step 7 · Controlled comparison

**Current scope approved on 21 December 2026.** The [retrieval comparison](runs/step7/held-1b8aebae693a/RETRIEVAL.md) is complete for 125 held-out papers and 438 questions. The [answer and faithfulness pilot](runs/step7/held-1b8aebae693a/interim/first-25-papers/PREVIEW.md) covers the first 25 of those papers in frozen order, 72 questions across eight settings. The pilot size was chosen during execution to reduce runtime. The full worker is stopped and the PAUSE marker is present. No full answer run is required to inspect the pilot.

Run `./.venv/bin/python interim.py --papers 25` to replay all 576 pilot rows offline and rebuild the paired report. For subsequent analysis, use `retrieval.json` for the full retrieval cohort and `interim/first-25-papers/summary.json` for the pilot membership, failures, timings, denominators and intervals. The absence of a full-run completion marker is intentional. Never treat the remaining 366 questions as failed answers. All 80 pilot yes/no rows were abstentions. Of 231 successfully judged substantive responses, 230 were marked Supported. This limited variation makes faithfulness a weak discriminator here.

Start with [the experiment table](STEP7_PROTOCOL.md), then open `experiment.py` for the request inventory, `benchmark_run.py` for generation and scoring, and `paired.py` for comparisons. You can check saved progress and replay the separate development example from the project folder without accessing Ollama.

```zsh
./.venv/bin/python paired.py status
./.venv/bin/python pilot7.py --offline
./.venv/bin/python -m pytest -q
```

**Walkthrough.** For the question “Which pretrained word vectors did they use?”, the baseline and dense settings both use 160-word fixed chunks, k = 3, the same message budget, identical generator settings and the same judge. Only search changes. BM25 puts chunk c0013 first, so reciprocal rank is 1. L6 cosine search puts c0007 first and c0013 second, so reciprocal rank is 1/2. Both retrieve the complete gold evidence by rank three. Both answer “GloVe word vectors” and the judge labels both Supported. Their pilot rows are in `runs/step7/pilot-1b8aebae693a/` and are excluded from the benchmark.

**Try it.** Open `runs/step7/held-1b8aebae693a/demo.json`. Compare `baseline` and `five` under `requests`. Count the entries in `ranked` and `shown` and check their request IDs. Why can retrieval recall improve while the generated answer stays identical?

### Reading the outputs

The run directory is `runs/step7/held-1b8aebae693a/`. The [retrieval report](runs/step7/held-1b8aebae693a/RETRIEVAL.md) covers the complete frozen inventory and can be rebuilt with `./.venv/bin/python retrieval_audit.py`. Only after all rows have replayed successfully does the worker write `summary.json`, `RESULTS.md` and the completion marker `complete.json`. Use `./.venv/bin/python paired.py report` to repeat that offline check on a finished run.

Follow a row in `rows/<setting>/<question_id>.json` to `plans/<question_id>.json` for original ranks, retained passages and offsets. Its `calls` list points to `calls/<stage>/<hash>.json` for the exact requests, responses and timings. Join by question ID to the frozen references. No evidence or reference answers enter generation other than the retrieved passages. The paired result for each metric includes the two means restricted to the same eligible IDs. Free-form answers count toward coverage only.

## Step 8 · Analysis and dashboard

[Read the 7B pilot findings](STEP8_7B_RESULTS.md) or open [the local dashboard](http://127.0.0.1:8501). Run these commands in the project folder in VS Code. The first command is only needed when installing the dashboard. Its requirements are separate so the frozen experiment's dependency file stays unchanged.

```zsh
./.venv/bin/python -m pip install -r requirements-dashboard.txt
./.venv/bin/python -m streamlit run dashboard.py --server.port 8501
```

Alternatively select **Tasks → Run Task → Rio: Open dashboard** from the VS Code command palette. Open the local link above. Stop the server with Control+C in its terminal. This local, light-themed app reads saved files without starting Ollama or the experiment.

### Qwen2.5 7B pilot · Steps 8A and 8B

The dashboard opens on 17 methods evaluated on the same 72 questions. **Overview** ranks methods and exports CSV files. **Compare** shows the 16 planned method comparisons plus the original-prompt 3B versus 7B control. **Inspect** links answers, claims, passages and human references. **Errors** filters rejected trials without changing their scores. No new human validation was performed.

Run `./.venv/bin/python pilot_7b.py` for an offline replay and rebuild. The local source is `runs/step7/qwen7b-87fdad1080acab/`. It contains the protocol, training and progress JSON files plus paper 001–025 plans, calls and rows from the Drive checkpoint. Keep this snapshot separate from future batches. Replay also needs the original pilot below and the frozen benchmark. The derived files live in `interim/first-25-papers/`. See `pilot_ui.py` for the new views. Run `./.venv/bin/python -m pytest -q` for the full suite.

### 3B archive

Select **3B archive** to open the [original findings](STEP8_RESULTS.md) and views.

1. **Overview** loads `held-1b8aebae693a`. Switch between evidence found, evidence shown, answer quality and faithfulness. Full retrieval covers 125 papers and 438 questions, with 389 eligible. Only the 25-paper pilot has generated answers. The dashboard checks the saved pilot digest before displaying its 576 rows.
2. **Compare methods** starts with BM25 at five passages and Dense L12. Choose any two methods. Each metric reports its own sample size. Under **Behind the scores**, select the finance question and open **Inspect method A**.
3. **Inspect a question** shows the exact prompt passages beside human evidence. On narrow screens scroll down to the annotations. Turn on **Show full ranking before clipping** to see where the word2vec paragraph went. Turn it off and choose Hybrid. Read the descriptions of BLSTM and word2vec in the first two passages. Why can the judge say Supported when token F1 is zero?

For the code, read `dashboard_data.py` (load and join), `dashboard.py` (views), then `dashboard.css` (layout). Run `./.venv/bin/python -m pytest -q tests/test_dashboard.py` to check the dashboard. The saved run requires `retrieval.json`, `interim/first-25-papers/summary.json`, the matching rows and plans under `runs/step7/held-1b8aebae693a/`, and the benchmark questions and references under `data/benchmark/`. The optional Step 6 comparison supplies the human agreement panel. Missing files display restoration guidance. Keep Step 8b paused.

## Step 8b · Optional evaluation of the remaining 100 papers

**Paused indefinitely. Start only on an explicit request for Step 8b.** Requests for Step 8, Step 9 or general continuation leave the benchmark paused. The dashboard and release can both proceed without Step 8b.

Step 8b would extend answer generation, scoring and faithfulness checks to the remaining 366 questions across eight settings (2,928 additional rows). Reuse the existing rankings and 576 completed pilot rows. Keep the original pilot report separate.

### Running and resuming Step 8b

Preparation uses `./.venv/bin/python experiment.py` to verify files and build the retrieval index. Then `./.venv/bin/python pilot7.py` runs the development pilot. A completed preparation is reusable. The runtime estimate uses 3,101 distinct prompts after 403 duplicate rows were removed. Development answering averaged 5.035 s. Of 36 candidates, 13 received substantive answers with an average 10.523 s across all claim judge calls per answer. The calculation 3,101 × (5.035 + 13/36 × 10.523) / 3,600 gives about 7.61 hours. About 416 MiB was budgeted including plans, calls, rows, summaries and vectors. Reuse the existing local model files.

To pause the worker cleanly, run `touch runs/step7/held-1b8aebae693a/PAUSE`. It checks this marker between rows. Once paused, rename the marker to `PAUSE.previous` in Finder. To continue after a pause, logout or service interruption, ensure the Step 4 server is available and run the following command once from VS Code.

```zsh
./.venv/bin/python benchmark_run.py
```

The worker holds an exclusive lock. A second worker cannot run at the same time. Each group of five questions is logged and every row is saved atomically. The worker skips completed rows and reuses exact requests interrupted after a reply was saved. A failed answer or judgment stays in its row. The job stops on a service outage, changed frozen inputs or less than 1 GiB of free space. If it stops, inspect `worker.err` and `service-errors.jsonl` in the run folder before resuming.
