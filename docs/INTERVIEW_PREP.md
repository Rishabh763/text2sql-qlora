# text2sql-qlora: Interview Prep

Dec 1, 2026 · Markdown copy of the [shared doc](https://claude.ai/artifact/HNiHM37fN6kHRmefQi2YdS)

## 1. The pitch

**Fine-tuned numbers are in (Dec 2, 2026).** Zero-shot, few-shot, QLoRA, self-correction and self-consistency are all filled from `metrics.json` and `test_suite.txt`; McNemar tests, confidence intervals and demo latency are computed. Values still marked **\[TBD\]** wait on GPU runs in `notebooks/04_rank_ablation.ipynb` (rank ablation, baseline test-suite, zero-shot McNemar and error breakdown) (training facts are now filled from `train_summary.json`). The 32-example zero-shot smoke test (68.75%) is a pipeline check, not a result: never quote it.

**30-second version.** I fine-tuned a small code model, Qwen2.5-Coder-1.5B-Instruct, to turn English questions into SQLite queries, using 4-bit QLoRA on a free T4. I trained on Spider and tested on Spider dev, whose databases never appear in training. I scored it by running the SQL and comparing result rows, not strings. Zero-shot scores **63.06%** execution accuracy, the fine-tuned adapter **70.31%** (73.79% with 5-sample self-consistency, 72.0% on the stricter test-suite metric), while training only 1.18% of the parameters. Three-shot prompting does not help: 60.83%. I then served it on CPU as a 4-bit GGUF behind a five-layer SQL safety guard, as a FastAPI service, plus a free public demo that runs the same GGUF entirely in the browser (llama.cpp compiled to WebAssembly) where you upload your own SQLite file or CSVs.

**2-minute version, in four beats.**

1. **Problem.** Small models write fluent SQL but pick the wrong table, join or literal when the schema is new. Spider tests exactly that, because its dev databases are unseen in training. The question: how much does a cheap adapter close the gap?
2. **Method.** The schema goes into every prompt as real `CREATE TABLE` DDL plus 3 sample rows, trimmed to a 1,400-token budget. Training uses QLoRA (NF4 base, LoRA r=16, alpha=32 on all 7 linear projections), loss on SQL tokens only, 2 epochs, and keeps the best epoch by validation loss on databases held out by `db_id`.
3. **Evaluation.** Execution accuracy on all 1,034 dev questions, broken down by the official Spider hardness levels, plus the official test-suite metric for final numbers. Baselines: zero-shot and 3-shot on the same 4-bit base, same greedy decoding, so differences come from training alone. An AST-based error taxonomy says *why* misses happen.
4. **Engineering.** Every query runs in a separate process with a 5-second kill, read-only, under a SQLite authorizer. About 105 CPU tests run in CI, including a check that LoRA parameter counts match PEFT exactly and that the untrained adapter leaves logits bit-identical.

**The headline line to memorize:** "Execution accuracy went from **63.06%** to **70.31%** on unseen databases, training **1.18%** of the parameters on a free GPU."

| Placeholder | Meaning | Source file |
| --- | --- | --- |
| A | Zero-shot EX, all 1,034 dev: 63.06 (done) | `outputs/eval/zero-shot/metrics.json` |
| B | Fine-tuned EX, all 1,034 dev: 70.31 (done; test-suite 68.3) | `outputs/eval/finetuned/metrics.json` |
| C | Trainable %: 1.18 for the 1.5B run | `train_summary.json` (1.18% for 1.5B, 1.75% for 0.5B at r=16) |

## 2. Architecture and pipeline

The pipeline has four stages, and one artifact, the LoRA adapter, connects training to both evaluation and serving.

```mermaid
flowchart LR
  subgraph Data[Data, CPU]
    A[Spider 1.0<br/>166 SQLite DBs] --> B[Group split<br/>val held out by db] --> C[Schema text<br/>DDL + 3 rows] --> D[Chat prompt<br/>1,400-token budget]
  end
  subgraph Train[Train, T4 GPU]
    E[Label masking<br/>loss on SQL only] --> F[QLoRA SFT<br/>NF4 base, r=16] --> G[LoRA adapter<br/>best epoch by val]
  end
  subgraph Eval[Evaluate, T4 GPU]
    H[Generate<br/>greedy, 4-bit base] --> I[Sandbox execute<br/>own process, 5 s] --> J[Compare rows] --> K[Report<br/>hardness, taxonomy]
  end
  subgraph Serve[Serve, CPU]
    L[Merge + GGUF<br/>Q4_K_M] --> M[Upload DB] --> N[Generate + guard] --> O[Read-only run<br/>FastAPI / Gradio]
  end
  D --> E
  G --> H
  G --> L
```

The same prompt builder feeds training, evaluation and serving, so the model always sees identical prompt text.

**Stage by stage, with the file that does it.**

1. **Load Spider** (`data/spider.py`). Questions come from the Hub dataset `xlangai/spider`; the SQLite files, `train_others` (1,659 rows) and the official parsed SQL come from the official release, because the Hub copy lacks them. A missing database raises an error instead of silently shrinking the data.
2. **Split by database** (`group_split`). About 5% of train is held out as validation **by `db_id`**, seed 42: 8,230 train rows over 135 DBs, 429 val rows over 11 DBs. Dev (1,034 rows, 20 DBs) is the test set and is never trained on.
3. **Serialize the schema** (`data/schema.py`). `CREATE TABLE` statements straight from `sqlite_master` (so PRIMARY and FOREIGN KEY clauses survive), plus 3 sample rows per table inside SQL comments. Over 1,400 tokens, it shrinks in steps: fewer rows, shorter values, no rows, shorter DDL literals. The DDL itself is never cut.
4. **Build the chat prompt** (`data/prompt.py`). System: "You are a SQLite expert… output exactly one SQLite query and nothing else." User: `### Schema` then `### Question`. Few-shot adds k=3 solved examples from 3 different *training* databases, never the target one.
5. **Tokenize with masking** (`train/masking.py`). Prompt tokens get label −100; the target is the SQL plus `<|im_end|>`. Over-long examples are dropped and counted, never truncated (none are, at 2,048 tokens).
6. **Train** (`train/sft.py`). Unsloth loads the NF4 base and attaches LoRA; TRL's `SFTTrainer` runs 2 epochs, effective batch 16, lr 2e-4 cosine, AdamW 8-bit, fp16 on a T4. A pre-flight check on a real batch fails fast if masking is wrong. The best epoch by validation loss is kept.
7. **Evaluate** (`eval/run_eval.py`). Generate for all 1,034 dev questions, clean the output to one statement (`sqltext.clean_sql`), execute gold and prediction in a sandboxed worker, compare results, write `metrics.json`, `predictions.jsonl`, test-suite files and an error report.
8. **Export** (`scripts/export_gguf.py`). Merge the adapter into the *fp16* base, convert to GGUF with a pinned llama.cpp converter, quantize to Q4\_K\_M.
9. **Serve** (`serve/`). Upload a SQLite file or CSVs, generate with llama.cpp on CPU, pass through the guard, execute read-only, retry once with the error if the SQL fails. FastAPI exposes `/upload`, `/query`, `/health`; Gradio wraps the same service.

## 3. Key design choices and why

Every choice below protects one of two things: a fair comparison between zero-shot and fine-tuned, or a model that runs on free hardware.

| Choice | Why | Alternative rejected |
| --- | --- | --- |
| Qwen2.5-Coder 0.5B / 1.5B Instruct | Code-pretrained, Apache-2.0, fits a T4 in 4-bit, small enough to serve on free CPU | 7B models: no headroom on a T4, too slow on CPU |
| Spider 1.0, test on dev | Dev databases never appear in train, so it measures generalization to new schemas | Random row split: leaks schemas, inflates accuracy |
| Validation split **by `db_id`** | Validation must mimic the test condition (unseen DBs), or early stopping picks an overfit epoch | Random 5% of rows |
| Schema as raw DDL + 3 sample rows | DDL carries types and foreign keys (join hints); sample rows show value formats like `'USA'` vs `'United States'` | Column-name lists (lose keys and values) |
| 1,400-token schema budget, shrink in steps | Keeps every example under 2,048 tokens, so nothing is dropped; never cuts the DDL | Truncation, which can hide a needed table |
| Loss on SQL tokens only | The model should learn to write SQL, not to reproduce schemas; also learns to emit \`< | im\_end |
| Prompt tokenized exactly as at inference | Same chat template, `add_generation_prompt=True`, so train and test token ids match | Hand-built strings that drift |
| QLoRA, r=16, alpha=32, all 7 projections | Attention and MLP both adapted; about 1.2% trainable; alpha/r = 2 | Attention-only LoRA (weaker per published results) |
| `--rank` keeps alpha/r fixed | The 8/16/64 ablation then changes capacity only, not the update size | Fixed alpha (confounds rank with learning rate) |
| Dropout 0, packing off, padding-free off | Packing and padding-free would bypass the masked labels; Unsloth turns them on by default | Library defaults |
| Every baseline on the same NF4 base, greedy, repetition penalty 1.0 | Differences then come from training alone; Qwen's default repetition penalty hurts SQL, which must repeat identifiers | Comparing a 4-bit tuned model to a 16-bit base |
| Execution accuracy, plus test-suite for final numbers | Many SQL strings are correct; executing them is the real test. Test-suite closes the "right rows by luck" hole | Exact string match |
| Few-shot from different training DBs, seeded per question | No leakage from the target DB, deterministic regardless of order | Random global shots |
| Executor in a subprocess with JSON I/O | A runaway query can be killed after 5 s; JSON (not pickle) keeps the parent safe | Running SQLite in-process (cannot interrupt reliably) |
| GGUF Q4\_K\_M on llama.cpp for serving | Free CPU Space, no GPU; merge in fp16 first so quantization starts from clean weights | Serving the bitsandbytes model (needs CUDA) |
| Locked GPU requirements, TRL 1.12 | Reproducible Kaggle runs; TRL 1.15 needs Linux-only Triton, which breaks CPU tests | Floating versions |
| CPU test suite in CI (about 105 tests) | Data, masking, metric, guard and LoRA math are all checked without a GPU | Testing only in notebooks |

## 4. LoRA and QLoRA math

LoRA freezes each weight matrix and learns a low-rank correction; QLoRA additionally stores the frozen weights in 4-bit NF4. Be ready to derive each line below on a whiteboard.

### 4.1 The update

A frozen weight W₀ (d × k) is used as:

```latex
h = W_0 x + \frac{\alpha}{r} B A x, \qquad B \in \mathbb{R}^{d \times r},\; A \in \mathbb{R}^{r \times k},\; r \ll \min(d, k)
```

**Parameter count.** A full update ΔW has d·k entries. B and A together have:

```latex
\underbrace{d \cdot r}_{B} + \underbrace{r \cdot k}_{A} = r(d + k) \;\ll\; dk
```

| Example (r = 16) | d × k | Full dk | LoRA r(d+k) | Ratio |
| --- | --- | --- | --- | --- |
| 0.5B `gate_proj` | 896 × 4,864 | 4,358,144 | 92,160 | 2.1% |
| 1.5B `gate_proj` | 1,536 × 8,960 | 13,762,560 | 167,936 | 1.2% |

**Whole model** (q, k, v, o, gate, up, down in every layer). Qwen uses grouped-query attention, so k and v project to only 2 heads × head dim: 128 wide on 0.5B, 256 on 1.5B.

| Model | Per layer, per unit of r | Layers | Trainable at r=16 | Share of all params |
| --- | --- | --- | --- | --- |
| Qwen2.5-Coder-0.5B | 22,912 | 24 | 8,798,208 | 1.75% |
| Qwen2.5-Coder-1.5B | 41,216 | 28 | 18,464,768 | 1.18% |

The 1.5B rank ablation: r=8 gives 9,232,384 (0.59%), r=64 gives 73,859,072 (4.57%). These are exact; `tests/test_train.py` checks them against PEFT.

### 4.2 Why B starts at zero

A is random (Kaiming-uniform in PEFT) and B = 0, so BA = 0 and the first forward pass equals the pretrained model exactly. A test in the repo checks the logits are bit-identical before and after attaching the adapter.

The gradients explain why one of them must be non-zero. Write G = ∂L/∂h:

```latex
\frac{\partial L}{\partial B} = \frac{\alpha}{r}\, G\, (A x)^{\top}, \qquad \frac{\partial L}{\partial A} = \frac{\alpha}{r}\, B^{\top} G\, x^{\top}
```

- At step 0, B = 0, so A's gradient is zero and only B moves. From step 2, B ≠ 0 and A starts moving too.
- If both were zero, both gradients would stay zero forever: training never starts.
- If both were random, BA ≠ 0 and training would start from a corrupted model.
- Zero-B plus random-A is the only choice that starts at the pretrained model *and* can learn.

### 4.3 The alpha/r scale

The update is multiplied by α/r = 32/16 = 2. Without it, raising r would raise the size of the update at initialization and you would have to retune the learning rate for every rank. Keeping α/r fixed across the 8/16/64 ablation isolates capacity. (rsLoRA argues for α/√r at high ranks; worth naming as an alternative.)

### 4.4 Why low rank is enough

Fine-tuning updates have low "intrinsic dimension": adapting a pretrained model to a narrow task moves weights in a small subspace. Text-to-SQL on known SQL syntax is mostly about format, schema linking and Spider conventions, not new knowledge.

**Zero inference cost.** After training, W = W₀ + (α/r)BA is a plain matrix: `merge_and_unload()` folds it in, and the served model has the base model's exact shape and speed. `export_gguf.py` does exactly this.

### 4.5 QLoRA: NF4, double quantization, memory

- **NF4 (4-bit NormalFloat).** Weights are cut into blocks of 64, each divided by its absolute max so it lies in \[−1, 1\], then rounded to one of 16 levels placed at the quantiles of a standard normal. Trained weights are roughly normal, so each level is used about equally often. That makes NF4 information-theoretically optimal for normal data, unlike evenly spaced INT4 or FP4.
- **Double quantization.** Each block of 64 needs a 32-bit scale: 32/64 = 0.5 extra bits per weight. QLoRA quantizes those scales to 8 bits in blocks of 256, cutting overhead to about 0.127 bits: about **4.13 bits per weight** in total.
- **Compute.** In the forward pass each block is dequantized to fp16 (T4 has no real bf16), multiplied, and the fp16 LoRA path is added. Gradients flow *through* W₀ to earlier layers, but W₀ itself never gets a gradient or optimizer state.
- **Memory, 1.5B.** About 1.1 GB for the base (4-bit linear layers plus the fp16 embedding matrix) instead of 3.1 GB in fp16. That leaves T4 memory (16 GB) for activations, further cut by Unsloth gradient checkpointing.
- **Memory, 0.5B.** By the same arithmetic, roughly 0.45 GB instead of about 1 GB; the large tied embedding (151,936 × 896) is a big share. Treat this figure as approximate.
- **Optimizer.** AdamW 8-bit (bitsandbytes) on the LoRA parameters only. The QLoRA paper also introduced *paged* optimizers that spill to CPU memory on spikes; this repo does not need them at this size.

**Subtle point worth raising yourself:** the adapter is trained against the NF4 base but, for serving, merged into the fp16 base and then re-quantized to Q4\_K\_M. That is a small train/serve mismatch, which is why the README says to evaluate the GGUF separately with `--backend llamacpp` before quoting demo accuracy.

## 5. Evaluation methodology

A prediction counts as correct when running it returns the same rows as running the gold query on the same database; final numbers also use the official test-suite metric across many databases.

### 5.1 Execution accuracy (EX)

1. Run gold and prediction in the sandboxed worker (5 s timeout; gold gets up to 30 s and is cached).
2. If gold fails, the run **stops with an error**: a broken gold query would make EX meaningless.
3. Normalize cells: floats rounded to 4 decimals, NaN to NULL, −0.0 to 0.0. `2.0 == 2`, but text `'2'` never equals number `2`.
4. Compare as an **ordered list** if gold has a top-level `ORDER BY` (found with sqlglot, ignoring subqueries and window clauses), otherwise as a **multiset** (Counter), so duplicate rows count.
5. Column order matters; column names do not.

**Why not exact string match?** `SELECT name FROM singer WHERE age > 30` and `SELECT T1.name FROM singer AS T1 WHERE 30 < T1.age` are the same query. String match punishes valid SQL; execution is what users care about.

### 5.2 Hardness buckets

Spider labels each query easy, medium, hard or extra hard by counting SQL components: joins, WHERE/GROUP BY/ORDER BY/LIMIT, OR and LIKE conditions, nested subqueries, set operations (INTERSECT/EXCEPT/UNION) and aggregations. `eval/hardness.py` is a port of the official function that runs on the official parsed SQL, and it matches the official labels on all 9,693 train and dev questions.

| Level | Dev questions | Typical shape |
| --- | --- | --- |
| Easy | 248 | One table, maybe one condition |
| Medium | 446 | A join or GROUP BY, or several selected columns |
| Hard | 174 | Several components, or one nested query |
| Extra | 166 | Nested queries plus joins, set operations |

The breakdown shows *where* fine-tuning helps. Expect the biggest gains on medium and hard (schema linking and joins), and smaller gains on extra hard, where a 0.5B model runs out of reasoning capacity.

### 5.3 Test-suite accuracy (the number to report)

On one database, a wrong query can return the right rows by luck: for example a missing `WHERE` clause on a table where every row happens to match. The test-suite metric (Zhong et al., 2020) runs both queries on many generated databases with the same schema but different contents, so a lucky match fails. `run_eval` writes `predict.txt` and `gold.txt` in the official format; the evaluator runs with `--etype exec`, without `--plug_value` (this model predicts its own literals) and without `--keep_distinct`.

**Known differences between the two:** the official evaluator also accepts permuted columns, so its numbers can be slightly higher than the in-repo EX on the same database. Expect test-suite accuracy to be a few points *lower* than single-database EX overall.

### 5.4 Fairness controls

- Every mode uses the same NF4 4-bit base model, so the only difference between zero-shot and fine-tuned is the adapter.
- Greedy decoding, repetition penalty 1.0, 256 new tokens, the same 1,400-token schema budget in training and evaluation.
- Few-shot demonstrations come only from *training* databases (after removing the validation DBs), never from the target DB.
- Output cleaning (`clean_sql`) strips code fences, "SQL:" labels and leading prose, and keeps the first statement, identically for every mode. This matters for zero-shot, which tends to add prose.

### 5.5 Error taxonomy

For each miss, `error_taxonomy.py` compares sqlglot syntax trees of gold and prediction and assigns tags. The first matching tag, in this order, is the primary one: `execution_error`, `wrong_table`, `join_error`, `nesting`, `missing_group_by`, `extra_group_by`, `aggregation_error`, `wrong_column`, `value_literal_mismatch`, `order_limit_distinct`, `other`. Tags describe *how a prediction differs from gold*, so a valid but differently written query can be mislabeled; `errors.csv` has a `review` column for a manual check.

## 6. Inference techniques

Greedy decoding is the default everywhere; two optional techniques use the database itself as feedback, and both are measured as separate rows of the results table.

| Technique | How it works in the repo | Cost | What it can fix |
| --- | --- | --- | --- |
| Greedy decoding | Temperature 0, fresh `GenerationConfig`, repetition penalty 1.0, max 256 new tokens | 1 generation | Baseline |
| Output cleaning (`clean_sql`) | Strip code fences, `SQL:`/`Answer:` labels and leading prose with a string- and comment-aware scanner; keep the first statement | Free | Format noise, chatty zero-shot output |
| Self-correction (`--self-correct`) | If the query errors (syntax, runtime, timeout), append it plus the SQLite error (max 500 chars) and ask once for a corrected query, greedy | +1 generation for failures only | Misspelled columns, missing GROUP BY, ambiguous column names. Cannot fix queries that run but are wrong |
| Self-consistency (`--self-consistency N`) | Sample N queries at temperature 0.7, execute each, group by *result* (order-insensitive), majority wins. Failing queries do not vote. Ties fall back to greedy; inside the winning group, greedy is preferred if it agrees | N extra generations + N executions | Unstable answers where most samples agree on the right rows |

**Details worth knowing.**

- **Batched HF generation** sorts prompts by length (less padding) and **left-pads**, because a decoder-only model continues from the last token, and right padding would make it continue from pad tokens.
- **Why a fresh `GenerationConfig`:** Qwen's shipped config adds a repetition penalty and sampling settings. A repetition penalty is harmful for SQL, which must repeat table and column names.
- **Self-consistency votes on result multisets**, so it cannot choose between two different row orders. It also cannot help when the majority is consistently wrong.
- **Serving** uses llama.cpp (`LlamaCppGenerator`) with the GGUF's embedded chat template, one request at a time behind a lock, and always applies one self-correction retry on retryable SQL errors.
- **Order of application in eval:** greedy, then self-consistency (if on), then self-correction on whatever still fails.

## 7. SQL guard and serving safety

Model output is treated as untrusted code: five independent layers each stop a different failure, so one bypass is not enough to do damage.

| Layer | Mechanism | Stops |
| --- | --- | --- |
| 1. Guard (`serve/guard.py`) | Parse with sqlglot (SQLite dialect); exactly one statement; root must be SELECT or a set operation; walk the tree and reject INSERT/UPDATE/DELETE/DROP/CREATE/ALTER/ATTACH/PRAGMA/transactions, `SELECT INTO`, parameters, `load_extension`/`readfile`/`writefile`/`randomblob`/`zeroblob`, `pragma_*` and `dbstat`-style tables. **Executes SQL regenerated from the tree, not the model's text**, with comments dropped | Writes, multi-statement injection, comment tricks, file access |
| 2. Row cap | Adds `LIMIT 500` to the outermost query, or wraps it as `SELECT * FROM (…) LIMIT 500` when the existing limit is too large, negative or computed | Huge result sets |
| 3. Read-only file | SQLite opened with `mode=ro`, `trusted_schema=OFF` | Any write that slips through |
| 4. SQLite authorizer | Callback allows only SELECT, READ, FUNCTION, RECURSIVE actions; denies dangerous functions again | ATTACH, PRAGMA, writes at the engine level |
| 5. Separate process | Worker process per executor, JSON over stdin/stdout, killed and restarted after 5 s; a pool of 2 so one slow query does not block others; 10 MB cell cap | Runaway CTEs, cartesian joins, crashes |

**Uploads** (`serve/db_loader.py`): max 50 MB, checked against the request header before reading; SQLite files must start with the `SQLite format 3` magic bytes; either one `.sqlite`/`.db` or up to 20 CSVs (max 500 columns), with sanitized table and column names; each session gets its own temp folder that is cleaned up. Questions are capped at 1,000 characters, and a schema over twice the token budget is refused.

**Validated:** on all 5,295 distinct Spider gold queries, the guard rejects none and changes no result.

**Honest gaps** (say these before the interviewer does): no authentication, no rate limiting, and no cap on query memory. A reverse proxy belongs in front of the API before real traffic. Results are also JSON-safe: blobs become base64, non-finite floats become null, integers above 2⁵³ become strings for JavaScript clients.

## 8. Results

**Main runs are in.** EX comes from `metrics.json`, test-suite from `test_suite.txt`. Still \[TBD\]: baseline test-suite and rank ablation (both in `notebooks/04_rank_ablation.ipynb`). The 32-example zero-shot smoke test gave 68.75%, but 32 questions is not a sample of Spider dev: the limit flag takes the first 32 dev rows, which likely all come from one easy database, and the 95% confidence interval is roughly ±16 points. Do not quote it.

Model used for these runs: **Qwen2.5-Coder-1.5B-Instruct, NF4 4-bit, full Spider dev (n = 1,034)**

**Execution accuracy on Spider dev (%):**

| System | Easy (248) | Medium (446) | Hard (174) | Extra (166) | All (1,034) | Test-suite |
| --- | --- | --- | --- | --- | --- | --- |
| Zero-shot | 84.27 | 62.11 | 52.87 | 44.58 | **63.06** | \[TBD\] |
| Few-shot (k=3) | 82.26 | 59.64 | 58.05 | 34.94 | **60.83** | \[TBD\] |
| QLoRA (r=16) | 84.68 | 70.18 | 64.37 | 55.42 | **70.31** | 68.3 |
| + self-correction | 85.08 | 70.63 | 64.37 | 55.42 | **70.60** | 68.6 |
| + self-consistency @5 | 85.89 | 74.22 | 70.11 | 58.43 | **73.79** | 72.0 |

**Test-suite by hardness (easy / medium / hard / extra):** QLoRA 84.7 / 72.2 / 55.7 / 46.4; + self-correction 85.1 / 72.6 / 55.7 / 46.4; + SC@5 86.7 / 76.5 / 60.3 / 50.0. Test-suite is about 2 points below single-database EX overall, and the drop is concentrated in hard and extra (−8.7 and −9.0 for QLoRA), where lucky row matches are most common.

**What fine-tuning changed.** +7.25 points overall (63.06 → 70.31). Almost nothing on easy (+0.41, already near ceiling); the gains are medium +8.07, hard +11.50, extra +10.84. Runtime errors fell from 154 to 82 (syntax 0, timeouts 0), and 79 of those 82 are still "no such column", typically selecting a column through the wrong join alias (e.g. `T2.song_name` from `singer_in_concert` instead of `singer`). Self-correction barely helps: it retried all 82 failing queries and fixed only 3 (+0.29), because a 1.5B model that confused the alias usually repeats it. Self-consistency @5 is the best system, +3.48 over greedy QLoRA and +10.73 over zero-shot, cutting runtime errors to 23 by voting on results, but generation took 3,627 s vs 695 s (5.2×).

**What the baselines already show.** Few-shot is 2.2 points *worse* than zero-shot overall: it helps on hard (+5.2) but hurts on extra (−9.6), adds errors (167 runtime + 2 syntax vs 154 runtime + 0 syntax), and makes generation 3.5× slower because three extra schemas go into every prompt. Most errors are "no such column" from mixing up table aliases in joins (T1/T2), which is a schema-linking problem, exactly what fine-tuning should target. That makes a strong argument that in-context examples are not enough and weight updates are needed.

**Rank ablation (1.5B; parameter counts are exact):**

| Rank | Trainable parameters | Best val loss | EX |
| --- | --- | --- | --- |
| 8 | 9,232,384 (0.59%) | \[TBD\] | \[TBD\] |
| 16 | 18,464,768 (1.18%) | 0.2194 (epoch 1) | 70.31 |
| 64 | 73,859,072 (4.57%) | \[TBD\] | \[TBD\] |

**Training facts:** 8,230 train / 429 val examples (none dropped), 1,030 optimizer steps at an effective batch of 16, 145 min on one T4. Val loss 0.2194 after epoch 1 and 0.2674 after epoch 2, while train loss kept falling (0.081 around the end of epoch 1, 0.031 at the end): the second epoch overfits. `load_best_model_at_end` keeps the epoch-1 weights, so the published adapter and every fine-tuned number above are from epoch 1 (step 515). Mean train loss over both epochs 0.087. Execution errors (syntax / runtime / timeout): zero-shot 0 / 154 / 0 \[timeouts to confirm\], few-shot 2 / 167, fine-tuned 0 / 82 / 0, + self-correction 0 / 74 / 0 (retried 82, fixed 3), + SC@5 0 / 23 / 0.

**Error taxonomy, primary tag counts (from `error_summary.md`; zero-shot breakdown \[TBD\]):**

| Category | QLoRA (307 failures) | + self-correction (304) | + SC@5 (271) |
| --- | --- | --- | --- |
| execution_error | 82 (26.7%) | 74 (24.3%) | 23 (8.5%) |
| wrong_table | 64 (20.8%) | 67 (22.0%) | 76 (28.0%) |
| join_error | 44 (14.3%) | 45 (14.8%) | 44 (16.2%) |
| wrong_column | 25 (8.1%) | 26 (8.6%) | 29 (10.7%) |
| order_limit_distinct | 15 (4.9%) | 15 (4.9%) | 16 (5.9%) |
| aggregation_error | 14 (4.6%) | 14 (4.6%) | 16 (5.9%) |
| value_literal_mismatch | 14 (4.6%) | 14 (4.6%) | 15 (5.5%) |
| group_by (missing + extra) | 8 | 8 | 6 |
| nesting | 0 | 0 | 2 |
| other | 41 (13.4%) | 41 (13.5%) | 44 (16.2%) |

Counting any tag rather than the primary one, wrong_column (180) and join_error (142) are the most common features of failed QLoRA queries: the remaining problem is still schema linking.

**How to talk about results once you have them.** Lead with the overall delta (A → B), then the hardness bucket with the biggest gain and *why* (usually schema linking and joins), then the largest remaining error category. If few-shot closes most of the gap, say so: it means much of the gain is format and convention, which is still a useful finding.

## 9. Limitations and future work

The main limitation is that Spider is far cleaner than real enterprise data, so real-world accuracy will be lower than the Spider number.

**Limitations.**

- **Clean benchmark.** Tidy names, small tables, unambiguous questions. No domain knowledge ("active customer"), dirty values or hundreds of tables. BIRD or Spider 2.0 would be harder and more realistic.
- **SQLite only.** No Postgres, BigQuery or Snowflake dialects.
- **Single turn.** Each question stands alone; no follow-ups like "now only for 2023".
- **Wide schemas** lose sample rows to fit 1,400 tokens, which hurts literal matching; very wide schemas cannot fit at all (no schema retrieval).
- **Served model differs from measured model.** GGUF Q4\_K\_M on CPU vs NF4 + adapter on GPU. Evaluate the GGUF separately before quoting demo accuracy.
- **EX has false positives** (fixed by test-suite) and the in-repo EX is strict about column order.
- **Serving** has no auth, rate limiting or memory cap.
- **Single seed.** No variance estimate across training seeds yet.

**Future work, in priority order.**

1. **Schema linking / retrieval:** pick relevant tables and columns before prompting, so wide schemas fit and the model sees less noise.
2. **Harder data:** BIRD (dirty values, evidence hints) and its own test set.
3. **Preference tuning with execution feedback:** DPO or GRPO with "result matches gold" as the reward signal.
4. **Larger base** (Qwen2.5-Coder-7B) with the same pipeline, to separate method gains from model size.
5. **Multiple seeds and confidence intervals**, plus a McNemar test between systems on the same 1,034 questions.
6. **Production hardening:** auth, rate limits, query cost estimation with `EXPLAIN QUERY PLAN`, and a human-in-the-loop review of SQL.

## 10. Question bank with model answers

Answers are written to be said aloud in 30 to 60 seconds. Where a number is still \[TBD\], say the method and promise the number only once you have it.

### A. Project and motivation

**Q1. Walk me through the project.** Use the 2-minute pitch in section 1: problem, method, evaluation, engineering, then the A → B number.

**Q2. Why Text-to-SQL?** It is a task with an objective, automatic check: you can run the query. That makes it ideal for measuring whether fine-tuning really helps, instead of judging fluent text by eye. It is also commercially useful: letting non-technical people query their own data.

**Q3. Why fine-tune a 0.5B/1.5B model instead of prompting GPT-4-class models?** Cost, latency, privacy and control. A small model runs on a free CPU, keeps the user's database local, and has predictable cost. The project asks how far a cheap adapter can push a small model; big hosted models are a different trade-off, not a competitor I am trying to beat.

**Q4. What was the hardest part?** Making the comparison fair and the metric trustworthy, more than the training itself. For example: identical NF4 base and decoding for every mode, the validation split by database, removing Qwen's default repetition penalty, the gold-query-fails-means-stop rule, and porting the official hardness function and verifying it on all 9,693 questions.

**Q5. What would you do differently?** Start with schema retrieval for wide schemas and run multiple seeds from the start, so I could report confidence intervals instead of single numbers.

### B. LoRA and QLoRA

**Q6. Explain LoRA in one minute.** Freeze the pretrained weight W₀ and learn ΔW = BA, where B is d×r and A is r×k with small r. Output is W₀x + (α/r)BAx. You train r(d+k) parameters instead of dk: for a 896×4,864 projection at r=16 that is 92 thousand instead of 4.4 million. After training, BA can be merged into W₀, so inference costs nothing extra.

**Q7. Why initialize B to zero?** So BA = 0 and training starts exactly at the pretrained model; I have a test that checks the logits are bit-identical. A must be random, because ∂L/∂A = (α/r)BᵀGxᵀ: if both were zero, both gradients would be zero forever. On step one only B moves; A starts moving from step two.

**Q8. What does alpha do?** It scales the update by α/r. Fixing α/r (here 2) means changing r changes capacity, not the effective learning rate. My `--rank` flag keeps α/r constant for the ablation for exactly that reason.

**Q9. How do you choose r?** Start at 8 to 16 for a narrow task. I run an ablation at 8, 16 and 64 with α/r fixed and compare validation loss and EX: \[TBD\]. If 64 is not clearly better than 16, the task does not need the capacity.

**Q10. Which modules did you adapt and why all seven?** q, k, v, o in attention and gate, up, down in the MLP. Adapting MLP layers as well as attention generally works better than attention-only, and the cost is still about 1.2% of parameters.

**Q11. What is QLoRA, exactly?** LoRA on top of a base model stored in 4-bit NF4. Three ideas: NF4 data type, double quantization of the scales, and paged optimizers. The base is dequantized block by block to fp16 for each matmul; gradients flow through it to the adapters, but the 4-bit weights never change.

**Q12. What is NF4 and why is it better than INT4?** 16 levels placed at quantiles of a normal distribution, applied after scaling each block of 64 weights by its absolute max. Since trained weights are roughly normal, each level gets used about equally, which minimizes information loss. INT4 spaces levels evenly, wasting levels in the sparse tails.

**Q13. What is double quantization?** Each block of 64 weights has a 32-bit scale, which is 0.5 extra bits per weight. QLoRA quantizes those scales to 8 bits in blocks of 256, bringing overhead to about 0.127 bits, so about 4.13 bits per weight total.

**Q14. How much memory did QLoRA save?** For the 1.5B model the base drops from about 3.1 GB in fp16 to about 1.1 GB. Optimizer state exists only for the roughly 18 million LoRA parameters, in 8-bit AdamW. That is what makes a 16 GB T4 comfortable, with gradient checkpointing for activations.

**Q15. Does quantization hurt accuracy?** Some, which is why every baseline uses the same NF4 base: the comparison isolates the adapter. The adapter can also partly compensate for quantization error, since it is trained against the quantized weights.

**Q16. LoRA vs full fine-tuning?** Full fine-tuning can reach slightly higher accuracy with enough data and compute, but needs memory for all gradients and optimizer states and risks forgetting. LoRA is cheaper, keeps the base intact, and adapters are small files you can swap per task.

**Q17. Name other PEFT methods.** Prefix and prompt tuning (learned virtual tokens), adapters (small bottleneck layers, add latency), IA³ (learned scaling vectors), DoRA (separates magnitude and direction), rsLoRA (α/√r scaling).

### C. Data and training

**Q18. How do you represent the schema?** Real `CREATE TABLE` DDL from `sqlite_master`, so types and foreign keys survive, plus 3 sample rows per table in SQL comments. Foreign keys hint at joins; sample rows show value formats. Over 1,400 tokens it shrinks rows and values first and never cuts the DDL.

**Q19. Why mask the prompt from the loss?** Prompt tokens are mostly schema text the model only needs to read. Training on them wastes capacity and can teach the model to copy schemas. With labels of −100 on the prompt, the loss is only on SQL plus the end-of-turn token, which also teaches the model to stop.

**Q20. How do you know masking is right?** Unit tests on the tokenizer, plus a pre-flight check on a real training batch that fails if any prompt token is supervised, if any row has no supervised tokens, or if labels do not match input ids.

**Q21. Why disable packing?** Packing concatenates examples into one sequence; with recent Unsloth defaults packing and padding-free batching would bypass my pre-computed masked labels and change the effective batch. Correctness first.

**Q22. Why split validation by database?** The test condition is unseen databases. A random split would put questions about the same database in train and val, so validation loss would look better than test reality and early stopping would choose an overfit epoch.

**Q23. Hyperparameters?** 2 epochs, effective batch 16 (4 × 4 accumulation), lr 2e-4 with cosine schedule and 3% warmup, weight decay 0.01, AdamW 8-bit, fp16 on T4, max sequence 2,048, best epoch by validation loss. 2e-4 is the standard LoRA learning rate, about 10× higher than full fine-tuning, because only a small adapter moves.

**Q24. How long did training take?** 145 minutes on one Kaggle T4 for 2 epochs (1,030 steps). Validation loss was best after epoch 1 (0.219) and rose to 0.267 after epoch 2, so the trainer kept the epoch-1 checkpoint; a 1-epoch run would take about half the time, but its learning-rate schedule would decay sooner, so it is not guaranteed to match; that is a cheap follow-up experiment.

**Q25. Was any data dropped for length?** No. With the Qwen tokenizer and the 1,400-token schema budget, every example fits in 2,048 tokens. Training still counts and reports drops, and drops rather than truncates, because truncation would teach the model something false.

**Q26. How do you avoid leakage?** Dev is never trained on; validation is held out by database; few-shot examples come only from training databases and never the target database; the prompt format is identical across train and test.

### D. Evaluation

**Q27. What is execution accuracy?** Run predicted and gold SQL on the database and compare rows: as a multiset, or as an ordered list if gold has a top-level ORDER BY. Floats rounded to 4 decimals. It rewards any correct query, however it is written.

**Q28. What are its weaknesses?** False positives: a wrong query can return the right rows on one database by coincidence. That is why final numbers use test-suite accuracy, which runs each query on many databases with different contents. It also ignores efficiency and style.

**Q29. Why not exact match?** Many different SQL strings are equivalent (aliases, condition order, JOIN vs subquery). Exact match punishes correct answers. Spider's "exact set match" is better but still misses equivalent forms and ignores values.

**Q30. What are the hardness levels?** Spider's official buckets based on counting SQL components: joins, conditions, GROUP BY, ORDER BY, nesting, set operations, aggregations. I ported the official function and checked it matches all 9,693 labels.

**Q31. Where did fine-tuning help most?** On the harder buckets. Easy barely moved (84.27 → 84.68, it was near ceiling), medium gained 8 points (62.11 → 70.18), hard 11.5 (52.87 → 64.37) and extra hard 10.8 (44.58 → 55.42). I expected extra hard to gain least; it gained almost as much as hard, because many extra-hard misses were join and alias errors, not reasoning failures. Runtime errors nearly halved, 154 → 82.

**Q32. What were the main error types after fine-tuning?** Of 307 failures, 27% are execution errors (79 of 82 are still "no such column", picking a column through the wrong join alias), 21% wrong table, 14% join errors and 8% wrong column. So fine-tuning reduced schema-linking mistakes but they remain the main failure mode, which is why schema retrieval is first on my future-work list. Self-correction fixed only 3 of 82 retried errors; self-consistency @5 cut execution errors to 23. Explain the taxonomy is tree-based and heuristic, with a manual review column.

**Q33. Is the improvement statistically significant?** With 1,034 paired questions, McNemar's test on the questions where only one system is right is the correct test. Self-consistency @5 vs greedy QLoRA: 58 questions only SC@5 gets right, 22 only greedy, exact p = 7×10⁻⁵, so significant. Self-correction vs greedy: 3 vs 0, p = 0.25, not significant. A bootstrap 95% interval on greedy QLoRA EX is 67.5 to 73.0. Zero-shot vs QLoRA needs the zero-shot predictions file: \[TBD, from `04_rank_ablation`\]. With a +7.25 point gap it is very likely significant, but I only claim it once I have run the test.

**Q34. Why compare to few-shot?** It separates "the model needed examples of the format" from "the model needed weight updates". In my runs 3-shot was actually worse: 60.83 vs 63.06 zero-shot, better on hard (58.05 vs 52.87) but much worse on extra hard (34.94 vs 44.58), with more runtime errors and 3.5× slower generation. Three extra schemas crowd the context of a 1.5B model and the examples come from other databases, so they teach SQL style but not this schema. That is the case for fine-tuning.

**Q35. What would break your evaluation?** A gold query that fails (the run aborts on purpose), a runaway query (5 s kill), a differing chat template between train and eval (prevented by one prompt builder), or quoting a partial run (marked `partial` in `metrics.json`).

### E. Inference and serving

**Q36. How does self-correction work, and what can it not fix?** If the query errors, the SQLite error is appended and the model gets one more try. It fixes syntax and naming errors but not queries that run and return wrong rows, because there is no signal for those. I also tried listing the real tables and columns in the retry after a "no such table/column" error: on the 82 failing dev queries it fixed 4, the same as the plain error message, because a 1.5B model tends to repeat the name or join it invented. It is still on in the demo since it costs nothing, but I would not claim it helps.

**Q37. How does self-consistency work?** Sample 5 queries at temperature 0.7, execute them, group by result, take the majority; failing queries do not vote; ties go to greedy. It votes on what the query *returns*, not on its text, so differently written equivalent queries agree.

**Q38. Why GGUF and llama.cpp?** The demo must run without a GPU. (Hugging Face now needs PRO for CPU Gradio Spaces, so the public demo is a static Space that runs the same GGUF in the visitor's browser with wllama, llama.cpp compiled to WebAssembly, and SQLite with sql.js.) bitsandbytes NF4 needs CUDA; llama.cpp runs quantized models fast on CPU. I merge the adapter into fp16 weights first, then quantize to Q4\_K\_M.

**Q39. How do you prevent SQL injection or data damage?** Five layers: a parser-based guard that allows exactly one SELECT and executes SQL regenerated from the tree, a 500-row limit, a read-only connection, a SQLite authorizer that only permits reads, and a separate process killed after 5 seconds. Upload size and type checks on top. Validated on all 5,295 Spider gold queries without a false rejection.

**Q40. Why regenerate SQL instead of running the model's text?** If the parser and SQLite disagree on how to read some odd text, an attacker could hide a second statement in a comment. Regenerating from the parsed tree means SQLite only runs what the guard actually checked.

**Q41. Why a subprocess instead of a thread?** You cannot safely kill a thread stuck inside SQLite's C code. A process can be killed and restarted. JSON instead of pickle means even a compromised worker cannot run code in the parent.

**Q42. How would you scale this to many users?** Put an auth and rate-limiting proxy in front, run several model replicas (llama.cpp is one request at a time per context), move to GPU serving with batching (vLLM) for throughput, and cap query memory. The executor pool already isolates slow queries.

**Q43. What is the latency?** Measured on a Ryzen 5 5500U laptop with Chinook questions: llama.cpp on CPU (the FastAPI path) takes about 2.5 s per query after a 16 s first call. In the browser demo, WebGPU takes 5 to 12 s per query (about 27 s for the first), and the WebAssembly CPU fallback 3 to 14 s after a roughly 2-minute first query. The browser first downloads the 986 MB model once (about 4 minutes here), then loads it from cache in about 6 s. On GPU in evaluation, greedy generation for all 1,034 dev questions took 695 s, about 0.7 s per question in batches of 16.

### F. Curveballs

**Q44. How would this work on a 500-table enterprise warehouse?** It would not fit the prompt. Add schema retrieval: embed table and column descriptions, retrieve the top tables for the question, then prompt. Add a semantic layer for business terms.

**Q45. How would you handle ambiguous questions?** Ask a clarifying question, or show the SQL and assumptions to the user. The demo always shows the SQL so a person can check it.

**Q46. Could you use RL here?** Yes, execution gives a natural reward: 1 if results match gold. GRPO or DPO on execution-verified pairs is the obvious next step after SFT.

**Q47. Why did you pin library versions so carefully?** The Unsloth/TRL/Transformers stack changes fast and breaks silently: for example TRL 1.15 needs Linux-only Triton kernels, which would break CPU tests, and recent Unsloth enables packing by default. Locked versions make Kaggle runs reproducible.

**Q48. How do you test ML code without a GPU?** Separate pure logic from GPU calls. Data loading, masking, LoRA arithmetic (checked against PEFT on a tiny model), metric, guard, executor and API all run in about 105 CPU tests in CI. Unsloth is imported only inside `load_model`.

**Q49. What did 68.75% mean?** Nothing yet: it was a 32-question smoke test to prove the pipeline runs end to end. The confidence interval is about ±16 points, and the first 32 dev rows are not representative.

## 11. Last-minute cheat sheet

Read this the morning of the interview.

| Fact | Value |
| --- | --- |
| Base models | Qwen2.5-Coder-1.5B-Instruct (0.5B also supported) |
| Data | Spider 1.0: 8,230 train (135 DBs), 429 val (11 DBs, split by db\_id), 1,034 dev (20 DBs) |
| Prompt | System + `### Schema` (DDL + 3 sample rows, 1,400-token budget) + `### Question` |
| LoRA | r=16, alpha=32 (alpha/r=2), dropout 0, q/k/v/o/gate/up/down |
| Trainable | 8,798,208 (1.75%) on 0.5B; 18,464,768 (1.18%) on 1.5B |
| Per-matrix formula | r(d+k) instead of dk |
| Quantization | NF4, block 64, double quant, about 4.13 bits/weight, fp16 compute on T4 |
| Training | 2 epochs, batch 4 × 4 = 16, lr 2e-4 cosine, 3% warmup, AdamW 8-bit, max 2,048 tokens |
| Loss | SQL tokens + \`< |
| Metric | EX: rows match (multiset, or ordered if gold has top-level ORDER BY), floats to 4 dp; test-suite for final |
| Hardness counts (dev) | 248 easy, 446 medium, 174 hard, 166 extra |
| Decoding | Greedy, repetition penalty 1.0, 256 new tokens |
| Extras | Self-correction (1 retry with error), self-consistency (5 samples, T=0.7, vote on results) |
| Serving | Merge to fp16, GGUF Q4\_K\_M, llama.cpp on CPU, FastAPI + Gradio |
| Safety | Guard (1 SELECT, regenerated SQL), LIMIT 500, read-only, authorizer, subprocess with 5 s kill |
| Tests | About 105 CPU tests in CI, ruff lint |
| Headline | Zero-shot 63.06% (3-shot 60.83%) → fine-tuned 70.31% EX (SC@5 73.79%), test-suite 68.3% (SC@5 72.0%), 1.18% trainable |

**Three sentences to never get wrong.**

1. "B starts at zero, so BA = 0 and training begins exactly at the pretrained model; A is random so B gets a gradient."
2. "Every baseline uses the same 4-bit base and greedy decoding, so the difference is the adapter alone."
3. "Dev databases never appear in training, and I held out validation by database too."

**One thing to never say:** the 68.75% smoke-test number.
