# text2sql-qlora

Fine-tune **Qwen2.5-Coder-1.5B-Instruct** (or 0.5B) with 4-bit **QLoRA** on **Spider 1.0**, measure
execution accuracy against zero-shot and few-shot baselines on databases never seen in training,
and serve the result as a demo where anyone can upload a SQLite file or CSVs and ask questions in
English.

**Demo:** [Hugging Face Space](https://huggingface.co/spaces/Rishabh763/text2sql-qlora) ·
**Adapter:** [Rishabh763/text2sql-qwen2.5-coder-1.5b-spider-qlora](https://huggingface.co/Rishabh763/text2sql-qwen2.5-coder-1.5b-spider-qlora) ·
**GGUF:** [Rishabh763/text2sql-qwen2.5-coder-1.5b-spider-gguf](https://huggingface.co/Rishabh763/text2sql-qwen2.5-coder-1.5b-spider-gguf)

**Headline.** On Spider dev (1,034 questions, 20 databases unseen in training), QLoRA with 1.18% of
the parameters trainable lifts execution accuracy from **63.1% to 70.3%** (test-suite **57.3% to
68.3%**), and to **73.8%** with self-consistency over 5 samples (test-suite 72.0%). Rank 8, 16 and
64 adapters score the same within noise.

## Problem

Small models write fluent SQL but often pick the wrong table, join or literal when the schema is
new. Spider tests exactly that: its dev databases do not appear in train. The question here is how
much a cheap adapter (about 1% of the parameters, trained on a free T4) closes the gap, judged by
**executing** the SQL rather than by comparing strings.

## Architecture

```mermaid
flowchart LR
  subgraph Data
    HF[HF xlangai/spider] --> L[spider.py]
    Z[Official release<br/>DBs, train_others, parses] --> L
    L --> G[group split by db_id]
    DB[(SQLite DBs)] --> S[schema.py<br/>DDL + sample rows]
    G --> P[prompt.py]
    S --> P
  end
  subgraph Train["Train (T4)"]
    P --> M[masking.py<br/>loss on SQL only] --> T[sft.py<br/>Unsloth + TRL] --> A[LoRA adapter]
  end
  subgraph Eval
    A --> R[run_eval.py]
    P --> R
    R --> X[execute.py<br/>own process, 5 s] --> C[compare.py] --> MET[metrics.json<br/>by hardness]
    C --> TAX[error_taxonomy.py]
    R --> TS[test-suite files]
  end
  subgraph Serve["Serve (CPU)"]
    A --> E[export_gguf.py<br/>Q4_K_M] --> Q[service.py]
    U[SQLite / CSV upload] --> DL[db_loader.py] --> Q
    Q --> GD[guard.py] --> RO[read-only execution] --> OUT[FastAPI / Gradio]
  end
```

## Layout

```
configs/            train.yaml, eval.yaml (all hyperparameters)
src/text2sql/data/  Spider loading, schema serialization, prompts
src/text2sql/train/ label masking, SFT, LoRA arithmetic
src/text2sql/eval/  executor, comparison, hardness, runner, error taxonomy
src/text2sql/infer/ HF + llama.cpp backends, self-correction, self-consistency, CLI
src/text2sql/serve/ SQL guard, uploads, query service, FastAPI
app/                Gradio demo and Space files
notebooks/          01_baseline, 02_train, 03_eval (Kaggle/Colab T4)
scripts/            download_spider.sh, export_gguf.py, deploy_space.py
requirements/       dev (CPU tests), cpu-train, serve, gpu (locked)
```

## Setup (CPU)

Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements/dev.txt -r requirements/cpu-train.txt
pip install --no-deps -e .
pytest            # add requirements/serve.txt to run a GGUF model locally
```

### Data

```bash
bash scripts/download_spider.sh        # into data/spider, about 206 MB download
```

Source: the official Spider page, <https://yale-lily.github.io/spider> (Google Drive file
`1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J`). If Drive refuses, the script prints manual steps; a local
zip works through `SPIDER_ZIP=/path/to/spider_data.zip`. Spider is CC BY-SA 4.0.

The Hub dataset `xlangai/spider` contains `train_spider` (7,000) and dev (1,034) but **not**
`train_others` (1,659), and has no parsed SQL. Both are read from the official release.

| Split | Examples | Databases |
|---|---:|---:|
| train (train_spider + train_others, minus val) | 8,230 | 135 |
| val (about 5% of train, held out **by database**, seed 42) | 429 | 11 |
| dev (test) | 1,034 | 20 |

With the Qwen tokenizer and a 1,400-token schema budget, no example exceeds 2,048 tokens, so
nothing is dropped (training still checks and reports the count).

## Train on Kaggle

1. Push this repository to GitHub, or change `REPO_URL` in the notebooks.
2. Import `notebooks/02_train.ipynb` into Kaggle. Accelerator **GPU T4 x2**, Internet **On**.
3. Optional: add a Kaggle secret `HF_TOKEN` (write access) to push the adapter.
4. *Save Version → Save & Run All*. The adapter is in the output as `adapter.zip`.

The notebook installs `requirements/gpu.txt` (fully locked) into its own environment. The same runs
from a shell:

```bash
python -m text2sql.train.sft                                  # r=16, alpha=32
python -m text2sql.train.sft --rank 8 --set train.output_dir=outputs/train_r8     # ablation: 8, 16, 64
python -m text2sql.train.sft --set model.name=unsloth/Qwen2.5-Coder-0.5B-Instruct
python -m text2sql.train.sft --set wandb.enabled=true         # needs WANDB_API_KEY
```

`--rank` keeps `alpha/r` constant so the ablation changes capacity and not the update scale.

## Evaluate

```bash
python -m text2sql.eval.run_eval --mode zero-shot
python -m text2sql.eval.run_eval --mode few-shot --k 3
python -m text2sql.eval.run_eval --mode finetuned --adapter outputs/train/adapter
python -m text2sql.eval.run_eval --mode finetuned --adapter outputs/train/adapter --self-correct
python -m text2sql.eval.run_eval --mode finetuned --adapter outputs/train/adapter --self-correct --schema-hint
python -m text2sql.eval.run_eval --mode finetuned --adapter outputs/train/adapter --self-consistency 5
python -m text2sql.eval.run_eval --mode zero-shot --backend llamacpp --gguf model.gguf --limit 20
```

Each run writes `predictions.jsonl`, `metrics.json`, `predict.txt`, `gold.txt`, `errors.csv` and
`error_summary.md` to `outputs/eval/<run>/`.

**Metric.** A prediction is correct if its rows equal the gold rows as a multiset, or as an ordered
list when gold has a top-level `ORDER BY`. Floats are rounded to 4 decimals. Column order matters.
Every mode uses the same NF4 4-bit base model, greedy decoding and no repetition penalty.
Hardness labels come from a port of the official function and match it on all 9,693 train and dev
questions.

### Test-suite accuracy (final reported numbers)

Single-database EX can accept a wrong query that happens to return the right rows. The official
metric runs each query on many databases:

```bash
git clone https://github.com/taoyds/test-suite-sql-eval && cd test-suite-sql-eval
pip install sqlparse nltk && python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
# download the test-suite databases linked in that repository's README into database/
python evaluation.py --gold ../outputs/eval/<run>/gold.txt --pred ../outputs/eval/<run>/predict.txt \
    --db database/ --table ../data/spider/tables.json --etype exec
```

Do not pass `--plug_value` (this model predicts values) or `--keep_distinct`. Step-by-step cells
are in `notebooks/03_eval.ipynb`.

## Results

Qwen2.5-Coder-1.5B-Instruct in NF4 4-bit, greedy decoding, Spider dev. Execution accuracy (EX, %):

| System | Easy (248) | Medium (446) | Hard (174) | Extra (166) | All (1034) | Test-suite |
|---|---:|---:|---:|---:|---:|---:|
| Zero-shot | 84.27 | 62.11 | 52.87 | 44.58 | 63.06 | 57.3 |
| Few-shot (k=3) | 82.26 | 59.64 | 58.05 | 34.94 | 60.83 | 55.4 |
| **QLoRA (r=16)** | 84.68 | 70.18 | 64.37 | 55.42 | **70.31** | 68.3 |
| + self-correction | 85.08 | 70.63 | 64.37 | 55.42 | 70.60 | 68.6 |
| + self-consistency @5 | **85.89** | **74.22** | **70.11** | **58.43** | **73.79** | **72.0** |

What the numbers say:

* **Fine-tuning helps most where it is hardest.** +0.4 points on easy, +8.1 on medium, +11.5 on
  hard and +10.8 on extra hard. The base model already handles single-table questions.
* **Few-shot hurts this model.** Three examples cost 2.2 points overall and 9.6 on extra hard. A likely
  cause is that the example schemas crowd the prompt and the small model follows their structure.
* **Runtime errors fall from 154 to 82** with the adapter, and 79 of the 82 that remain are
  `no such column`: the model invents a column name that is close to a real one.
* **Self-correction barely moves EX** (+0.3). It retried all 82 queries that failed to run and fixed
  3; 74 still failed to run after seeing the error message. Listing the real tables and columns
  in the retry (`--schema-hint`) does not help either: on the 82 dev queries that failed to run,
  retried once with the CPU GGUF, 4 became correct with the plain error message and 4 with the list
  (`scripts/hint_retry_check.py`). On the T4 with the real 4-bit adapter, `--self-correct` and
  `--self-correct --schema-hint` both scored 70.60 EX and fixed the same 3 queries. The model tends
  to repeat its invented name or join.
* **Self-consistency is the strongest add-on** (+3.5 EX, +3.7 test-suite) but generation takes
  5.2x longer (3,627 s vs 695 s on a T4), so the demo uses greedy decoding with self-correction.
* **Test-suite accuracy is 1.8 to 2 points below EX for the adapters, but 5.8 for zero-shot.** That
  gap is the share of queries that return the right rows on the dev database by luck and fail on the
  distilled test-suite databases. The base model gets lucky more often, so on the stricter metric
  fine-tuning gains 11.0 points (57.3 to 68.3), not 7.3.
* **Significance.** Paired exact McNemar tests on the 1,034 questions: self-consistency @5 beats
  greedy QLoRA (58 questions only it gets right, 22 only greedy, p = 7e-5); self-correction does
  not (3 vs 0, p = 0.25). QLoRA beats zero-shot (152 vs 77, p = 8e-7); few-shot vs zero-shot is not
  significant (81 vs 104, p = 0.11). A bootstrap 95% interval for greedy QLoRA EX is 67.5 to 73.0.

Rank ablation (same data, 2 epochs, `alpha/r = 2`, best epoch kept; greedy EX on Spider dev):

| Rank | Trainable parameters | Best val loss | EX | Test-suite | Runtime errors | Train time (T4) |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 9,232,384 (0.59%) | **0.2072** | **70.60** | 66.9 | 93 | 129 min |
| 16 | 18,464,768 (1.18%) | 0.2194 | 70.31 | **68.3** | **82** | 145 min |
| 64 | 73,859,072 (4.57%) | 0.2213 | 70.21 | 66.9 | 104 | 161 min |

**Rank does not matter here.** EX spans 0.4 points and test-suite 1.4 points across an 8x range of
trainable parameters, and no pair differs significantly (McNemar p = 0.84 for r=8 vs 16, 1.0 for
16 vs 64, 0.81 for 8 vs 64). r=8 has the lowest validation loss and trains 20% faster than r=64.
At about 8,000 examples the task does not need more adapter capacity; more data or better schema
linking would matter more. For every rank, val loss was best after epoch 1 and rose after epoch 2
(r=16: 0.2194 to 0.2674) while train loss kept falling, so the second epoch overfits;
`load_best_model_at_end` keeps epoch 1, which is the published adapter.

Parameter counts are exact: `tests/test_train.py` checks them against PEFT.

### Rank ablation on Kaggle

`notebooks/04_rank_ablation.ipynb` trains and evaluates one rank per run (set `RANK = 8`, save a
version, then `RANK = 64`), with **GPU T4 x2** and Internet on. It can also re-run the zero-shot
and few-shot baselines (for McNemar, their error breakdown and test-suite accuracy) and compare
self-correction with and without the schema hint on the r=16 adapter. By hand:

```bash
python -m text2sql.train.sft --rank 8  --set train.output_dir=outputs/train_r8
python -m text2sql.eval.run_eval --mode finetuned --adapter outputs/train_r8/adapter
python -m text2sql.train.sft --rank 64 --set train.output_dir=outputs/train_r64
python -m text2sql.eval.run_eval --mode finetuned --adapter outputs/train_r64/adapter
```

Take the best val loss from each `train_summary.json` and EX from each run's `metrics.json`. Kaggle sessions stop after 12 hours, so run the two ranks in separate versions if
needed.

## LoRA and QLoRA in one page

A frozen weight $W_0 \in \mathbb{R}^{d \times k}$ is used as

$$W' = W_0 + \frac{\alpha}{r} B A, \qquad B \in \mathbb{R}^{d \times r},\; A \in \mathbb{R}^{r \times k}.$$

* **Parameters.** $r(d+k)$ are trained instead of $dk$. For one 1536 × 8960 MLP projection at
  $r=16$: $16 \cdot 10496 = 167{,}936$ instead of 13.8 million.
* **Whole model.** Summing over q, k, v, o, gate, up and down in 28 layers of the 1.5B model gives
  $41{,}216 \cdot r \cdot 28 = 18{,}464{,}768$ at $r=16$, or 1.18% of all 1,562,179,072 parameters.
  The 0.5B model has 8,798,208 (1.75%).
* **Initialization.** $A$ is random and $B = 0$, so $BA = 0$ and training starts exactly at the
  pretrained model. A test checks that the logits are bit-identical.
* **Gradient.** With $B=0$, only $B$ gets a gradient on the first step (the gradient of $A$ is
  multiplied by $B^\top$); $A$ starts moving from the second.
* **Scale.** $\alpha/r = 32/16 = 2$. Keeping it fixed across ranks isolates capacity.

**QLoRA** stores $W_0$ in **NF4**: weights are split into blocks of 64, each scaled by its maximum,
and rounded to 16 levels placed at quantiles of a normal distribution (trained weights are roughly
normal, so levels are used evenly). With double quantization the block scales are quantized too,
for about 4.13 bits per weight. During the forward pass weights are dequantized to fp16 and the
adapter, kept in higher precision, is added. Gradients flow only through $A$ and $B$; $W_0$ never
changes. By arithmetic, the 1.5B base then takes about 1.1 GB (4-bit linear layers plus the fp16
embedding matrix) instead of 3.1 GB in fp16, which leaves T4 memory for activations (further reduced
by gradient checkpointing).

**Loss on SQL only.** Prompt tokens get label −100. The prompt is tokenized exactly as at inference,
and the target is the SQL plus `<|im_end|>`, so the model also learns to stop.

## Error taxonomy

`error_taxonomy.py` compares sqlglot trees of gold and prediction for every miss. A failure can have
several tags; the first in this order is *primary*: `execution_error`, `wrong_table`, `join_error`,
`nesting`, `missing_group_by`, `extra_group_by`, `aggregation_error`, `wrong_column`,
`value_literal_mismatch`, `order_limit_distinct`, `other`.

The tags describe how a prediction differs from gold, so a differently written query that fails for
another reason may be mislabeled. `errors.csv` has an empty `review` column for manual checking.

Primary category of each failure, from `error_summary.md`:

| Category | Zero-shot | QLoRA | + self-correction | + self-consistency @5 |
|---|---:|---:|---:|---:|
| execution_error | 154 | 82 | 74 | 23 |
| wrong_table | 72 | 64 | 67 | 76 |
| join_error | 57 | 44 | 45 | 44 |
| wrong_column | 21 | 25 | 26 | 29 |
| order_limit_distinct | 10 | 15 | 15 | 16 |
| aggregation_error | 15 | 14 | 14 | 16 |
| value_literal_mismatch | 14 | 14 | 14 | 15 |
| missing / extra group_by | 6 | 8 | 8 | 6 |
| nesting | 0 | 0 | 0 | 2 |
| other | 33 | 41 | 41 | 44 |
| **total failures** | **382** | **307** | **304** | **271** |

Schema linking is the main remaining problem: execution errors (almost all invented columns), wrong
tables and joins make up 62% of QLoRA's failures. Self-consistency removes most execution errors
because a query that crashes rarely wins the vote, but some of those questions then surface as
wrong-table answers instead. Fine-tuning removed 75 failures in total, and 72 of them were
execution errors: the adapter mostly stops the model from writing queries that cannot run.

## Serving

```bash
pip install -r requirements/serve.txt
MODEL_PATH=model.gguf uvicorn text2sql.serve.api:app     # API on :8000
MODEL_PATH=model.gguf python app/gradio_app.py           # demo on :7860
docker build -t text2sql-api . && docker run -p 8000:8000 -v $PWD/models:/models -e MODEL_PATH=/models/model.gguf text2sql-api
```

| Endpoint | Request | Response |
|---|---|---|
| `POST /upload` | multipart `files`: one `.sqlite`/`.db`, or CSVs | `session_id`, `schema_preview` |
| `POST /query` | `{session_id, question}` | `{sql, columns, rows, latency_ms, corrected}` |
| `GET /health` | | `{status}` |

**Safety layers.** (1) `guard.py` parses the SQL, allows exactly one SELECT, and runs SQL regenerated
from the tree, with a 500-row limit. (2) The database file is opened with `mode=ro`. (3) A SQLite
authorizer denies everything except reading. (4) Queries run in a separate process that is killed
after 5 seconds. (5) Uploads are limited to 50 MB, header-checked, and kept in a per-session
temporary folder. On all 5,295 distinct Spider gold queries the guard rejects none and changes no
result. There is no authentication or rate limiting, and query memory is not capped, so put a proxy
in front of the API before exposing it to heavy traffic.

### Deploy the demo to Hugging Face Spaces

Free Hugging Face accounts can only host **static** Spaces (Gradio and Docker Spaces on CPU now
need PRO), so the public demo runs entirely in the visitor's browser: `app/static/` loads the
Q4_K_M GGUF with [wllama](https://github.com/ngxson/wllama) (llama.cpp in WebAssembly, WebGPU when
available) and runs SQLite with [sql.js](https://github.com/sql-js/sql.js). The prompt and schema
text are a port of `prompt.py` and `schema.py` and produce identical schema text on 31 Spider and
Chinook databases. Generated SQL must be one SELECT, the database is opened with
`PRAGMA query_only = ON`, results are capped at 500 rows and queries stop after 5 seconds. Visitors
download the model once (986 MB, cached by the browser).

```bash
hf auth login                                  # write token
python scripts/deploy_static_space.py --push   # builds build/static_space and uploads it
```

The GGUF repository must be public for the browser to download it. With HF PRO, the Gradio app
also deploys as before with `scripts/deploy_space.py`.

## Model card summary

* **Base:** Qwen2.5-Coder-1.5B-Instruct, Apache-2.0. **Adapter:** LoRA r=16, alpha=32, dropout 0.
* **Training data:** Spider train_spider + train_others (CC BY-SA 4.0), 8,230 examples, 2 epochs.
* **Intended use:** read-only questions over small to medium SQLite schemas, with a person checking
  the SQL. **Not for:** unattended decisions, writing data, other SQL dialects.
* **Metrics:** Spider dev EX 70.3% (test-suite 68.3%) greedy, 73.8% (72.0%) with self-consistency
  @5; zero-shot base 63.1%. Tested in 4-bit on GPU, not as the CPU GGUF.

## Limitations

* Spider is cleaner than real data: tidy names, small tables, unambiguous questions. Expect lower
  accuracy on real schemas. Domain knowledge and dirty values are not covered.
* SQLite only.
* No multi-turn conversation; each question stands alone.
* Wide schemas lose sample rows to fit the prompt budget, which hurts literal matching.
* The 4-bit GGUF served on CPU is not the exact model measured on GPU; evaluate it separately with
  `--backend llamacpp` if you quote demo accuracy.
* Self-consistency votes on result multisets, so it cannot choose between different row orders.

## Version notes

Pinned and checked against the installed packages: Unsloth 2026.11.13, TRL 1.12.0, Transformers
5.17.0, PEFT 0.22.0, Datasets 4.8.5, Gradio 6.32.0, llama-cpp-python 0.3.36. Unsloth caps TRL at 1.15
and Transformers at 5.17. TRL 1.15 needs Linux-only Triton kernels even for plain SFT, so 1.12 is
used to keep the trainer testable on CPU everywhere. The llama-cpp-python 0.3.38 Windows wheel
crashes on CPUs without AVX-512.

## Credits

Spider (Yu et al., 2018), test-suite evaluation (Zhong et al., 2020; the hardness port is Apache-2.0),
QLoRA (Dettmers et al., 2023), Chinook database (MIT).
