# Assignment 1 – Fundamentals of LLMs

A small decoder-only language model, trained from scratch: pre-RMSNorm, rotary positions,
SwiGLU, tied embeddings, causal attention. It is compared with one modification, a
**per-head MLP**. In each attention head, a small residual MLP is applied to the head
output, after the attention-weighted sum of values and before the heads are merged.

- **Report:** [practicals/assignment1/report/report.pdf](practicals/assignment1/report/report.pdf)
  (LaTeX source: [report.tex](practicals/assignment1/report/report.tex))
- **Comparison plots:** [comparison.pdf](practicals/assignment1/report/comparison.pdf)
  (training and validation loss, bits per byte, gradient norm) and
  [comparison-difference.pdf](practicals/assignment1/report/comparison-difference.pdf)
  (validation bits per byte, ablation minus baseline, on GSC and on the MacBook)

## Models on Hugging Face

| | |
|---|---|
| Repository | <https://huggingface.co/martina-blank/llm-assignment1> |
| Revision (graded version) | `9cb2710e2b54bbcb8ba64adbfb1b9e1e15b00517` |
| Upload receipt | [practicals/assignment1/a1-receipt.json](practicals/assignment1/a1-receipt.json) |

The repository contains `baseline/` and `variant/`. Each has its checkpoint (`best.pt`),
tokenizer, settings, logs and the Python source saved at training time. The submitted
tests are in `tests/`.

## Results

Both runs: GSC, one RTX 2080 Ti, float32, 500,006,912 training tokens (30,518 updates
of 32 × 512 tokens), seed 0, vocabulary 4,096.

| Model | Parameters | Best val loss (nats/token) | Best val bits per byte | Runtime |
|---|---|---|---|---|
| Baseline | 27,795,968 | 3.2535 | 1.3446 | 4.61 h |
| Variant: per-head MLP, r = 2 | 28,844,544 | 3.2447 | **1.3410** | 4.71 h |

The best checkpoint is the final step in both runs. The report discusses the expected
effect, the result and its limits: one seed per model, +3.8 % parameters.

## Repository layout (in `practicals/`)

| Path | Contents |
|---|---|
| `assignment1/code/model.py` | Attention, transformer block and model forward pass (assignment TODOs 1–3); the per-head MLP (`Config.head_mlp_ratio`) |
| `assignment1/code/train.py` | Next-token targets and one optimizer update (TODOs 4–5) |
| `assignment1/code/helpers/` | Supplied infrastructure. Changed only in `infrastructure.py`, to pass `head_mlp_ratio` from the command line to `Config` |
| `assignment1/configs/` | `laptop.json` (development), `final.json` (both final runs, unchanged) |
| `assignment1/tests/test_student.py` | Student tests |
| `assignment1/tests/EXPLANATIONS.md` | For each test: behaviour, input, expected result, bugs caught, what it misses |
| `assignment1/bug-demo/` | Bug demonstration: `bug.diff` (reversed causal mask), `test-fail.txt`, `test-pass.txt` |
| `assignment1/plot_difference.py` | Makes the difference plot `comparison-difference.pdf` |
| `assignment1/prepare-final.sbatch`, `assignment1/prepare-encode.sbatch` | GSC CPU jobs used to split and encode the final data |
| `assignment1/notes/agent-log.md`, `assignment1/notes/chat-claude-ai.md` | Record of coding-agent and chat-assistant use |
| `gpu-check.sbatch` | Short GSC GPU check (from `setup.md`) |
| `assignment1/report/` | Report: LaTeX source, PDF and both figures |

## How to run

All commands run from `practicals/` with the virtual environment active. Set it up as
described in [practicals/setup.md](practicals/setup.md), then:

```sh
source .venv/bin/activate
uv pip install -r assignment1/code/requirements.txt
```

### 1. Data and tokenizer

```sh
# Training data (fixed dataset revision)
hf download idealab-cs2/fundamentals-of-llms-training-data training-data.txt source.json \
  --repo-type dataset --revision 9624da983649aa6c90f4dbb260b2b9c87de5350c --local-dir data/raw

# Split whole documents: 1 % validation, seed 0
python assignment1/code/tools.py split-data --input data/raw/training-data.txt \
  --out data/a1/splits --val-fraction 0.01 --seed 0

# BPE tokenizer, 4,096 tokens, trained on the training split
python assignment1/code/tools.py train-tokenizer --input data/a1/splits/train.txt \
  --out data/a1/tokenizer --vocab-size 4096

# Laptop data (small subsets of the same split)
python assignment1/code/tools.py prepare \
  --input data/a1/splits/laptop-train.txt --val-input data/a1/splits/laptop-val.txt \
  --out data/a1/laptop --tokenizer data/a1/tokenizer/tokenizer.json

# Final data (full split)
python assignment1/code/tools.py prepare \
  --input data/a1/splits/train.txt --val-input data/a1/splits/val.txt \
  --out data/a1/final --tokenizer data/a1/tokenizer/tokenizer.json
```

The split gives 535,601 training and 5,440 validation documents. There are no duplicates,
and the two sets are disjoint. The tokenizer was trained on the laptop, and only
`tokenizer.json` was copied to GSC. On GSC, the data was downloaded, split and encoded as
CPU jobs, submitted from `practicals/`: `sbatch assignment1/prepare-final.sbatch` runs split
and encode, and `sbatch assignment1/prepare-encode.sbatch` reruns only the encoding.

### 2. Tests

```sh
python -m pytest assignment1/tests -q
```

The three graded tests and the bug demonstration are explained in
[EXPLANATIONS.md](practicals/assignment1/tests/EXPLANATIONS.md).

### 3. Laptop check (optional)

```sh
python assignment1/code/train.py --config assignment1/configs/laptop.json \
  --data data/a1/laptop --out runs/laptop-baseline --device cpu
python assignment1/code/train.py --config assignment1/configs/laptop.json \
  --data data/a1/laptop --out runs/laptop-head-mlp --device cpu --head-mlp-ratio 2
```

### 4. Final runs on GSC

```sh
sbatch assignment1/train.sbatch data/a1/final runs/a1-baseline
sbatch assignment1/train.sbatch data/a1/final runs/a1-variant --head-mlp-ratio 2
```

`--head-mlp-ratio 0`, the default, is the unchanged baseline: same parameters, same
initial weights, same function. With `--head-mlp-ratio 2`, every baseline parameter still
gets the same initial values. The new weights are drawn after them, and the MLP's output
weights start at zero, so the variant starts as exactly the baseline function.

### 5. Plots

```sh
python assignment1/code/tools.py plot-runs runs/a1-baseline runs/a1-variant \
  --out assignment1/report/comparison.pdf
python assignment1/plot_difference.py --pair "GSC (RTX 2080 Ti)" runs/a1-baseline runs/a1-variant \
  --pair "MacBook (M5 Pro (MPS))" runs/a1-baseline-laptop runs/a1-variant-laptop \
  --out assignment1/report/comparison-difference.pdf
```

The second `--pair` adds the same two models trained on a MacBook (Apple M5 Pro, MPS) with
the final configuration and `--device mps`. Both plots are written as vector PDFs into the
report folder; rebuild the report there with `latexmk -pdf report.tex`.

### 6. Use the uploaded models

```sh
hf download martina-blank/llm-assignment1 \
  --revision 9cb2710e2b54bbcb8ba64adbfb1b9e1e15b00517 --local-dir downloaded
cd downloaded
python variant/source/tools.py generate variant/best.pt --device cpu --prompt "Once upon a time"
python variant/source/tools.py evaluate variant/best.pt --text EVAL_TEXT --device cpu
```

Each model loads with its own saved source (`baseline/source/`, `variant/source/`).
Replace `EVAL_TEXT` with a text file to score.

Alternatively, verify the whole upload against the receipt:

```sh
python assignment1/code/tools.py submission check \
  --receipt assignment1/a1-receipt.json --out submissions/a1-downloaded --trust-code
```
