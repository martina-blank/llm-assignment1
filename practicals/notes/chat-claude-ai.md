# Planning and concept chat (claude.ai, Project "Studium Datascience")

Companion to agent-log.md. Claude Code in VS Code was used for implementation; this chat
(claude.ai, Claude Opus 5.5, with read access to the repository) was used for repository
setup, understanding the supplied code, concepts, GSC logistics and the choice of
ablation. It wrote no assignment code. Entries follow the agent-log format.

## 2026-11-21 – Repository setup

**Asked:** How to hand in a separate public GitHub repository when the course data lives in
a clone of the course repository.

**Agent proposed:** First: reuse the clone with the course remote renamed to `upstream`.
After I pointed to submission.md (one repository per assignment), revised: a new repository
`llm-assignment1/` next to the course clone, keeping the `practicals/assignment1/` layout so
that every documented command works unchanged (laptop and GSC), with practicals/.gitignore
excluding .venv, data, runs, logs and environment.txt.

**Decided and why:** Separate repository with the course layout; set up before writing any
code, so the commit history shows the implementation step by step.

**Incident:** git was first initialised inside practicals/, and a root-level
`echo ".DS_Store" > .gitignore` overwrote practicals/.gitignore, so the first commit
contained data/raw (1.6 GB). It was never pushed. The agent restored practicals/.gitignore
from the course clone and moved README.md and the root .gitignore up; I deleted
practicals/.git and re-initialised at the repository root. Remote switched to SSH.

## 2026-11-21/22 – Step 1: data pipeline and tokenizer

**Asked:** Which files Step 1 uses; where `<|endoftext|>` is defined; what the pre-tokenizer
does; what `sha256(...).digest()` does in the split; what a binomial count is; guidelines
for the split; the 32 MiB tokenizer sample.

**Agent explained:**
- Call chain tools.py → helpers/data.py → helpers/tokenizer.py → helpers/bpe.py
  (Hugging Face `tokenizers`); no torch needed in Step 1.
- EOT is defined in bpe.py (l. 5). It is used as a text separator for splitting and as a
  special token whose ID (0) is inserted by write_tokens() before the first document and
  after each document. `encode_special_tokens=True`: literal "<|endoftext|>" in text is
  encoded as ordinary bytes.
- Pre-tokenizer ByteLevel with `use_regex=False`: bytes are mapped to visible characters,
  but text is not split into words, so merges can cross spaces and punctuation.
- Split: SHA-256 of seed + NUL + text; the first 64 bits form a uniform number in [0, 1)
  compared with the validation fraction. Deterministic, order-independent and streamable,
  and identical texts land in the same split. The validation count is Binomial(N, p):
  541,041 documents, p = 0.01 → 5,410 ± 73 expected (got 5,440).
- Split size trade-offs: precision (documents, not tokens, are the effective sample),
  evaluation cost, and training data lost. ~460M unique training tokens vs a 500M-token
  budget (≈1.1 epochs). Comparing both models on the same validation documents is a paired
  comparison: document difficulty cancels in the difference, leaving training randomness
  (initialisation, batch order) as the unmeasured uncertainty with one run per model.
- Tokenizer sample: fit_bytes = 33,554,432 (data.py l. 267, CLI --fit-bytes l. 380); whole
  documents in SHA-256 order (no seed) until the cap; recorded in tokenizer-meta.json.

**Decided:** Validation fraction 0.01, seed 0 (counts and argument above for the report).

## 2026-11-22 – Compute estimate; model concepts

**Asked:** Training time on the MacBook (M5 Pro, 24 GB); where the embedding is; B, T, C
vs. the lecture slide; backpropagation through attention; heads and head width; why
self.qkv must be used.

**Agent explained:**
- ≈6·N·tokens + attention ≈ 1e17 FLOPs per final run; estimated 7–11 h on the M5 Pro
  (measured later: 8.08 h for the baseline).
- Embedding: defined in GPT.__init__ (l. 78), used in GPT.forward for lookup and tied
  output. C = width = embedding dimension = residual-stream width. RoPE instead of a
  position table.
- Slide mapping: T = 5, C = 2, B = 1, H = 1, D = 2; the assignment adds batch and heads.
- Autograd does backpropagation (loss.backward()); the forward pass must stay in torch,
  with no in-place changes on needed tensors and no detach.
- Every head sees the full input; the split happens after the projection, i.e. separate
  [C→D] matrices per head. H·D = C is a convention (cost-neutral); batching needs equal D
  only. Config enforces width % heads == 0 and even D (RoPE). If H·D ≠ C, q/k/v live in an
  internal space and W_o maps back to C.
- Registered modules give initialisation, optimizer, checkpoint names, device moves and
  parameter count; new weights must not be created in forward.

## 2026-12-02/03 – Claude Code setup

**Agent proposed:** CLAUDE.md with the learning-mode workflow and rules, and a starting
prompt. **Decided:** TODOs in the order of the assignment table, starting with attention.

## 2026-12-09 – Ablation idea 1; GSC

**Asked:** Can I afford more parameters, e.g. one more block?

**Agent found:** One block ≈ 3.21M parameters (attention 1.05M + FFN 2.16M); 8 → 9
blocks = 27.8M → 31.0M (+11.6 %), compute +~12 %. Data is sufficient (≈1.1 epochs; final
train loss 3.30 vs val 3.26, no overfitting). Caveats: it is a config-only change
(--layers 9); the residual projection init std 0.02/sqrt(2·layers) changes for all blocks;
extra random draws change other initial weights; device consistency matters.

**Decided:** Postponed; reconsider the ablation (I had not realised the baseline has 8
blocks).

**GSC:** The wiki is reachable only via the university VPN. To avoid uploading 1.8 GB, only
tokenizer.json was copied; the raw data was downloaded on GSC and split + final encoding
ran as a CPU job (prepare-final.sbatch; split-data and prepare only, no tokenizer
training). The first job timed out at 30 min (network filesystem); the split had finished,
so only encoding was resubmitted (2 h). The baseline was submitted with
`--dependency=afterok`. GSC split train sha256 matches the Mac (3493823b…6464). Still to
check: val.bin (Mac 5146053f…63753) and train.bin hashes; baseline runtime vs the 6 h limit.

## 2026-12-10 – FFN role; ablation idea 2

**Asked:** Role of the FFN; a per-head FFN applied before merging the heads.

**Agent explained:** Attention routes information between positions, and its value path
v → weighted average → W_o is linear (low rank). The FFN is per-token nonlinear computation
(≈2/3 of each block's parameters; key–value memory view; SwiGLU hidden 8/3·C keeps 8C²).
A nonlinearity between the attention average and W_o is motivated by Qiu et al. 2025
(NeurIPS), "Gated Attention for Large Language Models" (arXiv:2505.06708): a head-specific
sigmoid gate after SDPA improves performance, and gating after W_o has no effect.

**Proposed design:** per head o' = o + W2_h · act(W1_h · o), D → r·D → D, applied per
position (causality preserved), batched with einsum over weights [H, D, r·D]. W2
zero-initialised, so the variant starts as exactly the baseline function. Create new
parameters after the existing initialisation so the baseline weights stay identical.
Parameters: r = 1: +0.5M (+2 %), r = 2: +1.0M (+4 %), r = 4: +2.1M (+7.5 %); the extra
activations matter on the 11 GB 2080 Ti. Larger r mixes in "more parameters".
Candidate tests: W2 = 0 gives identical output to the baseline; causality; shapes and
parameter count.

**Leaning towards:** per-head MLP, r = 2, ungated, activation from config.activation
(same as the rest of the model), r as a config value tested on the laptop config. Not yet
final. Check GPU memory and time with a ~300-step GSC test run.

**Side discussion:** identical seeds and initialisation code give identical initial weights
for all students; trained weights still differ (floating-point order, CUDA
nondeterminism), so bit-identical trained checkpoints suggest copying. Expect Mac and GSC
baselines to be very close but not identical.
