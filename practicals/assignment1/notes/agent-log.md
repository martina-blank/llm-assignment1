# Agent log (Assignment 1)

## 2026-12-03 – Step 1 check; TODO 1 Attention.forward

**Asked:** Verify Step 1 outputs and supplied test state; map the 8 attention steps in
assignment.md to the code (modules, helpers, shapes) and explain implementation options
before writing code.

**Agent proposed / found:**
- Step 1 OK: 535,601 train / 5,440 val documents (val fraction 0.01, seed 0, disjoint per
  split tool), tokenizer vocab 4,096 (256 bytes + 3,839 merges + `<|endoftext|>`), laptop
  data 600,109 train / 17,227 val tokens. Supplied tests: 1 pass (BPE), 3 fail with
  NotImplementedError. No supplied test checks attention or causal masking directly.
- Options: qkv split (`split` vs `view`+`permute` vs per-head interleaving), head reshape
  (`view`+`transpose` vs `reshape`), mask (`tril`/`triu`/`arange`/additive), manual vs
  `F.scaled_dot_product_attention`, softmax precision, merging heads.
- Explained storage/stride/views: `split`, `view`, `transpose` copy nothing; `reshape`
  copies only when needed. Demo showed `split` + wrong `view(B,H,T,D)` raises an error,
  while `reshape(B,H,T,D)` silently scrambles tokens across heads (agent corrected its
  earlier claim that the view bug would be silent).
- bf16 autocast: the supplied trainer only uses bf16 on CUDA GPUs with native bf16; MPS,
  CPU, the 2080 Ti and evaluation all run float32, so the float32 softmax cast is a no-op
  for these runs but required by the spec.
- Worked example B=1, T=4, C=4, H=2 with identity weights: values checked by hand,
  RoPE relative-position property shown, matches SDPA to 2.4e-7.

**Decided and why:**
- qkv split with `split(C, dim=-1)`: simplest code (and with `view` the wrong head split
  fails loudly).
- Mask with `torch.triu(..., diagonal=1)` + `masked_fill(-inf)`: simple, no extra negation.
- Manual attention instead of SDPA: more instructive.
- Defaults accepted: divide scores by sqrt(D), `.float().softmax(-1).to(v.dtype)`,
  `view`+`transpose` for heads, `transpose(1,2).reshape(B,T,C)` to merge.

**Result:** Implemented Attention.forward; added `test_attention_worked_example` to
test_student.py (hand-derived entries + full table). Mutation check: test catches mask
diagonal/direction, sqrt(C) scaling, wrong softmax dim, wrong head split/merge, missing
RoPE; it misses a q/k swap (q = k = v in the example). Discussed SDPA as a reference
test: only checks steps 4-7, depends on architecture (e.g. GQA) and device/dtype tolerance.

**Open:** I still need to explain the attention code back (questions: views vs copies,
view+transpose vs reshape, rotate axis, no all -inf rows, where tokens mix). Not yet
committed. Next: Block.forward.

## 2026-12-05/06 – TODO 1 explain-back; TODO 2 Block.forward

**Explain-back (attention):** I answered the five questions. Gaps the agent corrected:
Linear, softmax and `self.out` also allocate memory; `transpose` swaps strides and moves
no data; the real argument for `view` over `reshape` is that the wrong head split fails
loudly, not memory; `rotate` pairs adjacent *channels* of one token (not adjacent tokens)
and rotates pair i by t·θ_i with θ_i = 10000^(−2i/D) (1 rad per position only for D=2);
only q and k are rotated because q_i·k_j then depends on j−i only; all −inf rows cannot
occur because the diagonal is never masked. Committed TODO 1.

**Asked:** Options for Block.forward.

**Agent proposed:** Map of the three spec lines to modules/shapes (hidden F = 64·ceil(8C/3/64):
384 laptop, 1408 final). Background: pre-norm keeps an identity residual path; SwiGLU
hidden size keeps 8C² parameters. Options: activation via if/else vs dict vs getattr;
exact vs tanh GELU; out-of-place vs in-place residual (in-place breaks autograd, shown
with a RuntimeError); spec-mirroring lines vs nested one-liner. Worked example with
hand-set weights (FFN = h²σ(h)), GELU comparison, and zeroed-projection identity check.

**Decided and why:** if/else (only two fixed options, explicit); exact GELU now, final
decision at Step 5; spec-mirroring lines with named intermediates (readable, norm
computed once).

**Result:** Implemented Block.forward. Tests added: zeroed `attn.out`/`down` gives the
identity bitwise; hand-set FFN example (up = 2·gate to break the gate/up symmetry)
checks x + act(h)·2h for silu and gelu. Mutation check: catches missing residuals,
post-norm, up(x), missing ffn_norm, activation on up, act(gate·up), wrong/tanh GELU;
misses in-place residual (no backward in these tests).

**Explain-back (block):** Correct on all five; gap: why the stream itself is not
normalized (identity Jacobian path, post-norm instability) and that this is why
GPT.forward needs a final RMSNorm. Lesson: symmetric test inputs hide symmetric bugs.

**Next:** TODO 3 GPT.forward.

## 2026-12-06 – TODO 3 GPT.forward

**Asked:** Options for GPT.forward; whether `x @ E.T` and `F.linear(x, E)` differ in gradients.

**Agent proposed / found:** The supplied evaluator computes its own loss from the returned
logits at every position and right-pads the last window (token 0, target −100), relying on
causality. Options: ValueError vs assert for input checks (+ optional targets-shape check,
since transposed targets would be silently misaligned); `@ E.T` vs `F.linear` (shown to give
identical graphs and bitwise-equal logits and gradients on CPU); flatten + cross_entropy vs
transpose form vs manual log_softmax; returning logits as computed vs float32. Tied E gets
sparse gradient from the lookup and dense gradient from the output softmax. Worked example
with hand-set E (logits ±4, per-position losses 0.1046/8.1046, mean over 3 non-ignored
targets 2.7712 vs 2.0784 if divided by 4); initial loss ≈ ln V (laptop 8.355 vs 8.318).
`windows[:, 1:]` is non-contiguous, so `view(-1)` fails and `flatten()` is needed.

**Decided and why:** ValueError plus targets-shape check (clear errors, catches silent
misalignment); `F.linear` (no transpose to get wrong, same gradients); flatten +
cross_entropy with ignore_index=-100 (standard, same as evaluator); return logits as
computed (no extra [B,T,V] copy).

**Result:** Implemented GPT.forward; supplied forward test passes. Added a fourth test,
`test_model_is_causal` (I chose it because causality is the key property): changing token t
must leave logits < t unchanged (weights redrawn with std 0.3 so leaks are visible).
Catches reversed/missing mask and the reshape(B,H,T,D) head-split bug; misses causal bugs
such as masking after softmax. My explanation exposed a weakness: the "something changed"
assertion included position t itself (always changes), so a no-context model
(diagonal-only attention) passed. Fixed to check positions > t; verified old test passes
and new test fails on that bug.

**Explain-back:** Correct on loss normalisation, flatten vs view, initial loss ≈ ln V,
large weights in the causality test. Gaps corrected: output-side gradient reaches every
row of E because softmax over the vocabulary gives every token p > 0 (not "rows where x is
non-zero"); final RMSNorm fixes logit scale (σ ≈ 0.02·√C, expected initial loss
≈ ln V + σ²/2: ~8.34 laptop, ~8.42 final); evaluator padding is safe through mask
(real positions) plus ignore_index (padding positions).

**Next:** TODO 4 make_targets.

## 2026-12-06 – TODO 4 make_targets

**Asked:** Options for make_targets.

**Agent proposed / found:** The loader passes int64 windows [B, T+1] already on the device.
Options: slicing views (no copy; x and y overlap in memory, so in-place edits of y corrupt
x) vs independent copies (.clone()); avoid roll/unfold; optional ValueError input checks;
do not cast dtype. Silent bugs: swapped x/y or no shift make the loss collapse (copying a
visible token), double shift keeps loss high. Worked example B=2, T=4 showed strides,
offsets and the aliasing (y[0,0] = -100 changed x and windows).

**Decided and why:** Views with a comment about the aliasing (more intuitive); input
validation (good style). Tests should be simple unit tests, one behaviour each.

**Result:** Implemented make_targets; fifth test `test_targets_are_next_tokens` with
explicit expected x and y. Mutation check: the supplied shape test misses swapped x/y and
no shift; the new test catches both, plus shift-by-two and slicing the batch dim.
Checked by hand: ValueErrors for 1-D/too short/float/bool; dtype and device (mps) preserved.

**Explain-back:** Correct on all four. Refinements: each position predicts from the whole
prefix (contexts 1..T); swapped targets let the model copy a visible token (loss towards
~(1/T)·ln V, position 0 cannot copy); int64 is guaranteed by the loader (.astype(np.int64)),
make_targets only preserves it, cross_entropy rejects int32 targets.

**Next:** TODO 5 train_step.

## 2026-12-06 – TODO 5 train_step; fixed-batch check; laptop run (Step 3)

**Asked:** Options for train_step, then a one-update worked example.

**Agent proposed / found:** Trainer uses AdamW (betas 0.9/0.95), weight decay 0.1 on
matrices, 0 on norm gains, sets lr itself, and only checks returned values after
optimizer.step() has already run. Options: optimizer.zero_grad() (set_to_none) vs
model.zero_grad() vs zeros; autocast around forward only vs incl. backward; nonfinite loss:
raise vs skip; nonfinite gradients: error_if_nonfinite=True vs manual check of the returned
norm. Worked example (B=1, T=4, C=4, H=2, V=8, lr 0.00012 at step 0): norm 1.80 clipped by
factor 0.5556; first Adam step moves every weight by ≈ lr·sign(g) (gain with grad 0.0004
moved as far as E[1,0] with grad 0.80); weight decay visible with std-0.5 weights
(−0.000127 = −0.000120 − lr·0.1·0.578); without zero_grad a second backward doubles grads.

**Decided and why:** zero_grad at start; forward only inside precision_context;
FloatingPointError for nonfinite loss before backward; manual FloatingPointError check of
the norm before step (consistent error type, visible check). Fixed-batch check as a one-off
run, not a sixth test.

**Result:** Implemented train_step; all 10 tests pass. Rejected nonfinite loss (NaN weight)
and inf gradient (hook); weights unchanged after the rejected step.
Fixed-batch check (1 layer, width 16, 2 heads, context 8, two fixed 9-token sequences,
AdamW lr 3e-3, 100 updates): loss 3.501 (step 1) → 2.999 (10) → 2.289 (25) → 1.294 (50)
→ 0.571 (75) → 0.219 (100); ln 32 = 3.466.
Laptop run (laptop.json, CPU, runs/laptop-baseline, 9 s): 950,912 parameters; val loss
8.340 (step 0; predicted ≈ ln 4096 + σ²/2 = 8.344) → 7.658 (100) → 7.076 (300) → 6.847
(500); val bpb 3.166 → 2.599; train 6.724 at step 500; grad norm > 1 only at steps 9, 119, 344.

**Explain-back:** Correct on zero_grad, checks before step, clip return value, loss before
update. Gaps corrected: step() uses p.grad, not the loss, and NaN also poisons Adam's m and
v permanently; clipping is one global L2 norm and only scales if norm > 1 (3 of 500 laptop
steps); after step 1 Adam's step ≈ lr·mean/rms of the gradient (signal-to-noise), still
invariant to gradient scale; train vs val loss differ in noise (one batch vs 17k tokens),
repeated training text (~1.1 epochs in the final run) and a one-step offset.

**Next:** Decide which tests to submit (5 written, 3 required) and the bug demonstration;
prepare final data and GSC run (Step 4); choose the modification (Step 5).

## 2026-12-06 – HF submission flow; MPS benchmark; final data; laptop baseline run

**Asked:** How Hugging Face is used in the assignment; whether to train the final config on
the laptop first; whether the data can be prepared in a neutral folder.

**Agent explained / found:** HF touchpoints: pinned dataset download (done), `hf auth login`
on GSC, `submission package` (consistency checks, secret scan, manifest with SHA-256, CPU
load check with each run's saved source), `submission upload` (new public repo,
exist_ok=False, one commit, receipt with 40-char revision), `submission check` (anonymous
download of that revision). Uploaded `data-meta.json`/`run.json` contain absolute paths
and cannot be edited later (hashes).
MPS benchmark (final.json, laptop data, 40 steps, M5 Pro 24 GB): 0.863 s/step steady
(~3.6 TFLOP/s), peak memory 11.4 GB, step-0 val loss 8.419 (predicted ≈ 8.42).
Estimate full run ≈ 7.3 h training + ~45 min evaluation ≈ 8 h.

**Decided and why:** Prepare final data from neutral copies in /private/tmp/a1 (APFS clones,
identical hashes; split and tokenizer unchanged) and leave out tokenizer-meta.json (option a)
so no user path appears in meta.json; tokenizer training described in the report instead.
Run the full baseline on the laptop as an additional rehearsal checkpoint (the graded runs
stay on the GSC 2080 Ti).

**Result:** data/a1/final prepared in 3.5 min: train 535,601 docs / 456,968,855 tokens,
val 5,440 docs / 4,507,188 tokens (3.49 bytes/token); 500M training tokens = 1.094 epochs;
meta.json sha256 a9cfd840…7d56d, only /private/tmp paths. Started
runs/a1-baseline-laptop (final.json, mps, `nohup caffeinate -i`, log logs/a1-baseline-laptop.log).

**Result (2026-12-07):** runs/a1-baseline-laptop finished (exit 0) after 8.08 h (29,106 s),
step 30518, 500,006,912 tokens. Val loss 8.418 (step 0) → 4.412 (1k) → 3.739 (5k) → 3.257
(final, also best), val bpb **1.346**. Gradient norm clipped in 90 of 30,518 steps (0.3%),
62 of them during warmup (max norm 9.5); after step 10k median 0.43, max 1.79. No nonfinite
values. Note: run.json records the resolved data path (contains the home folder), unlike
data-meta.json; keep this run local, and on GSC put the data under a neutral path.

## 2026-12-07 – Cleanup; packaging dry run

**Asked:** Delete the benchmark run; extend the one-update example; do a local packaging
dry run; keep interview-preparation files out of the repository.

**Done:** runs/bench-final-mps deleted. Interview files (notes/interview-questions.pdf,
build_questions_pdf.py, one_update_example.py) excluded locally via .git/info/exclude
(not .gitignore, so nothing about them is committed). one_update_example.py now prints the
logits with p(target) and -ln p per position (loss = their mean) and repeats the update
with the real train_step: identical loss, grad norm and weights.
Packaging dry run (no upload) into the session scratchpad, baseline = runs/a1-baseline-laptop,
stand-in variant = runs/laptop-baseline: all checks passed in ~2 s (checkpoint fields,
hashes, saved source, CPU load + generation), 42 files; packaged tests pass against both
saved sources (6 passed each).

**Found:** the package would publish run.json's resolved data path (home folder) and, for
the old laptop run, data-meta.json paths too. The GSC run.json will contain the GSC
data path (/cl_tmp/<username>/...).

**Decided and why:** Interview preparation is personal and stays out of the repository.

## 2026-11-21 – 2026-12-10 – Planning chat (claude.ai)

Repository setup, Step 1 concepts, compute estimates, GSC logistics and the ablation
discussion took place in a separate claude.ai chat. Summary: notes/chat-claude-ai.md.

## 2026-12-10 – Step 5 ablation: per-head MLP (head_mlp_ratio)

**Asked:** Implement the per-head MLP decided in the planning chat (o' = o + W2_h act(W1_h o),
D → rD → D, r = 2, W2 = 0 at init, Config field head_mlp_ratio, default 0 = baseline);
explain the options first. Granted a CLAUDE.md exception for the minimal pass-through in
helpers/infrastructure.py (recorded in CLAUDE.md).

**Agent explained:** placement between `weights @ v` and the head merge (before: acts on
single values; after self.out: no longer per head); einsum and broadcasting `@` give the
same result; with W2 = 0 the output is bitwise unchanged, W2 learns from step 1, W1 gets
exactly zero gradient at step 1 (W1 must not also be zero, act(0) = 0); 3-D weights fall
into the trainer's weight-decay group (ndim ≥ 2); new weights are created with torch.zeros
(no random draws) and W1 is drawn after the baseline init, so the baseline weights are
identical; extra parameters 2·r·D²·H per layer; extra activations ≈ 1.3 GB (final config).
Worked example (B=1, T=4, C=4, H=2, r=2): head outputs from the attention example; head 0
gets z·tanh(z/2), head 1 (W2 = 0) unchanged; per position only.

**Decided and why:** einsum (the shared head index is explicit); W1 drawn from the global
generator after the existing init (no extra state, depends on --seed like everything else);
W1 std 0.02 (consistent); names head_mlp_in/head_mlp_out; activation selected inline in
Attention. GSC baseline runtime 16,598 s (4.61 h) against the 6 h job limit.

**Implemented:** Config.head_mlp_ratio (≥ 0 check); Attention.__init__/forward step 7b;
GPT.__init__ draws head_mlp_in last; infrastructure.py DEFAULTS + Config key tuple
(CLI flag --head-mlp-ratio). Tests: test_model_is_causal parametrized over ratio 0 and 2;
test_head_mlp_with_zero_output_weights_matches_baseline;
test_head_mlp_keeps_baseline_init_and_adds_expected_parameters. 13 passed. Mutations:
missing residual → zero-W2 test fails; branch reads mirrored positions (flip over T) →
causal[2] fails; random init in Attention.__init__ and weights shared across heads →
init/parameter test fails.

**Results:** Laptop config, CPU, 4 threads. New code with ratio 0 reproduces the old
laptop-baseline bit for bit at every step. Variant: 983,680 vs 950,912 parameters (+3.4 %);
step-1 loss identical, grad norm differs in the 6th digit (W2 gradient in the global
norm), losses differ from step 2. Val loss at 500: 6.8299 vs 6.8466 (bpb 2.5922 vs
2.5986); 8.5 s vs 8.0 s. Final config: 28,844,544 vs 27,795,968 parameters (+3.8 %); MPS
0.90 vs 0.86 s/step (+4.7 %), driver memory +1.0 GiB. GSC estimate ≈ 4.8 h.

**Result (2026-12-11), full variant run on the laptop:** runs/a1-variant-laptop (final.json,
--head-mlp-ratio 2, mps) finished (exit 0) after 8.58 h (base 8.08 h, +6 %), step 30518,
500,006,912 tokens. Best = final step: val loss 3.2438 vs 3.2567, val bpb **1.3406 vs
1.3460 (−0.0053)**. Gap: −0.006 bpb at 1k, ≈ 0 at 2k–3k, then consistently negative and
growing to ≈ −0.005 from 20k on. Clipping 90 steps in both; median grad norm after 10k
0.416 vs 0.43. Caveats: one seed per model; +3.8 % parameters, and a rough Kaplan-style
estimate (L ∝ N^−0.076, non-embedding +4.1 %) would attribute ≈ −0.01 nats to size alone,
so the effect beyond parameter count is uncertain.

## 2026-12-11 – GSC results: baseline vs per-head MLP

**GSC runs (RTX 2080 Ti, float32), both complete (step 30518, 500,006,912 tokens):**
baseline best val loss 3.2535, bpb **1.3446**, 4.61 h, 27,795,968 parameters, 89 clipped steps;
variant (head_mlp_ratio 2) val loss 3.2447, bpb **1.3410 (−0.0036)**, 4.71 h (+2.1 %),
28,844,544 parameters (+3.8 %), 88 clipped steps. Best checkpoint = final step in both.
Step-0 val loss identical (8.417504107530046), as designed. Gap ≈ 0 around 2k–3k steps,
negative at every evaluation from 5k on, ≈ −0.0036 from 20k on.
Laptop pair (MPS): −0.0053. Same model across devices differs by 0.0013 (baseline) and
0.0004 (variant) bpb: hardware nondeterminism alone, same init and data order (not seed
noise). comparison.png made with `tools.py plot-runs`; at full scale the curves overlap.
Difference plot: comparison-difference.png (Δ val bpb, variant − baseline, over training
tokens, GSC and laptop pairs), made by plot_difference.py (command in its docstring).
Both pairs: dip at 16M tokens, ≈ 0 at 33–66M, then below 0 from ≈ 80M tokens on.

## 2026-12-11 – Test selection and bug demonstration

**Asked:** Are 7 tests with Catches/Misses comments sufficient? Are the tests uploaded?

**Agent explained:** The tests meet the requirements (beyond the supplied shape/finite/runs
checks), but the bug demonstration and explanations were missing. The assignment asks for
three tests. test_student.py IS uploaded to Hugging Face (package tests/, hashed in
the manifest): tests can change after training (not part of the run source hashes),
but must be final before packaging so HF and GitHub agree.

**Decided:** Graded tests: test_model_is_causal (ratio 0 and 2),
test_targets_are_next_tokens, test_head_mlp_keeps_baseline_init_and_adds_expected_parameters.
Bug demonstration: reversed causal mask.

**Done:** assignment1/bug-demo/ with bug.diff (triu(diagonal=1) → tril(diagonal=-1)),
test-fail.txt (2 failed: "position 0 not seen later") and test-pass.txt (2 passed);
model.py restored byte-identical to the commit. Targets test mutations verified (swap, no
shift, shift by two, batch slicing: all caught). assignment1/tests/EXPLANATIONS.md:
behaviour, input, expected result, bugs caught, missed, for each of the three, plus the
demo and the four additional tests. Full suite: 13 passed.
Follow-up: removed test_block_is_identity_when_output_projections_are_zero and
test_block_gated_ffn_worked_example (user's choice). EXPLANATIONS.md now also explains the
two additional tests (attention worked example; zero-W2 identity). Attention example
mutations: head split, merge, reversed mask, diagonal masked, sqrt(C), softmax axis, RoPE
missing, RoPE on v all caught; q/k swap and skipped self.out missed (docstring updated).
Bug-demo outputs regenerated against the final test file. Suite: 10 passed.

## 2026-12-11 – Packaging and upload (on GSC)

**Asked:** What the package contains; how Hugging Face and GitHub are linked (GitHub
rename to llm-assignment); whether commits after the upload are allowed.

**Agent explained:** The package holds both runs (best.pt with 7 fields, run.json,
data-meta.json, tokenizer, metrics, environment, saved source), test_student.py, README and
manifest; the GSC username appears in the paths in run.json/data-meta.json. No technical
link to GitHub: manifest records the GSC checkout commit; GitHub holds the receipt and the
link. A GitHub rename is harmless (do it before emailing); the manifest commit must be
pushed and history not rewritten; after the upload, change docs/report freely but not the
packaged code or tests.

**Done (by me on GSC):** git pull, commit of the prepare sbatch files, package, upload.
Receipt assignment1/a1-receipt.json: repo martina-blank/llm-assignment1, revision
9cb2710e2b54bbcb8ba64adbfb1b9e1e15b00517, manifest sha256 e02f8057…680d8e (fields checked).
README drafted (repository root): HF link + full revision, results table, layout, commands
to reproduce (data, tests, laptop, GSC, plots, using the uploaded models). Report path left
as a placeholder. `submission check` passed on GSC (run by me).

## 2026-12-11 – Report skeleton

**Asked:** File format for the report; then a LaTeX skeleton.
**Agent proposed:** LaTeX → PDF (page limit checkable, pdflatex installed, source in git),
vector figures. **Decided:** yes.
**Done:** practicals/report/: report.tex (sections: data and tokenizer, model and training,
modification, results with table and two figures, agent use and sources), comparison.pdf
(supplied plot-runs) and comparison-difference.pdf (plot_difference.py), .gitignore for
LaTeX build files. Factual parts drafted; split rationale, expected effect, conclusion,
agent use and name left as red TODO boxes with hints (\TODOfalse hides them). Compiles to
2 pages with about a quarter page free.

## 2026-12-12 – Report table; wrap-up

**Asked:** Add the two full MacBook runs to the results table (nothing else); list what is
still open.
**Done:** Two rows (bpb 1.3460 / 1.3406, 8.08 h / 8.58 h, M5 Pro MPS); caption adapted to
four runs, bold = better model per device. The 3-page overflow at that point came from the
restructured text, not the rows (checked without them); I finished the report myself:
2 pages, no TODOs.

## 2026-12-12 – Per-head MLP explain-back

**My answers (summary):** (1) zero W2 starts the variant as the baseline function;
(2) einsum: named indices, d is summed, result b,h,t,f; (3) chain rule for
o' = o + W2 act(W1 o): dL/dW1 ∝ W2 → 0 at step 1, dL/dW2 ∝ act(W1 o) ≠ 0; Adam moments zero,
so no W1 update in step 1; W1 learns from step 2; W1 = W2 = 0 would never move
(silu(0) = 0); (4) step-1 loss identical because the function is identical; (5) the
zero-W2 test misses the position flip because the branch is multiplied by 0;
test_model_is_causal[2] catches it because all weights (incl. W2) are redrawn.
**Gaps pointed out:** (1) the question was about drawing W1 inside Attention.__init__: it
shifts the random stream, so all baseline weights differ (caught by the init test);
W2 moves at step 1 regardless, not "only if it improves the loss". (2) Indices kept in
the output (h) are not summed: per-head weights; "df" without h would share them.
(3) Shapes: dL/dW1 = [act'(α) ⊙ (W2ᵀ g)] oᵀ; decoupled weight decay still shrinks W1 by
(1 − lr·λ) in step 1. (4) Grad norm differs at step 1: one global norm, W2's gradient adds
to identical shared gradients; losses separate from step 2 because W2 ≠ 0.
(5) Leak direction: position T−1−t reads position t; only the ratio-2 case can catch it.

README: report placeholder replaced by practicals/report/report.pdf (+ .tex); plot section updated to the relabelled plot_difference.py (MacBook pair, "ablation minus baseline") and the PDF outputs used in the report.

## 2026-12-12 – Repository restructuring

Moved notes/ → assignment1/notes/, prepare-final.sbatch, prepare-encode.sbatch and
plot_difference.py → assignment1/ (gpu-check.sbatch stays, setup.md refers to it). The
sbatch scripts use paths relative to the submit directory, so they still work when
submitted from practicals/ (`sbatch assignment1/prepare-final.sbatch`). Updated: README
(layout, data and plot commands), CLAUDE.md (log path), .git/info/exclude (interview files
stay local), sys.path in notes/one_update_example.py, usage line in plot_difference.py.
The report still names notes/agent-log.md (left unchanged as instructed).
Report: notes paths updated to assignment1/notes/ (line 172); recompiled, still 2 pages, no overfull boxes.
Moved report/ → assignment1/report/ (compiles unchanged, 2 pages). PNG plots had been deleted by me; README now links the PDFs in assignment1/report/ and the plot commands write there. plot_difference.py usage line updated.
