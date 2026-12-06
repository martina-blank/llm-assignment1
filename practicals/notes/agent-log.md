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
