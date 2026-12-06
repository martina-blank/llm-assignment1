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
