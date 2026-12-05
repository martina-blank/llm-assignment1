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
