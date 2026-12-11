# Student tests: explanations and bug demonstration

The three tests are in `test_student.py`. Run them from `practicals/`:

```sh
python -m pytest assignment1/tests/test_student.py -q \
  -k "test_model_is_causal or test_targets_are_next_tokens or test_head_mlp_keeps_baseline_init"
```

The supplied tests only check shapes, a finite loss and that one training step runs.
Their own docstring says that they "do not establish causal masking, target alignment
or correct updates". Tests 1 and 2 cover the first two gaps. Test 3 covers the
modification.

"Verified" below means that the bug was inserted into a copy of the code and the test
failed.

## 1. `test_model_is_causal` (parametrized: baseline and per-head MLP variant)

**Behaviour:** the logits at positions before t do not depend on the token at position t.
The logits at positions after t do depend on it.

**Input:** the whole model (2 layers, width 16, 2 heads, vocabulary 32), with
`head_mlp_ratio` 0 (baseline) and 2 (variant). All weights are redrawn from N(0, 0.3²),
so a leak cannot hide at the 0.02 initialisation scale. This also makes the variant's
zero-initialised W2 nonzero, so the per-head MLP is active. B = 2, T = 8 random token IDs.
For each t, only the token at t is changed (+1 mod 32).

**Expected result:**
- **Positions < t:** unchanged (tolerance 1e-5). The mask sets the scores for later keys
  to −inf, so their softmax weights are exactly 0, and every other operation works on
  one position only.
- **Positions > t:** changed by more than 0.01, because they attend to position t. Position
  t itself always changes through its own embedding, so the check uses only positions
  after t. Otherwise a model without context would pass.

**Bugs caught:**
- missing or reversed mask (see the bug demonstration);
- a head split that mixes tokens (`reshape(B, H, T, D)` without the transpose);
- attention restricted to the diagonal, i.e. no context (verified);
- in the variant, a per-head MLP that mixes positions (verified: the branch reading the
  head outputs in reversed position order).

**Missed:** bugs that stay causal and keep context, e.g. masking after the softmax (rows
no longer sum to 1), scaling by √C instead of √D, or wrong rotary positions. It also says
nothing about the loss.

## 2. `test_targets_are_next_tokens`

**Behaviour:** `make_targets` splits windows [B, T+1] so that the target at each position
is the token that follows the input token in the same window.

**Input:** two windows of consecutive integers, `[[0, 1, 2, 3, 4], [10, 11, 12, 13, 14]]`.
The values make the expected result readable.

**Expected result:** x = `[[0, 1, 2, 3], [10, 11, 12, 13]]` and
y = `[[1, 2, 3, 4], [11, 12, 13, 14]]`. That is, y[b, t] = x[b, t] + 1 here, and the two
rows stay separate.

**Bugs caught (all verified):**
- x and y swapped;
- no shift (y = x);
- shift by two;
- slicing the batch dimension instead of the time dimension.

**Missed:**
- dtype, device and input validation;
- whether the model uses the targets correctly (e.g. a second shift inside `GPT.forward`
  would not be detected here).

## 3. `test_head_mlp_keeps_baseline_init_and_adds_expected_parameters`

**Behaviour:** for the same seed, enabling the per-head MLP (`head_mlp_ratio = 2`)
1. leaves the initial value of every baseline parameter unchanged, bit for bit, and
2. adds exactly the new weights W1 [H, D, rD] and W2 [H, rD, D] in each layer.

Step 5 asks to keep the initial weights of unchanged parts the same, so that the
comparison isolates the modification.

**Input:** vocabulary 32, context 8, 2 layers, width 16, 2 heads, so D = 8 and r = 2.
Both models are built after `torch.manual_seed(0)`.

**Expected result:**
- **New keys:** exactly `blocks.{0,1}.attn.head_mlp_in` with shape (2, 8, 16) and
  `blocks.{0,1}.attn.head_mlp_out` with shape (2, 16, 8).
- **Parameter count:** larger by 2 · (2·r·D²·H) = 2 · 512 = 1024.
- **Baseline tensors:** every other tensor is `torch.equal` to the baseline's.

This holds because the new weights are created with `torch.zeros`, which draws no random
numbers, and W1 is drawn only after all baseline weights.

**Bugs caught:**
- random initialisation inside `Attention.__init__`, which shifts the random stream for
  every later baseline weight (verified);
- weights shared across heads (shape [1, D, rD]; verified);
- by construction, also: a wrong hidden size (r·C instead of r·D), an added bias, or using
  `nn.Linear`, whose constructor draws random numbers.

**Missed:** everything in the forward pass. The branch could compute something wrong
without failing this test. That is covered by test 1 (variant case) and by the
additional zero-W2 test.

## Bug demonstration: reversed causal mask (test 1)

Files are in `assignment1/bug-demo/`:
- **`bug.diff`:** the bug, as a diff against the committed code. In `Attention.forward`,
  `torch.triu(..., diagonal=1)` (mask keys j > i) is replaced by
  `torch.tril(..., diagonal=-1)` (mask keys j < i). Each position then attends only to
  itself and the future.
- **`test-fail.txt`:** with the bug, both cases fail:
  `AssertionError: position 0 not seen later`. Changing token 0 no longer affects any
  later position; the maximum difference is exactly 0. (Had the loop continued, t = 1
  would fail the other assertion, "leaks backwards", because position 0 now sees token 1.)
- **`test-pass.txt`:** after restoring `triu(..., diagonal=1)` (the committed code), both
  cases pass.

Command used for both outputs:

```sh
python -m pytest "assignment1/tests/test_student.py::test_model_is_causal" -q -p no:cacheprovider --tb=short
```

## Additional tests

`test_student.py` contains two more tests in the same style. They are not among the
three tests above.

### A. `test_attention_worked_example`

**Behaviour:** `Attention.forward` produces the hand-computed output on a small example.

**Input:**
- B = 1, T = 4, C = 4, H = 2, so D = 2.
- `qkv` is three stacked identity matrices (q = k = v = x), and `out` is the identity.
- With D = 2 there is one rotary frequency (θ = 1), so position t is rotated by t radians.
- Head 0 sees channels 0–1, head 1 sees channels 2–3.

```
x = [[2, 0, 0, 2],    t = 0
     [0, 2, 2, 0],    t = 1
     [2, 2, 0, 0],    t = 2
     [0, 0, 2, 2]]    t = 3
```

**Expected result:**
- **Row t = 0:** equals x[0], because position 0 can only attend to itself.
- **Head 0, t = 3:** the query slice is (0, 0), so all scores are 0 and the weights are
  uniform over the 4 visible positions. Output: the mean (1, 1).
- **Head 1, t = 2:** the query slice is (0, 0), so the weights are uniform over positions
  0–2. Output: (2/3, 2/3).
- **Head 1, t = 1:**
  - The query is q = R(1)·(2, 0) = (2 cos 1, 2 sin 1). The keys are k₀ = (0, 2) and k₁ = q.
  - The scores are s₁₀ = 4 sin 1/√2 and s₁₁ = 4/√2.
  - The weight on position 0 is w₀ = 1/(1 + exp((4/√2)(1 − sin 1))) ≈ 0.390.
  - Output: w₀·(0, 2) + (1 − w₀)·(2, 0) ≈ (1.221, 0.779).
- **Full table:** the complete 4 × 4 output from the worked example is also compared, to
  3 decimals.

**Bugs caught (all verified):**
- a head split that mixes tokens (`reshape(B, H, T, D)` without the transpose);
- merging the heads without the transpose;
- a reversed mask;
- a mask that also hides the diagonal;
- scaling by √C instead of √D;
- softmax over the query axis instead of the key axis;
- missing rotary positions;
- rotary positions also applied to v.

**Missed (verified where marked):**
- the order of q, k and v in the `qkv` split (identical weights; verified);
- skipping `self.out` (identity here; verified);
- bugs that mix batch elements (B = 1);
- mixed-precision behaviour.

### B. `test_head_mlp_with_zero_output_weights_matches_baseline`

**Behaviour:** with W2 = 0, the per-head MLP adds exactly zero. The variant then computes
the same function as the baseline.

**Input:**
- Baseline and variant (2 layers, width 16, 2 heads, vocabulary 32).
- The variant gets the baseline's weights via `load_state_dict(..., strict=False)`, so
  only `head_mlp_in` and `head_mlp_out` are its own.
- `head_mlp_out` (W2) is set to 0; `head_mlp_in` (W1) stays random, so the branch is
  still computed.
- B = 2, T = 8 random token IDs.

**Expected result:** the logits are bitwise equal (`torch.equal`). The branch adds
W2·act(W1·o) = 0, and o + 0 = o exactly in floating point. All other operations are the
same as in the baseline.

**Bugs caught:**
- a missing residual inside the branch, o' = W2·act(W1·o) instead of o + …, which makes
  the head outputs 0 (verified);
- any other change to the baseline path when the option is on.

**Missed:** bugs inside the branch, because they are multiplied by zero. For example, a
branch that mixes positions still passes (verified); test 1 catches it in the variant
case. The test also misses a wrong activation, or applying the branch after `self.out`.
