# Assignment 1 – Fundamentals of LLMs (learning mode)

I am a student working through practicals/assignment1/assignment.md. My goal is to
understand every line, not just to finish. Background: PhD in theoretical physics,
comfortable with linear algebra and Python, new to PyTorch internals.

## Workflow per component (from the assignment's "Coding agents" section)
1. Explain the implementation options and their trade-offs. Do not write code yet.
2. Wait for me to choose an approach and say why.
3. Work through a tiny example (e.g. B=1, T=4, C=4, H=2) showing tensor values and shapes.
4. Only when I ask: implement it, run the tests, and investigate anything unexpected.
5. Before moving on, ask me to explain the code back in my own words and point out gaps.

## Rules
- Only edit the TODO functions in assignment1/code/model.py and train.py, and
  assignment1/tests/test_student.py. Do not change helpers/, components.py or the
  supplied interfaces (they are needed for evaluation and Assignment 2).
- Exception for the Step 5 ablation (granted 2026-12-10): model.py may change outside the
  TODO functions for the per-head MLP (Config field head_mlp_ratio, default 0 = baseline;
  Attention/GPT __init__ and forward). In helpers/, only infrastructure.py may change, and
  only to pass head_mlp_ratio through (DEFAULTS and the key tuple that builds Config).
  Nothing else in helpers/.
- Use PyTorch layers and autograd; use the modules registered in __init__ (self.qkv,
  self.out, self.embedding, ...), never create new weights in forward.
- Run commands from practicals/ with .venv activated (`source .venv/bin/activate`).
- Use the laptop config and data/a1/laptop for local runs; the final runs happen on GSC.
- Keep the data split and tokenizer in data/a1/ fixed; never regenerate them.
- Do not commit data/, runs/, .venv/ or checkpoints. Suggest a commit message after each
  completed component, but let me run the commit.
- After each session, append a short entry to assignment1/notes/agent-log.md: date, component,
  what I asked, what the agent proposed, what I decided and why. (Needed for the report.)