# Reading — Homework 2 (Transformers)

Review these before starting. The lecture deck (`Session_05_Transformers.pdf`) is the
primary reference; the resources below are the best visual explainers of the same
ideas. **Watch or read at least one before Part 2 (Attention).**

- **The Illustrated Transformer** — Jay Alammar
  <https://jalammar.github.io/illustrated-transformer/>
  The clearest picture-by-picture walkthrough of queries/keys/values, self-attention,
  multi-head attention, and the encoder/decoder stack. *(CC BY-NC-SA 4.0)*

- **Attention in transformers, step-by-step** — 3Blue1Brown
  <https://www.3blue1brown.com/lessons/attention>
  An animated, geometric build-up of what attention actually computes. Start here if
  you like intuition before equations.

- **The Animated Transformer** — Praveen Sampath
  <https://prvnsmpth.github.io/animated-transformer/>
  An interactive animation of data flowing through a Transformer block.

- **BertViz** — Jesse Vig (attention-matrix visualization on a real model)
  <https://github.com/jessevig/bertviz>
  See real learned attention matrices, the same object you plot in Part 2.

### Optional, deeper
- **"TinyStories: How Small Can Language Models Be and Still Speak Coherent English?"**
  (Eldan & Li, 2023) — the dataset you train on, and why small models write coherent
  stories on it <https://arxiv.org/abs/2305.07759>
- **"Attention Is All You Need"** (Vaswani et al., 2017) — the original paper
  <https://arxiv.org/abs/1706.03762>
- **Let's build GPT: from scratch, in code** — Andrej Karpathy
  <https://www.youtube.com/watch?v=kCc8FmEb1nY>
  A from-scratch nanoGPT build on Shakespeare text — closely mirrors the Transformer
  you build in Parts 2–4 (his version is character-level; the architecture is identical).
