"""
hw2_tests.py — the ONE support file for Homework 2 (Transformers for NLP).

Like Homework 1, there is no separate utils module. This single file holds
everything the notebook needs besides your own code:

  1. DATA & TRAINING HELPERS used by the notebook
     (load_data, get_batch, get_batch_ff, train helpers, average_loss,
      generate, generate_ff, plot_loss_curve, plot_attention).
  2. SELF-CHECK unit tests for the functions/modules you implement
     (Tokenizer, perplexity, softmax, FeedForward, attention_scores,
      Head, Block, GPT).
  3. An ENVIRONMENT check (are the required packages importable?).

The file is intentionally large — by design, so the homework folder stays
minimal (the notebook, this file, requirements.txt, and the bundled dataset).

--------------------------------------------------------------------------------
USING THE HELPERS (inside the notebook)
--------------------------------------------------------------------------------
    from hw2_tests import load_data, get_batch, plot_loss_curve

--------------------------------------------------------------------------------
USING THE SELF-CHECKS (inside the notebook)
--------------------------------------------------------------------------------
    from hw2_tests import check_softmax
    check_softmax(softmax)          # pass YOUR function/class object

    from hw2_tests import run_all
    run_all(globals())              # runs every check, prints a summary

--------------------------------------------------------------------------------
DATASET
--------------------------------------------------------------------------------
TinyStories (Eldan & Li, 2023) — short, simple children's stories written with a
small vocabulary, bundled as data/input.txt (~10M characters). Used as a
WORD-level corpus: a token is a word or a punctuation mark (newlines become a
special <nl> token). We keep the most frequent `vocab_size` tokens and map
everything rarer to <unk>. Because the vocabulary and grammar are so simple, even
a small model learns to generate coherent little stories. Everything runs offline;
a GPU is recommended for the Transformer (CPU works but is slower).
"""
from __future__ import annotations

import math
import os
import re

try:
    import torch
except Exception:  # pragma: no cover
    torch = None
try:
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None


# ============================================================================
# 1. DATA & TRAINING HELPERS  (used by the notebook; you don't edit these)
# ----------------------------------------------------------------------------
# DATASET: TinyStories (~10M chars of simple children's stories), bundled as
# data/input.txt and treated as a WORD-level corpus. `tokenize` splits text into
# words + punctuation (newlines -> the <nl> token); `load_data` keeps the most
# frequent `vocab_size` tokens and maps the rest to <unk>.
# ============================================================================
def tokenize(text: str):
    """Split raw text into word/punctuation tokens (newline -> '<nl>')."""
    text = text.replace("\n", " <nl> ")
    text = re.sub(r'([.,;:!?()\[\]\-"])', r" \1 ", text)   # punctuation -> its own token
    return text.split()


def _detokenize(tokens):
    """Best-effort inverse of `tokenize`: join tokens back into readable text."""
    s = " ".join(tokens)
    s = s.replace(" <nl> ", "\n").replace("<nl>", "\n")
    s = re.sub(r'\s+([.,;:!?])', r"\1", s)     # no space before closing punctuation
    s = re.sub(r'([(\[])\s+', r"\1", s)        # no space after opening bracket
    return s


def load_data(vocab_size: int = 8000, split_frac: float = 0.9):
    """Load the WORD-level TinyStories corpus.

    Args:
        vocab_size: keep the `vocab_size - 1` most frequent tokens; everything
            rarer maps to <unk> (index 0). A larger vocabulary covers more words
            but makes the model's output layer bigger.
        split_frac: fraction of tokens used for training (the rest are validation).
    Returns a dict with:
        text        : the raw string.
        vocab       : list of the kept tokens (index 0 is '<unk>').
        vocab_size  : number of kept tokens V.
        stoi, itos  : token<->id lookup dicts.
        encode      : str  -> list[int]  (unknown tokens become <unk> = 0).
        decode      : list[int] -> str   (a readable de-tokenization).
        data        : 1-D LongTensor of every token id in the corpus.
        train_data  : the first `split_frac` of `data`.
        val_data    : the remaining tail of `data`.
    """
    from collections import Counter
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "data", "input.txt")
    if not os.path.exists(path):
        raise RuntimeError(f"dataset not found at {path}")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    tokens = tokenize(text)
    counts = Counter(tokens)
    # index 0 is reserved for <unk>; fill the rest with the most common tokens
    vocab = ["<unk>"] + [w for w, _ in counts.most_common(vocab_size - 1)]
    stoi = {w: i for i, w in enumerate(vocab)}
    itos = {i: w for i, w in enumerate(vocab)}

    def encode(s):
        return [stoi.get(w, 0) for w in tokenize(s)]

    def decode(ids):
        return _detokenize([itos[int(i)] for i in ids])

    data = torch.tensor([stoi.get(w, 0) for w in tokens], dtype=torch.long)
    n = int(split_frac * len(data))
    return {
        "text": text, "vocab": vocab, "vocab_size": len(vocab),
        "stoi": stoi, "itos": itos, "encode": encode, "decode": decode,
        "data": data, "train_data": data[:n], "val_data": data[n:],
    }


def get_device():
    """Return 'cuda' if a GPU is available, else 'cpu'. Use this everywhere so the
    same notebook runs fast on a GPU and still works on a laptop CPU."""
    return "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"


def get_batch(data, block_size: int, batch_size: int = 32, device: str = "cpu"):
    """Sample a batch of contiguous chunks for SEQUENCE modelling (the Transformer).

    Args:
        data: a 1-D LongTensor of token ids (e.g. train_data).
        block_size: context length T (how many tokens the model sees at once).
        batch_size: number of independent sequences B in the batch.
        device: where to place the batch ('cpu' or 'cuda').
    Returns:
        x: (B, T) inputs.
        y: (B, T) targets — x shifted left by one, so y[b, t] is the token that
           follows x[b, t]. Every position is a next-token prediction.
    """
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


def get_batch_ff(data, context: int, batch_size: int = 64, device: str = "cpu"):
    """Sample a batch for the FIXED-WINDOW feedforward LM (Part 1).

    Args:
        data: a 1-D LongTensor of token ids.
        context: number of previous characters the model conditions on.
        batch_size: number of examples B.
        device: where to place the batch ('cpu' or 'cuda').
    Returns:
        x: (B, context) the previous `context` characters.
        y: (B,)         the single next character to predict.
    """
    ix = torch.randint(len(data) - context - 1, (batch_size,))
    x = torch.stack([data[i:i + context] for i in ix])
    y = torch.stack([data[i + context] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def average_loss(model, sample_batch, vocab_size: int, batches: int = 50):
    """Mean cross-entropy of `model` over `batches` freshly-sampled batches.

    `sample_batch` is a zero-argument callable returning (x, y) — e.g.
    `lambda: get_batch(val_data, block_size=32, batch_size=64)`. Uses PyTorch's
    cross-entropy internally (an evaluation utility — your own cross_entropy_loss
    is what you train with). Handy for reporting validation loss/perplexity.
    """
    import torch.nn.functional as F
    model.eval()
    tot = 0.0
    for _ in range(batches):
        x, y = sample_batch()
        logits = model(x)
        tot += F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1)).item()
    model.train()
    return tot / batches


@torch.no_grad()
def generate(model, idx, max_new_tokens: int, block_size: int):
    """Autoregressively sample from a Transformer (the "iterative generation" loop).

    Args:
        model: a GPT-style model mapping (B, T) ids -> (B, T, vocab) logits.
        idx: (B, T0) LongTensor of seed context (may be a single token).
        max_new_tokens: how many new tokens to append.
        block_size: the model's maximum context length (crop to the last
            block_size tokens each step).
    Returns:
        (B, T0 + max_new_tokens) LongTensor.
    """
    model.eval()
    idx = idx.to(next(model.parameters()).device)   # follow the model onto GPU/CPU
    for _ in range(max_new_tokens):
        logits = model(idx[:, -block_size:])[:, -1, :]      # (B, vocab)
        probs = torch.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)        # (B, 1)
        idx = torch.cat([idx, nxt], dim=1)
    return idx


@torch.no_grad()
def generate_ff(model, data_dict, context: int, max_new_tokens: int,
                prompt: str = "\n"):
    """Autoregressively sample from the fixed-window feedforward LM.

    Feeds the last `context` characters, samples the next one, and repeats.
    Returns the generated string (including the prompt).
    """
    model.eval()
    device = next(model.parameters()).device
    encode, decode = data_dict["encode"], data_dict["decode"]
    ids = encode(prompt)
    for _ in range(max_new_tokens):
        window = ids[-context:]
        if len(window) < context:                # left-pad short seeds with 0
            window = [0] * (context - len(window)) + window
        x = torch.tensor([window], dtype=torch.long, device=device)
        logits = model(x)[0]                      # (vocab,)
        probs = torch.softmax(logits, dim=-1)
        nxt = int(torch.multinomial(probs, num_samples=1))
        ids.append(nxt)
    return decode(ids)


def plot_loss_curve(history, title: str = "Training loss"):
    """history: a list of per-step losses, or a dict label -> list."""
    if plt is None:
        print("matplotlib not available")
        return
    plt.figure(figsize=(6, 4))
    if isinstance(history, dict):
        for label, vals in history.items():
            plt.plot(vals, label=str(label))
        plt.legend()
    else:
        plt.plot(history)
    plt.xlabel("step"); plt.ylabel("loss"); plt.title(title)
    plt.grid(alpha=0.3); plt.show()


def plot_attention(head, data_dict, sentence: str):
    """Run a single attention `head` on `sentence` and heat-map its attention matrix.

    After a forward pass your Head should store the softmax weights on
    `head.attn` (shape (B, T, T)); this reads them back. Row t shows how much
    position t attends to each earlier position (a causal head is lower-triangular).
    """
    if plt is None:
        print("matplotlib not available")
        return
    import torch.nn as nn
    encode = data_dict["encode"]
    try:
        device = next(head.parameters()).device
    except StopIteration:
        device = "cpu"
    ids = torch.tensor([encode(sentence)], dtype=torch.long, device=device)
    # Embed the characters so the head has vectors to attend over. We use a
    # throwaway random embedding just for visualization.
    T = ids.shape[1]
    n_embd = head.key.in_features if hasattr(head, "key") else 16
    torch.manual_seed(0)
    emb = nn.Embedding(data_dict["vocab_size"], n_embd).to(device)
    x = emb(ids)
    head.eval()
    with torch.no_grad():
        head(x)
    attn = getattr(head, "attn", None)
    if attn is None:
        print("head has no .attn attribute — store the softmax weights on "
              "self.attn inside Head.forward to visualize them.")
        return
    A = attn[0].detach().cpu().numpy()
    fig, ax = plt.subplots(figsize=(6, 5.5))
    im = ax.imshow(A, cmap="viridis")
    ticks = list(range(T))
    labels = [data_dict["itos"][int(i)].replace("<nl>", "\\n") for i in ids[0].tolist()]
    ax.set_xticks(ticks); ax.set_xticklabels(labels, fontsize=8, rotation=90)
    ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("attends to (key)"); ax.set_ylabel("query position")
    ax.set_title("Attention weights")
    fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout(); plt.show()


# ============================================================================
# 2. SELF-CHECKS  (the pieces you implement)
# ============================================================================
GREEN, RED, YELLOW, RESET = "\033[92m", "\033[91m", "\033[93m", "\033[0m"


def _result(name, ok, msg=""):
    tag = f"{GREEN}PASS{RESET}" if ok else f"{RED}FAIL{RESET}"
    print(f"[{tag}] {name}" + (f"  -> {msg}" if msg else ""))
    return ok


def _guard(name, fn):
    if fn is None:
        _result(name, False, "not found — did you define it?")
        return False
    return True


def _close(a, b, tol=1e-4):
    return torch.allclose(torch.as_tensor(a, dtype=torch.float32),
                          torch.as_tensor(b, dtype=torch.float32), atol=tol)


def check_tokenizer(Tokenizer):
    name = "Tokenizer"
    if not _guard(name, Tokenizer):
        return False
    try:
        toy = "the cat sat on the mat . the cat ran ."
        tk = Tokenizer(toy, vocab_size=50)
        if not (hasattr(tk, "stoi") and hasattr(tk, "itos") and hasattr(tk, "vocab")):
            return _result(name, False, "needs self.vocab, self.stoi and self.itos")
        if tk.vocab[0] != "<unk>":
            return _result(name, False, "vocab[0] should be '<unk>' (id 0)")
        ids = tk.encode("the cat")
        if [tk.itos[int(i)] for i in ids] != ["the", "cat"]:
            return _result(name, False, "encode('the cat') did not map to the ids for 'the','cat'")
        if list(tk.encode("zzzznotaword")) != [0]:
            return _result(name, False, "an unknown word should encode to <unk> (id 0)")
        if tk.decode(tk.encode("the cat sat")) != "the cat sat":
            return _result(name, False, "decode(encode(x)) should round-trip known words")
        return _result(name, True)
    except NotImplementedError:
        return _result(name, False, "still a TODO stub")
    except Exception as e:  # noqa
        return _result(name, False, f"raised {type(e).__name__}: {e}")


def check_perplexity(perplexity):
    name = "perplexity"
    if not _guard(name, perplexity):
        return False
    try:
        if not math.isclose(float(perplexity(0.0)), 1.0, abs_tol=1e-6):
            return _result(name, False, f"perplexity(0) should be 1, got {float(perplexity(0.0))}")
        if not math.isclose(float(perplexity(math.log(5))), 5.0, abs_tol=1e-4):
            return _result(name, False, "perplexity(log 5) should be 5 (perplexity = exp(loss))")
        return _result(name, True)
    except NotImplementedError:
        return _result(name, False, "still a TODO stub")
    except Exception as e:  # noqa
        return _result(name, False, f"raised {type(e).__name__}: {e}")


def check_softmax(softmax):
    name = "softmax"
    if not _guard(name, softmax):
        return False
    try:
        z = torch.tensor([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]])
        out = softmax(z, dim=-1)
        if tuple(out.shape) != (2, 3):
            return _result(name, False, f"shape {tuple(out.shape)} != (2, 3)")
        if not _close(out.sum(dim=-1), torch.ones(2)):
            return _result(name, False, "each row must sum to 1")
        if not _close(out, torch.softmax(z, dim=-1)):
            return _result(name, False, "values differ from the reference softmax")
        big = softmax(torch.tensor([[1000.0, 1001.0, 1002.0]]), dim=-1)  # must not overflow
        if torch.isnan(big).any():
            return _result(name, False, "overflows for large inputs — subtract the max first")
        return _result(name, True)
    except NotImplementedError:
        return _result(name, False, "still a TODO stub")
    except Exception as e:  # noqa
        return _result(name, False, f"raised {type(e).__name__}: {e}")


def check_feedforward(FeedForward):
    name = "FeedForward"
    if not _guard(name, FeedForward):
        return False
    try:
        import torch.nn as nn
        m = FeedForward(4, 16, 8)                 # in_dim=4, hidden=16, out_dim=8
        if not isinstance(m, nn.Module):
            return _result(name, False, "should subclass torch.nn.Module")
        out2 = m(torch.randn(3, 4))               # flat batch (B, in_dim)
        if tuple(out2.shape) != (3, 8):
            return _result(name, False, f"on (3, 4) got {tuple(out2.shape)}, expected (3, 8)")
        out3 = m(torch.randn(2, 5, 4))            # sequence (B, T, in_dim)
        if tuple(out3.shape) != (2, 5, 8):
            return _result(name, False, f"on (2, 5, 4) got {tuple(out3.shape)}, expected (2, 5, 8)")
        return _result(name, True)
    except NotImplementedError:
        return _result(name, False, "still a TODO stub")
    except Exception as e:  # noqa
        return _result(name, False, f"raised {type(e).__name__}: {e}")


def check_attention_scores(attention_scores):
    name = "attention_scores"
    if not _guard(name, attention_scores):
        return False
    try:
        torch.manual_seed(0)
        q = torch.randn(2, 3, 4)
        k = torch.randn(2, 3, 4)
        out = attention_scores(q, k)
        if tuple(out.shape) != (2, 3, 3):
            return _result(name, False, f"shape {tuple(out.shape)} != (2, 3, 3) = (B, T, T)")
        exp = q @ k.transpose(-2, -1) / math.sqrt(4)
        if not _close(out, exp):
            return _result(name, False, "values off — expected q @ k^T / sqrt(head_size)")
        return _result(name, True)
    except NotImplementedError:
        return _result(name, False, "still a TODO stub")
    except Exception as e:  # noqa
        return _result(name, False, f"raised {type(e).__name__}: {e}")


def check_head(Head):
    name = "Head"
    if not _guard(name, Head):
        return False
    try:
        import torch.nn as nn
        torch.manual_seed(0)
        h = Head(n_embd=8, head_size=8, block_size=4)
        if not isinstance(h, nn.Module):
            return _result(name, False, "should subclass torch.nn.Module")
        x = torch.randn(2, 4, 8)
        out = h(x)
        if tuple(out.shape) != (2, 4, 8):
            return _result(name, False, f"forward shape {tuple(out.shape)} != (2, 4, 8) = (B, T, head_size)")
        # causality: changing a FUTURE token must not change earlier outputs
        x2 = x.clone()
        x2[:, 3, :] = torch.randn(2, 8)
        out2 = h(x2)
        if not _close(out[:, :3], out2[:, :3], tol=1e-4):
            return _result(name, False, "not causal — output at position t changed when a "
                                        "LATER token changed (apply the triangular mask)")
        return _result(name, True)
    except NotImplementedError:
        return _result(name, False, "still a TODO stub")
    except Exception as e:  # noqa
        return _result(name, False, f"raised {type(e).__name__}: {e}")


def check_block(Block):
    name = "Block"
    if not _guard(name, Block):
        return False
    try:
        import torch.nn as nn
        b = Block(n_embd=8, block_size=4)
        if not isinstance(b, nn.Module):
            return _result(name, False, "should subclass torch.nn.Module")
        x = torch.randn(2, 4, 8)
        out = b(x)
        if tuple(out.shape) != (2, 4, 8):
            return _result(name, False, f"forward shape {tuple(out.shape)} != input (2, 4, 8)")
        if _close(out, x, tol=1e-6):
            return _result(name, False, "output equals input — the sublayers aren't doing anything")
        return _result(name, True)
    except NotImplementedError:
        return _result(name, False, "still a TODO stub")
    except Exception as e:  # noqa
        return _result(name, False, f"raised {type(e).__name__}: {e}")


def check_gpt(GPT):
    name = "GPT"
    if not _guard(name, GPT):
        return False
    try:
        import torch.nn as nn
        m = GPT(vocab_size=20, block_size=4, n_embd=8, n_layer=2)
        if not isinstance(m, nn.Module):
            return _result(name, False, "should subclass torch.nn.Module")
        idx = torch.randint(0, 20, (2, 4))
        out = m(idx)
        if tuple(out.shape) != (2, 4, 20):
            return _result(name, False, f"forward shape {tuple(out.shape)} != (2, 4, 20) = (B, T, vocab)")
        return _result(name, True)
    except NotImplementedError:
        return _result(name, False, "still a TODO stub")
    except Exception as e:  # noqa
        return _result(name, False, f"raised {type(e).__name__}: {e}")


_REGISTRY = {
    "Tokenizer": check_tokenizer,
    "perplexity": check_perplexity,
    "softmax": check_softmax,
    "FeedForward": check_feedforward,
    "attention_scores": check_attention_scores,
    "Head": check_head,
    "Block": check_block,
    "GPT": check_gpt,
}


def run_all(namespace):
    """Pass `globals()` from the notebook. Looks up each expected function/class
    by name, runs its check, and prints a summary."""
    if torch is None:
        print("PyTorch is not installed — run the install cell at the top of the "
              "notebook, then restart the kernel.")
        return False
    print("Running Homework 2 self-checks...\n")
    passed = 0
    for fn_name, checker in _REGISTRY.items():
        fn = namespace.get(fn_name, None)
        if checker(fn):
            passed += 1
    total = len(_REGISTRY)
    bar = GREEN if passed == total else YELLOW
    print(f"\n{bar}{passed}/{total} checks passed{RESET}")
    return passed == total


# ============================================================================
# 3. ENVIRONMENT CHECK
# ============================================================================
def check_environment():
    """Print which required packages are importable. Returns True if all present."""
    import importlib
    ok = True
    for name in ["numpy", "matplotlib", "torch"]:
        try:
            m = importlib.import_module(name)
            print(f"OK  {name:12s} {getattr(m, '__version__', '')}")
        except ImportError:
            print(f"MISSING  {name}  <- run the install cell at the top of the notebook")
            ok = False
    return ok


# ============================================================================
# 4. YOUR PART 4 SUBMISSION
# ============================================================================
# seed_everything() ties your training run to your name; make_submission()
# bundles your trained model into the file you upload to the Google Form.

import hashlib

_CERT_KIND = "hw2_transformer_certificate"
_CERT_VERSION = 1


def name_to_seed(name: str) -> int:
    """Deterministic, cross-platform seed derived from a student's name.

    Uses SHA-256 (NOT Python's built-in hash(), which is randomized per process)
    so the same name always yields the same seed on every machine.
    """
    key = " ".join(str(name).strip().lower().split()).encode("utf-8")
    return int(hashlib.sha256(key).hexdigest(), 16) % (2**31 - 1)


def seed_everything(name_or_seed) -> int:
    """Seed Python/NumPy/PyTorch from a student's NAME (or an explicit int).

    Call this ONCE, before you build and train your Transformer, so your run —
    weight initialisation and batch sampling — is tied to your name. Returns the
    integer seed actually used.
    """
    import random
    seed = name_to_seed(name_or_seed) if isinstance(name_or_seed, str) else int(name_or_seed)
    random.seed(seed)
    try:
        import numpy as _np
        _np.random.seed(seed % (2**32))
    except Exception:
        pass
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    return seed


def _slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")
    return s or "student"


def _weights_fingerprint(state_dict) -> str:
    """Short, order-independent hash of the weight values — a compact id for your model."""
    h = hashlib.sha256()
    for k in sorted(state_dict):
        t = state_dict[k]
        h.update(k.encode("utf-8"))
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def make_submission(model, name: str, config: dict, val_perplexity=None,
                    sample: str | None = None, out_dir: str = "."):
    """Write your Part 4 submission file (the one you upload to the Google Form).

    Args:
        model: your TRAINED GPT.
        name: your full name (the same one you passed to seed_everything).
        config: dict(vocab_size=, block_size=, n_embd=, n_layer=) — the values used
            to build your model (saved alongside the weights).
        val_perplexity: your validation perplexity (recorded for reference).
        sample: a short generated story to include.
        out_dir: where to write the file.
    Returns the path to the written file.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required to make a submission.")
    seed = name_to_seed(name)
    # float16 halves the file size and is plenty precise for a perplexity check.
    sd = {k: (v.half().cpu() if torch.is_floating_point(v) else v.cpu())
          for k, v in model.state_dict().items()}
    payload = {
        "format_version": _CERT_VERSION,
        "kind": _CERT_KIND,
        "name": str(name),
        "seed": int(seed),
        "config": {k: int(v) for k, v in dict(config).items()},
        "state_dict": sd,
        "fingerprint": _weights_fingerprint(sd),
        "val_perplexity_self_reported": (None if val_perplexity is None else float(val_perplexity)),
        "sample": (None if sample is None else str(sample)),
    }
    path = os.path.join(out_dir, f"hw2_certificate_{_slug(name)}.pt")
    torch.save(payload, path)
    size_mb = os.path.getsize(path) / 1e6
    print(f"{GREEN}✓ wrote {path}{RESET}  ({size_mb:.1f} MB)")
    print(f"  name = {name!r}   seed = {seed}")
    if payload["val_perplexity_self_reported"] is not None:
        print(f"  your validation perplexity = {payload['val_perplexity_self_reported']:.1f}")
    print("  → upload THIS file to the Google Form.")
    return path


if __name__ == "__main__":
    print("hw2_tests.py — support file for Homework 2. Import it from the notebook.")
    check_environment()
