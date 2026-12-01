"""Multi-head attention in numpy, and what it costs.

Run it:

    uv run python lectures/L11/code/multi_head_attention.py

One head can only compare tokens in one way.  Multi-head attention runs `h`
attentions side by side on `h` different linear projections of the same
input and concatenates the results:

.. math::

    \\mathrm{MultiHead}(Q, K, V) &= \\mathrm{Concat}(\\mathrm{head}_1, \\ldots,
        \\mathrm{head}_h)\\, W^{O} \\\\
    \\mathrm{head}_i &= \\mathrm{Attention}(Q W^{Q}_i,\\ K W^{K}_i,\\ V W^{V}_i)

The script

1. implements it and checks it against `h` separate single-head attentions,
2. shows two heads on the toy embedding of the lecture looking at two
   different things,
3. counts the parameters and the memory of the score matrix -- the numbers
   behind "huge computational complexity" on the summary slide.
"""

from __future__ import annotations

import numpy as np

from embedding_ppmi import embedding
from self_attention import attention, sentence_matrix

# Base model of Vaswani et al. (2017), table 3, row "base".
D_MODEL, H, D_FF, N_LAYERS, VOCAB = 512, 8, 2048, 6, 37000
D_K = D_MODEL // H  # = d_v = 64


# --------------------------------------------------------------------------
# The mechanism
# --------------------------------------------------------------------------


def multi_head(X: np.ndarray, W_q: np.ndarray, W_k: np.ndarray,
               W_v: np.ndarray, W_o: np.ndarray, h: int
               ) -> tuple[np.ndarray, np.ndarray]:
    """Multi-head self-attention.

    ``X`` is ``n x d_model``; ``W_q``, ``W_k``, ``W_v`` are ``d_model x
    d_model`` and hold the per-head blocks side by side, exactly the way a
    real implementation stores them; ``W_o`` is ``d_model x d_model``.
    Returns the output and the ``h x n x n`` stack of attention matrices.
    """
    n, d_model = X.shape
    d_k = d_model // h
    Q, K, V = X @ W_q, X @ W_k, X @ W_v
    heads, matrices = [], []
    for i in range(h):
        sl = slice(i * d_k, (i + 1) * d_k)
        head, A = attention(Q[:, sl], K[:, sl], V[:, sl])
        heads.append(head)
        matrices.append(A)
    return np.concatenate(heads, axis=1) @ W_o, np.stack(matrices)


# --------------------------------------------------------------------------
# What it costs
# --------------------------------------------------------------------------


def layer_parameters(d_model: int = D_MODEL, d_ff: int = D_FF
                     ) -> dict[str, int]:
    """Weights of one encoder and one decoder layer (biases ignored)."""
    attention_weights = 4 * d_model * d_model      # W^Q, W^K, W^V, W^O
    ffn = 2 * d_model * d_ff                    # two layers, ReLU between
    return {"attention": attention_weights, "ffn": ffn,
            "encoder": attention_weights + ffn,
            "decoder": 2 * attention_weights + ffn}


def model_parameters(d_model: int = D_MODEL, d_ff: int = D_FF,
                     n_layers: int = N_LAYERS, vocab: int = VOCAB
                     ) -> dict[str, int]:
    p = layer_parameters(d_model, d_ff)
    layers = n_layers * (p["encoder"] + p["decoder"])
    embed = vocab * d_model                   # shared input/output table
    return {"layers": layers, "embedding": embed, "total": layers + embed}


def bias_and_norm_parameters(d_model: int = D_MODEL, d_ff: int = D_FF,
                             n_layers: int = N_LAYERS) -> int:
    """The weights `model_parameters` leaves out: biases and layer norms.

    Encoder layer: biases of W^Q, W^K, W^V, W^O (4 d_model), of the two FFN
    layers (d_ff + d_model) and two LayerNorms (2 x 2 d_model: scale and
    shift).  Decoder layer: two attentions (8 d_model), the FFN and three
    LayerNorms.
    """
    encoder = 4 * d_model + d_ff + d_model + 2 * 2 * d_model
    decoder = 8 * d_model + d_ff + d_model + 3 * 2 * d_model
    return n_layers * (encoder + decoder)


def score_memory(n: int, h: int = H, n_bytes: int = 4) -> int:
    """Bytes of the h attention matrices of one layer, one sample."""
    return h * n * n * n_bytes


def operations(n: int, d_model: int = D_MODEL) -> dict[str, int]:
    """Multiply-accumulates (MAC): the mixing term of attention against a recurrent layer.

    This is the per-layer comparison of Vaswani et al. (2017), table 1 --
    ``O(n^2 d)`` for self-attention against ``O(n d^2)`` for recurrence:

    * self-attention mixes the tokens with ``Q K^T`` and ``A V``, both
      ``n x n x d_model``, so ``2 n^2 d``;
    * the recurrent layer of the tenth lecture computes
      ``h_t = phi(W_h h_{t-1} + W_x x_t + b)``, that is two ``d x d``
      products per step, so ``2 n d^2``.

    It is a comparison of these two terms only: the four projections of
    attention (``4 n d^2``) are left out.  Counted in full, a self-attention
    layer is never cheaper in arithmetic than this recurrent cell; its gain
    is that all positions are processed at once and the path between any two
    tokens is one step.
    """
    return {"attention": 2 * n * n * d_model,
            "recurrent": 2 * n * d_model ** 2}


def crossover_length(d_model: int = D_MODEL, n_max: int = 100_000) -> int:
    """The longest sequence for which the mixing term of attention is not
    larger than the recurrent one -- found by searching `operations()`."""
    n = 1
    while n < n_max and (operations(n + 1, d_model)["attention"]
                         <= operations(n + 1, d_model)["recurrent"]):
        n += 1
    return n


# "the royal crown fell in price" -- one sentence, two meanings at once.
TWO_MEANING_SENTENCE = ["royal", "crown", "price"]

# Two rank-one projections of the 2-D embedding: head 1 keeps the axis that
# separates money from the rest, head 2 the axis that separates jewellery
# from plants.  In a real model the projections are learned; here they are
# the two axes of the space itself, so that "another head sees another
# relation" is visible in two numbers.
PROJECTIONS = {"head 1 (money axis)": np.diag([1.0, 0.0]),
            "head 2 (jewellery axis)": np.diag([0.0, 1.0])}


def _check() -> None:
    rng = np.random.default_rng(0)
    n, d_model, h = 6, 16, 4
    X = rng.normal(size=(n, d_model))
    W = [rng.normal(size=(d_model, d_model)) / np.sqrt(d_model)
         for _ in range(4)]

    # 1) Multi-head really is h independent attentions glued together.
    Y, A = multi_head(X, *W, h)
    d_k = d_model // h
    by_hand = []
    for i in range(h):
        sl = slice(i * d_k, (i + 1) * d_k)
        head, _ = attention(X @ W[0][:, sl], X @ W[1][:, sl],
                             X @ W[2][:, sl])
        by_hand.append(head)
    assert np.allclose(Y, np.concatenate(by_hand, axis=1) @ W[3])
    assert A.shape == (h, n, n) and np.allclose(A.sum(axis=2), 1.0)

    # 2) h heads of dimension d_model/h against one head of dimension d_model:
    #    the same weights and the same multiply-accumulates of Q_i K_i^T, but
    #    h score matrices instead of one.  Counted on the arrays the
    #    function really produces.
    def score_macs_and_entries(heads: int) -> tuple[int, int]:
        _, A = multi_head(X, *W, heads)
        d_head = d_model // heads
        return heads * n * n * d_head, A.size
    macs_1, entries_1 = score_macs_and_entries(1)
    macs_h, entries_h = score_macs_and_entries(h)
    assert macs_h == macs_1 and entries_h == h * entries_1

    # 3) The published size of the base model, from the shapes alone:
    #    63.0 M; biases and layer norms add only 0.1 M, so the rest of the
    #    paper's 65 M is most likely the exact vocabulary size ("about 37 000"):
    #    the missing 1.9 M are another ~3 700 tokens of 512 weights.
    p = model_parameters()
    assert p["layers"] == 44_040_192
    assert p["embedding"] == 18_944_000
    assert p["total"] == 62_984_192
    extra = bias_and_norm_parameters()
    assert extra == 98_304
    assert 3_500 < (65e6 - p["total"] - extra) / D_MODEL < 4_000

    # 4) The score matrix grows with the square of the sequence length.
    assert score_memory(512) == 8_388_608
    assert score_memory(4096) == 64 * score_memory(512)

    # 4b) The mixing term of attention is the smaller one exactly up to
    #     n = d_model -- found by a search over n, not assumed.
    assert crossover_length() == D_MODEL
    assert crossover_length(64) == 64

    # 5) The two heads of the demo really disagree: in "the royal crown fell
    #    in price" the money head sends `crown` to `price`, the jewellery
    #    head sends the same token to `royal`.
    E, _ = embedding()
    sentence = TWO_MEANING_SENTENCE
    X = sentence_matrix(sentence, E)
    winners = []
    for W in PROJECTIONS.values():
        _, A = attention(X @ W, X @ W, X)
        row = A[sentence.index("crown")].copy()
        row[sentence.index("crown")] = -1.0     # ignore the token itself
        winners.append(sentence[int(np.argmax(row))])
    assert winners == ["price", "royal"], winners


def main() -> None:
    _check()

    print("=== two heads on the toy embedding ===")
    E, _ = embedding()
    sentence = TWO_MEANING_SENTENCE
    X = sentence_matrix(sentence, E)
    for name, W in PROJECTIONS.items():
        _, A = attention(X @ W, X @ W, X)
        i = sentence.index("crown")
        print(f"  {name}: " +
              "  ".join(f"{w}={a:.2f}" for w, a in zip(sentence, A[i])))

    print("\n=== base model of Vaswani et al. (2017) ===")
    p = layer_parameters()
    print(f"  d_model = {D_MODEL}, h = {H}, d_k = d_v = {D_K}, "
          f"d_ff = {D_FF}, N = {N_LAYERS}")
    print(f"  attention per layer : {p['attention']:>12,}")
    print(f"  feed-forward       : {p['ffn']:>12,}")
    print(f"  encoder layer      : {p['encoder']:>12,}")
    print(f"  decoder layer      : {p['decoder']:>12,}")
    m = model_parameters()
    print(f"  6 + 6 layers       : {m['layers']:>12,}")
    print(f"  shared embedding   : {m['embedding']:>12,}"
          f"   ({VOCAB} tokens x {D_MODEL})")
    print(f"  total              : {m['total']:>12,}"
          f"   (paper: 65 M)")
    print(f"  biases + layer norms: {bias_and_norm_parameters():>10,}"
          "   (the rest of the 65 M is most likely the exact vocabulary size)")

    print("\n=== the price of the sequence length ===")
    print(f"  {'n':>6} {'score matrix':>14} {'attention MACs':>16}"
          f" {'recurrent MACs':>16}")
    for n in (64, 512, 1024, 4096, 16384):
        o = operations(n)
        print(f"  {n:>6} {score_memory(n) / 1e6:>11.1f} MB"
              f" {o['attention'] / 1e9:>13.2f} G"
              f" {o['recurrent'] / 1e9:>13.2f} G")
    print(f"  the n^2 d mixing term of attention exceeds the n d^2 of a "
          f"recurrent layer above n = d_model = {crossover_length()}")


if __name__ == "__main__":
    main()
