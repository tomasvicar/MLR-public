"""Scaled dot-product self-attention from scratch, in about forty lines.

Run it:

    uv run python lectures/L11/code/self_attention.py

The whole mechanism is

.. math::

    \\mathrm{Attention}(Q, K, V) = \\mathrm{softmax}\\!\\left(\\frac{Q K^\\top}{\\sqrt{d_k}}\\right) V = A V

-- two matrix products with a softmax in between.  The script

1. implements it,
2. reproduces the numbers of the worked example on the lecture slide
   (:math:`\\mathbf q_1 \\cdot \\mathbf k_1 = 112`,
   :math:`\\mathbf q_1 \\cdot \\mathbf k_2 = 96`, divide by
   :math:`\\sqrt{64} = 8`, softmax gives 0.8808 and 0.1192),
3. shows on the toy embedding of ``embedding_ppmi.py`` that the vector of the
   ambiguous word ``crown`` moves towards the meaning its sentence talks
   about,
4. and shows that attention on its own is **permutation equivariant** -- which
   is why a transformer needs a positional encoding.

Only numpy is used; the arithmetic is the same one a GPU does.
"""

from __future__ import annotations

import numpy as np

from embedding_ppmi import WORDS, MEANING, embedding, centroid, vector

# --------------------------------------------------------------------------
# The mechanism
# --------------------------------------------------------------------------


def softmax(A: np.ndarray, axis: int = -1) -> np.ndarray:
    """Softmax of the seventh lecture, applied row-wise.

    The maximum is subtracted before the exponential; it cancels out in the
    ratio and keeps ``exp`` from overflowing.
    """
    A = A - A.max(axis=axis, keepdims=True)
    E = np.exp(A)
    return E / E.sum(axis=axis, keepdims=True)


def attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray,
              mask: np.ndarray | None = None
              ) -> tuple[np.ndarray, np.ndarray]:
    """Scaled dot-product attention.

    ``Q`` is ``n x d_k``, ``K`` is ``m x d_k``, ``V`` is ``m x d_v``.
    Returns the output (``n x d_v``) and the attention matrix (``n x m``),
    whose rows are probability distributions over the m key positions.

    ``mask`` is a boolean array of the shape of the score matrix; ``False``
    marks a forbidden pair (the decoder is not allowed to look ahead).
    """
    d_k = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(d_k)
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)
    A = softmax(scores)
    return A @ V, A


def self_attention(X: np.ndarray, W_q: np.ndarray | None = None,
                   W_k: np.ndarray | None = None,
                   W_v: np.ndarray | None = None,
                   mask: np.ndarray | None = None
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Self-attention: queries, keys and values are projections of one input.

    With no projection matrices the three roles collapse into the plain
    embedding -- that is the "one embedding is not enough" case of the slide.
    """
    Q = X if W_q is None else X @ W_q
    K = X if W_k is None else X @ W_k
    V = X if W_v is None else X @ W_v
    return attention(Q, K, V, mask)


def causal_mask(n: int) -> np.ndarray:
    """Lower-triangular mask: position t may only look at positions <= t."""
    return np.tril(np.ones((n, n), dtype=bool))


# --------------------------------------------------------------------------
# The worked example from the slide (numbers taken from The Illustrated
# Transformer).  We pick concrete integer vectors that produce them.
# --------------------------------------------------------------------------

D_K = 64


def jalammar_vectors() -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                np.ndarray, np.ndarray]:
    """Integer q/k/v vectors with q1.k1 = 112 and q1.k2 = 96 exactly."""
    rng = np.random.default_rng(10)
    q1 = np.ones(D_K)
    k1 = rng.integers(0, 4, D_K).astype(float)
    k2 = rng.integers(0, 4, D_K).astype(float)
    # q1 is all ones, so the dot product is just the sum: fix one component.
    k1[-1] += 112.0 - q1 @ k1
    k2[-1] += 96.0 - q1 @ k2
    v1 = rng.integers(-2, 3, D_K).astype(float)
    v2 = rng.integers(-2, 3, D_K).astype(float)
    assert q1 @ k1 == 112.0 and q1 @ k2 == 96.0
    return q1, k1, k2, v1, v2


def jalammar_example() -> dict[str, np.ndarray | float]:
    """One row of attention, step by step, exactly as the slide draws it."""
    q1, k1, k2, v1, v2 = jalammar_vectors()
    scores = np.array([q1 @ k1, q1 @ k2])
    scaled = scores / np.sqrt(D_K)
    weights = softmax(scaled)
    z1 = weights[0] * v1 + weights[1] * v2
    # The same thing written with matrices -- this is what a GPU runs.
    z1_matrix, A = attention(q1[None, :], np.stack([k1, k2]),
                               np.stack([v1, v2]))
    assert np.allclose(z1, z1_matrix[0])
    assert np.allclose(A[0], weights)
    return {"scores": scores, "scaled": scaled, "weights": weights, "z1": z1}


# --------------------------------------------------------------------------
# Self-attention on the toy embedding
# --------------------------------------------------------------------------

SENTENCES: dict[str, list[str]] = {
    "jewellery": ["king", "queen", "crown", "jewel"],
    "money": ["bank", "invest", "crown", "price"],
    "plants": ["tree", "branch", "crown", "leaf"],
}


def sentence_matrix(sentence: list[str], E: np.ndarray) -> np.ndarray:
    return np.stack([E[WORDS.index(w)] for w in sentence])


def contextual_crown(E: np.ndarray) -> dict[str, np.ndarray]:
    """Run self-attention on the three sentences, return the new `crown`."""
    result = {}
    for meaning, sentence in SENTENCES.items():
        X = sentence_matrix(sentence, E)
        Z, _ = self_attention(X)
        result[meaning] = Z[sentence.index("crown")]
    return result


# --------------------------------------------------------------------------
# "One embedding is not enough" -> learn the linear transformation
# --------------------------------------------------------------------------


LAMBDA_ANCHOR = 0.5


def projection_loss(theta: np.ndarray, E: np.ndarray) -> float:
    """The objective of `learn_projections` (eight numbers in ``theta``)."""
    targets = {m: centroid(E, m) for m in SENTENCES}
    W_q, W_k = theta[:4].reshape(2, 2), theta[4:].reshape(2, 2)
    L = 0.0
    for meaning, sentence in SENTENCES.items():
        X = sentence_matrix(sentence, E)
        Z, _ = self_attention(X, W_q, W_k)
        i = sentence.index("crown")
        L += float(((Z[i] - targets[meaning]) ** 2).sum())
        others = [j for j in range(len(sentence)) if j != i]
        L += LAMBDA_ANCHOR * float(((Z[others] - X[others]) ** 2).sum())
    return L


def learn_projections(E: np.ndarray, trace: list | None = None
                      ) -> tuple[np.ndarray, np.ndarray]:
    r"""Learn 2x2 matrices :math:`W^{Q}, W^{K}` for the three sentences.

    Without any projection the query, the key and the value of a token are
    the same vector, so most of the weight stays on the diagonal and the
    contextualised vector barely moves.  The slide's answer is to build a new
    embedding by a **linear transformation**; here we actually learn one.

    The objective has two terms, and both are needed:

    1. after attention, the vector of ``crown`` should land on the centroid of
       the meaning its sentence is about -- that is what the slide says in
       words;
    2. every *unambiguous* token should keep its own vector, because context
       has nothing to disambiguate there.

    The second term is not cosmetic.  With the first term alone the rows of
    the unambiguous tokens are not constrained at all, and the optimiser is
    free to send all of them onto ``crown``: the attention matrix then grows a
    whole dark **column** under ``crown`` (weights of 0.98 and more) that no
    slide explains and that has nothing to do with the point being made.
    Anchoring the unambiguous tokens removes it -- the largest off-diagonal
    weight in the ``crown`` column drops from 0.99 to 0.03 (the assertion
    below allows 0.05) -- while the ``crown`` rows stay the same to two
    decimals.

    Eight numbers, plain least squares, L-BFGS.

    If ``trace`` is a list, the parameters after every L-BFGS iteration are
    appended to it (the starting point first) -- the animation on the slide
    *One embedding is not enough* is drawn from them.
    """
    from scipy.optimize import minimize

    def loss(theta: np.ndarray) -> float:
        return projection_loss(theta, E)

    start = np.eye(2).ravel()
    theta0 = np.concatenate([start, start])
    callback = None
    if trace is not None:
        trace.append(theta0.copy())
        callback = lambda xk: trace.append(np.array(xk, copy=True))  # noqa: E731
    solution = minimize(loss, theta0, method="L-BFGS-B", callback=callback)
    return solution.x[:4].reshape(2, 2), solution.x[4:].reshape(2, 2)


def _check() -> None:
    E, _ = embedding()

    # (a) The worked example matches the slide, to the digits it prints.
    p = jalammar_example()
    assert np.allclose(p["scaled"], [14.0, 12.0])
    assert np.allclose(p["weights"], [0.880797, 0.119203], atol=1e-6)

    # (b) Every attention row is a probability distribution.
    X = sentence_matrix(SENTENCES["plants"], E)
    _, A = self_attention(X)
    assert np.allclose(A.sum(axis=1), 1.0)

    # (c) The contextualised `crown` moves towards the meaning of its
    #     sentence: closer to that centroid than the raw embedding was.
    original = vector(E, "crown")
    for meaning, z in contextual_crown(E).items():
        c = centroid(E, meaning)
        assert np.linalg.norm(z - c) < np.linalg.norm(original - c), meaning

    # (c2) ... but without projections that is not enough: in the "plants"
    #      sentence the contextualised `crown` is still closer to the money
    #      cluster than to the plants one -- the claim of the slide *One
    #      embedding is not enough*, verified instead of asserted.
    z = contextual_crown(E)["plants"]
    assert (np.linalg.norm(z - centroid(E, "money"))
            < np.linalg.norm(z - centroid(E, "plants")))

    # (c3) With a learned linear transformation each meaning wins its own
    #      sentence -- and the attention matrix says only what the slide
    #      says about it, nothing more.
    W_q, W_k = learn_projections(E)
    for meaning, sentence in SENTENCES.items():
        X = sentence_matrix(sentence, E)
        Z, A = self_attention(X, W_q, W_k)
        i = sentence.index("crown")
        z = Z[i]
        distances = {m: np.linalg.norm(z - centroid(E, m)) for m in SENTENCES}
        assert min(distances, key=distances.get) == meaning, distances
        # the row of `crown` puts more than half of its weight on the
        # context words -- that is the sentence printed on the slide
        assert 1.0 - A[i, i] > 0.5, (meaning, A[i])
        # ... and no unambiguous token hands its row over to `crown`:
        # without the anchoring term of `learn_projections` these weights reach
        # 0.99 and the picture grows a dark column the slide never mentions
        column = np.delete(A[:, i], i)
        assert column.max() < 0.05, (meaning, column)

    # (d) Attention alone is permutation equivariant: shuffle the input and
    #     the outputs come back shuffled the same way, up to rounding
    #     (the largest difference is 2e-16).
    order = np.array([2, 0, 3, 1])
    Z, _ = self_attention(X)
    Zp, _ = self_attention(X[order])
    assert np.abs(Zp - Z[order]).max() < 1e-12

    # (e) The causal mask really removes the future.
    _, Am = self_attention(X, mask=causal_mask(len(X)))
    assert np.allclose(np.triu(Am, 1), 0.0)


def main() -> None:
    _check()

    print("=== worked example from the slide (d_k = 64) ===")
    p = jalammar_example()
    print(f"  score          q1.k1 = {p['scores'][0]:.0f}   "
          f"q1.k2 = {p['scores'][1]:.0f}")
    print(f"  divide by 8    {p['scaled'][0]:.0f}          "
          f"{p['scaled'][1]:.0f}")
    print(f"  softmax        {p['weights'][0]:.4f}      {p['weights'][1]:.4f}")
    print(f"  z1 = {p['weights'][0]:.4f} v1 + {p['weights'][1]:.4f} v2, "
          f"first three components: {np.round(p['z1'][:3], 3)}")

    E, _ = embedding()
    print("\n=== self-attention on the toy embedding ===")
    for meaning, sentence in SENTENCES.items():
        X = sentence_matrix(sentence, E)
        Z, A = self_attention(X)
        i = sentence.index("crown")
        print(f"\n  sentence: {' '.join(sentence)}")
        print("  attention weights of `crown`: " +
              "  ".join(f"{w}={a:.2f}" for w, a in zip(sentence, A[i])))
        print(f"  crown  {np.round(vector(E, 'crown'), 2)}"
              f"  ->  {np.round(Z[i], 2)}"
              f"   (centroid of {meaning}: {np.round(centroid(E, meaning), 2)})")

    print("\n=== one embedding is not enough -> learn W^Q and W^K ===")
    W_q, W_k = learn_projections(E)
    print(f"  W^Q =\n{np.round(W_q, 2)}\n  W^K =\n{np.round(W_k, 2)}")
    for meaning, sentence in SENTENCES.items():
        X = sentence_matrix(sentence, E)
        Z, A = self_attention(X, W_q, W_k)
        i = sentence.index("crown")
        print(f"  {' '.join(sentence):<28} weights of crown: " +
              " ".join(f"{w}={a:.2f}" for w, a in zip(sentence, A[i])))
        distances = {m: np.linalg.norm(Z[i] - centroid(E, m)) for m in SENTENCES}
        print(f"  {'':<28} nearest meaning: "
              f"{min(distances, key=distances.get)}")

    print("\n=== attention is permutation equivariant ===")
    X = sentence_matrix(SENTENCES["plants"], E)
    order = np.array([2, 0, 3, 1])
    Z, _ = self_attention(X)
    Zp, _ = self_attention(X[order])
    print(f"  max |A(shuffled X) - shuffled A(X)| = "
          f"{np.abs(Zp - Z[order]).max():.2e}")
    print("  -> the order of the words is invisible to attention;")
    print("     that is what the positional encoding is for.")


if __name__ == "__main__":
    main()
