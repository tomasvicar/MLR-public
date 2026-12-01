"""Word embeddings from a toy corpus: co-occurrence counts -> PPMI -> SVD.

Run it:

    uv run python lectures/L11/code/embedding_ppmi.py

The lecture slide claims that an embedding puts *similar tokens close to each
other*.  Instead of drawing that by hand, we compute it.  The corpus below is
30 short sentences built around one ambiguous word -- ``crown`` -- which
appears in three different meanings:

* royal headwear (``king``, ``queen``, ``jewel``, ``diamond``),
* a currency (``coin``, ``currency``, ``invest``, ``bank``, ``price``),
* the top of a tree (``tree``, ``branch``, ``leaf``, ``plant``).

The pipeline is the classical count-based one (Levy & Goldberg, 2014, showed
it is closely related to what Word2Vec optimises):

1. count how often two words occur within a window of +-3 words,
2. turn the counts into **positive pointwise mutual information**,
3. take the two leading principal components of the PPMI matrix.

The result is a 2-D embedding -- like the "2d Embedding" of the wevi
visualiser -- in which the three meanings form three clusters and ``crown``
lands *between* them.  That is exactly the contextual
problem the next slides solve with self-attention.

Every figure in the first half of the lecture is drawn from this one
embedding, so the pictures cannot disagree with each other.
"""

from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------
# Toy corpus.  Ten sentences per meaning; `crown` appears in all three.
# --------------------------------------------------------------------------
CORPUS: list[str] = [
    # -- royal head-wear ---------------------------------------------------
    "the king put on his crown",
    "the king and the queen wear a crown",
    "the queen put on her crown",
    "a diamond and a jewel decorate the crown",
    "the jewel of the king is a diamond",
    "the queen keeps her diamond jewel",
    "a royal jewel and a royal diamond",
    "the king is royal and the queen is royal",
    "the royal crown holds a jewel",
    "the crown of the queen holds a diamond",
    # -- currency ----------------------------------------------------------
    "the crown is a currency",
    "the bank will invest in the crown currency",
    "the bank sets the price of the currency",
    "a coin of one crown",
    "the price of the coin fell at the bank",
    "invest money in a currency at a good price",
    "the bank counts every coin",
    "a currency and a coin and a price",
    "the crown fell in price and we invest",
    "the coin and the crown are money at the bank",
    # -- top of a tree -----------------------------------------------------
    "the crown of the tree is grow",
    "a tree grow a green leaf",
    "the leaf of the branch is green",
    "a branch of the tree is grow",
    "the plant grow a green leaf",
    "water helps the plant grow",
    "the tree needs water to grow",
    "a green leaf on a green branch",
    "the crown of the tree has a branch",
    "the plant and the tree drink water and grow",
]

# Words we keep (stop words such as "the" or "a" carry no meaning here).
WORDS: list[str] = [
    "king", "queen", "jewel", "diamond", "royal",
    "crown",
    "coin", "currency", "invest", "bank", "price",
    "tree", "branch", "leaf", "plant", "grow", "water", "green",
]

# Which cluster each word belongs to -- used only for colouring the plots.
MEANING: dict[str, str] = {
    **{w: "jewellery" for w in ["king", "queen", "jewel", "diamond", "royal"]},
    **{w: "money" for w in ["coin", "currency", "invest", "bank", "price"]},
    **{w: "plants" for w in ["tree", "branch", "leaf", "plant", "grow",
                             "water", "green"]},
    "crown": "ambiguous",
}


def cooccurrence_matrix(corpus: list[str], words: list[str],
                        window: int = 3) -> np.ndarray:
    """Symmetric co-occurrence counts inside a +-`window` word window."""
    index_of = {w: i for i, w in enumerate(words)}
    C = np.zeros((len(words), len(words)))
    for sentence in corpus:
        tokens = sentence.split()
        for i, w in enumerate(tokens):
            if w not in index_of:
                continue
            start, end = max(0, i - window), min(len(tokens), i + window + 1)
            for j in range(start, end):
                if j != i and tokens[j] in index_of:
                    C[index_of[w], index_of[tokens[j]]] += 1.0
    return C


def ppmi(C: np.ndarray) -> np.ndarray:
    r"""Positive pointwise mutual information.

    :math:`\mathrm{PMI}(w, c) = \log \frac{p(w, c)}{p(w) p(c)}`, negative
    values clipped to zero (they are dominated by sampling noise).
    """
    total = C.sum()
    p_wc = C / total
    p_w = C.sum(axis=1) / total
    p_c = C.sum(axis=0) / total
    with np.errstate(divide="ignore", invalid="ignore"):
        M = np.log(p_wc / (p_w[:, None] * p_c[None, :]))
    M[~np.isfinite(M)] = 0.0
    return np.maximum(M, 0.0)


def embedding(d: int = 2, window: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Return the `d`-dimensional embedding of `WORDS` and the PPMI matrix.

    The rows of the PPMI matrix are centred first, so the SVD behaves as a
    principal component analysis: the leading direction is the one along
    which the *contexts* differ most, not the overall word frequency.

    The coordinates are scaled so that the largest one is 3.  The scale of an
    embedding is arbitrary (any :math:`f: \\mathcal V \\to \\mathbb R^d` composed with a scaling is
    another embedding); we fix it so that the dot products on the later slides
    are of a readable size.
    """
    M = ppmi(cooccurrence_matrix(corpus=CORPUS, words=WORDS, window=window))
    U, S, _ = np.linalg.svd(M - M.mean(axis=0), full_matrices=False)
    E = U[:, :d] * S[:d]
    E = 3.0 * E / np.abs(E).max()
    # Sign of a singular vector is arbitrary: fix it so that the jewellery
    # cluster is up and the money cluster is on the right.  Purely cosmetic,
    # but it keeps every figure in the lecture oriented the same way.
    if E[WORDS.index("king"), 1] < 0:
        E[:, 1] *= -1.0
    if d >= 1 and E[WORDS.index("bank"), 0] < 0:
        E[:, 0] *= -1.0
    return E, M


def vector(E: np.ndarray, word: str) -> np.ndarray:
    return E[WORDS.index(word)]


def centroid(E: np.ndarray, meaning: str) -> np.ndarray:
    idx = [i for i, w in enumerate(WORDS) if MEANING[w] == meaning]
    return E[idx].mean(axis=0)


def _check() -> None:
    """The claims the slides make about this embedding, as assertions."""
    E, _ = embedding()
    En = E / np.linalg.norm(E, axis=1, keepdims=True)
    cos = En @ En.T

    # 1) Similar words are close: every word is closer to its own cluster
    #    centroid than to either of the other two.
    for i, w in enumerate(WORDS):
        if w == "crown":
            continue
        own = np.linalg.norm(E[i] - centroid(E, MEANING[w]))
        for other in ("jewellery", "money", "plants"):
            if other != MEANING[w]:
                assert own < np.linalg.norm(E[i] - centroid(E, other)), w

    # 2) `crown` sits inside the triangle of the three centroids -- it is the
    #    ambiguous word, so no single meaning owns it.  The barycentric
    #    coordinates (jewellery / money / plants) are 0.34 / 0.61 / 0.05:
    #    `crown` really is inside, but it is pulled towards the money cluster,
    #    the meaning whose words co-occur with it most strongly.  By sentences
    #    jewellery leads (6 jewellery, 5 money, 2 plant sentences mention
    #    `crown`), but within the +-3 window money leads (6 / 5 / 2
    #    co-occurrences) and its PPMI with the money words is the largest.
    #    One static vector is a *compromise*, not a point equidistant from
    #    three meanings.
    T = np.stack([centroid(E, m) for m in ("jewellery", "money", "plants")])
    weights = np.linalg.solve(
        np.vstack([T.T, np.ones(3)]),
        np.concatenate([vector(E, "crown"), [1.0]]),
    )
    assert (weights > 0).all(), weights
    assert np.allclose(weights, [0.339, 0.614, 0.047], atol=5e-3), weights
    _, M = embedding()
    C = cooccurrence_matrix(CORPUS, WORDS)
    ic = WORDS.index("crown")
    groups = {m: [i for i, w in enumerate(WORDS) if MEANING[w] == m]
              for m in ("jewellery", "money", "plants")}
    window = {m: C[ic, idx].sum() for m, idx in groups.items()}
    assert window == {"jewellery": 5, "money": 6, "plants": 2}, window
    strength = {m: M[ic, idx].sum() for m, idx in groups.items()}
    assert strength["money"] > strength["jewellery"] > strength["plants"]

    # 2b) `queen` and `jewel` occur with exactly the same kept words, so their
    #     PPMI rows -- and therefore their embedding vectors -- coincide: two
    #     words with identical contexts get identical vectors (the notes say so).
    iq, ij = WORDS.index("queen"), WORDS.index("jewel")
    assert np.array_equal(M[iq], M[ij]) and np.allclose(E[iq], E[ij])

    # 3) Words of one meaning are more similar to each other than to words of
    #    another meaning (mean cosine within vs. between clusters).
    within, between = [], []
    for i, wi in enumerate(WORDS):
        for j, wj in enumerate(WORDS):
            if i >= j or "crown" in (wi, wj):
                continue
            (within if MEANING[wi] == MEANING[wj] else between).append(cos[i, j])
    assert np.mean(within) > 0.8 > np.mean(between), (np.mean(within),
                                                      np.mean(between))


def main() -> None:
    import matplotlib.pyplot as plt

    _check()
    E, M = embedding()
    print(f"corpus: {len(CORPUS)} sentences, {len(WORDS)} kept words")
    print(f"PPMI matrix: {M.shape}, {100 * (M > 0).mean():.0f} % non-zero\n")
    print("2-D embedding")
    for w, e in zip(WORDS, E):
        print(f"  {w:>8}  ({e[0]:+.2f}, {e[1]:+.2f})   {MEANING[w]}")

    print("\nnearest neighbours (cosine)")
    En = E / np.linalg.norm(E, axis=1, keepdims=True)
    cos = En @ En.T
    for w in ("king", "coin", "tree", "crown"):
        i = WORDS.index(w)
        order = np.argsort(-cos[i])
        neighbours = [WORDS[j] for j in order if j != i][:3]
        print(f"  {w:>8}: {', '.join(neighbours)}")

    colors = {"jewellery": "#7b5ea7", "money": "#e9a23b",
              "plants": "#3a8a52", "ambiguous": "#c73e1d"}
    fig, ax = plt.subplots(figsize=(6, 5))
    for w, e in zip(WORDS, E):
        ax.scatter(*e, s=45, color=colors[MEANING[w]], zorder=3)
        ax.annotate(w, e, textcoords="offset points", xytext=(6, 4),
                    fontsize=9, color=colors[MEANING[w]])
    ax.axhline(0, color="#8895a0", lw=0.8)
    ax.axvline(0, color="#8895a0", lw=0.8)
    ax.set_title("PPMI + SVD embedding of the toy corpus")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
