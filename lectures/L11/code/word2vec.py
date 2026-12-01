"""A Skip-Gram embedding trained from scratch on the toy corpus, in numpy.

Run it:

    uv run python lectures/L11/code/word2vec.py

The lecture slide *Word2Vec — how embeddings are learned* says that an
embedding is the hidden layer of a small network trained to predict the
context of a word
(Word2Vec, Mikolov et al., 2013).  This script is that network, with nothing
hidden:

* input: the one-hot vector of the centre word (``|V|`` components),
* hidden layer: ``d = 2`` linear units -- their weights ``W_in`` (``|V| x d``)
  **are the embedding**; a one-hot input just selects one row,
* output: a softmax over the vocabulary -- the probability of every word
  being a neighbour of the centre word (``W_out`` is ``d x |V|``),
* loss: the cross-entropy of the seventh lecture, summed over every
  (centre, neighbour) pair found in a ``+-3`` word window of the corpus.

It is the Skip-Gram variant: the word predicts its context.  The training
is full-batch gradient descent, so the run is deterministic and the figures
in the lecture can be reproduced bit for bit.  The corpus, the window and
the kept words are those of ``embedding_ppmi.py``, so the picture this
script produces can be compared with the count-based embedding directly:
the three meanings come out as three clusters again, and ``crown`` again
lands between them.
"""

from __future__ import annotations

import numpy as np

from embedding_ppmi import CORPUS, WORDS, MEANING, cooccurrence_matrix, centroid

D = 2            # width of the hidden layer = dimension of the embedding
WINDOW = 3         # +-3 words, the same window as the PPMI embedding
EPOCH = 300
STEP = 1.0       # learning rate of full-batch gradient descent


def softmax_rows(S: np.ndarray) -> np.ndarray:
    S = S - S.max(axis=1, keepdims=True)
    E = np.exp(S)
    return E / E.sum(axis=1, keepdims=True)


def pair_counts() -> np.ndarray:
    """``|V| x |V|`` matrix of (centre word, context word) pair counts."""
    return cooccurrence_matrix(CORPUS, WORDS, WINDOW)


def loss_and_gradient(W_in: np.ndarray, W_out: np.ndarray, C: np.ndarray
                      ) -> tuple[float, np.ndarray, np.ndarray]:
    """Mean cross-entropy over all pairs and its gradients.

    With a one-hot input the hidden activation of centre word ``w`` is row
    ``w`` of ``W_in``, so the whole vocabulary goes through the network at
    once as the matrix product ``W_in @ W_out``.
    """
    S = W_in @ W_out                          # |V| x |V| scores
    Y = softmax_rows(S)                      # predicted context distribution
    total = C.sum()
    L = -(C * np.log(Y + 1e-12)).sum() / total
    # dL/dS for a softmax + cross-entropy is (prediction - target), weighted
    # by how many pairs each centre word has -- the seventh lecture's y_hat - y
    G = (Y * C.sum(axis=1, keepdims=True) - C) / total
    return float(L), G @ W_out.T, W_in.T @ G


def train(epoch: int = EPOCH, step: float = STEP, d: int = D, seed: int = 1,
           record: list[int] | None = None
           ) -> tuple[np.ndarray, list[float], dict[int, np.ndarray]]:
    """Train Skip-Gram; return the embedding, the loss curve and snapshots.

    ``record`` lists the epochs at which a copy of the embedding is stored
    (epoch 0 is the random initialisation).
    """
    rng = np.random.default_rng(seed)
    W_in = rng.normal(scale=0.1, size=(len(WORDS), d))
    W_out = rng.normal(scale=0.1, size=(d, len(WORDS)))
    C = pair_counts()
    losses, snapshots = [], {}
    record = set(record or [])
    if 0 in record:
        snapshots[0] = W_in.copy()
    for ep in range(1, epoch + 1):
        L, g_in, g_out = loss_and_gradient(W_in, W_out, C)
        losses.append(L)
        W_in -= step * g_in
        W_out -= step * g_out
        if ep in record:
            snapshots[ep] = W_in.copy()
    losses.append(loss_and_gradient(W_in, W_out, C)[0])
    return W_in, losses, snapshots


def correctly_placed(E: np.ndarray) -> int:
    """How many of the 17 unambiguous words sit nearest their own centroid."""
    ok = 0
    for i, w in enumerate(WORDS):
        if w == "crown":
            continue
        own = np.linalg.norm(E[i] - centroid(E, MEANING[w]))
        others = [np.linalg.norm(E[i] - centroid(E, m))
                  for m in ("jewellery", "money", "plants") if m != MEANING[w]]
        ok += int(own < min(others))
    return ok


def _check() -> None:
    E, losses, snapshots = train(record=[0, EPOCH])

    # 1) Gradient descent really descends: the loss never goes up.
    assert all(b <= a + 1e-9 for a, b in zip(losses, losses[1:]))
    # ... and it goes down a lot -- from ln|V| (a uniform guess) to well
    #     below it (ln 18 = 2.89; the trained network reaches about 1.87).
    assert abs(losses[0] - np.log(len(WORDS))) < 0.05, losses[0]
    assert losses[-1] < 2.0, losses[-1]

    # 2) The claim of the slide -- similar words end up close to each
    #    other: at the end every unambiguous word is nearest its own cluster;
    #    at the start (random init) most of them are not.
    assert correctly_placed(E) == 17, correctly_placed(E)
    assert correctly_placed(snapshots[0]) < 12, correctly_placed(snapshots[0])

    # 3) `crown` again lands *between* the meanings: inside the triangle of
    #    the three centroids, like in the PPMI embedding.
    T = np.stack([centroid(E, m) for m in ("jewellery", "money", "plants")])
    weights = np.linalg.solve(np.vstack([T.T, np.ones(3)]),
                           np.concatenate([E[WORDS.index("crown")], [1.0]]))
    assert (weights > 0).all(), weights


def main() -> None:
    import matplotlib.pyplot as plt

    _check()
    E, losses, snapshots = train(record=[0, 50, 100, EPOCH])
    print(f"Skip-Gram on {len(CORPUS)} sentences, |V| = {len(WORDS)}, d = {D}")
    print(f"  loss: {losses[0]:.3f} at epoch 0 (ln|V| = "
          f"{np.log(len(WORDS)):.3f})  ->  {losses[-1]:.3f} at epoch {EPOCH}")
    for ep, S in snapshots.items():
        print(f"  epoch {ep:>3}: {correctly_placed(S):>2} / 17 words nearest "
              "their own cluster")
    print("\nlearned embedding (rows of W_in)")
    for w, e in zip(WORDS, E):
        print(f"  {w:>8}  ({e[0]:+.2f}, {e[1]:+.2f})   {MEANING[w]}")

    colors = {"jewellery": "#7b5ea7", "money": "#e9a23b",
             "plants": "#3a8a52", "ambiguous": "#c73e1d"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for w, e in zip(WORDS, E):
        axes[0].scatter(*e, s=45, color=colors[MEANING[w]], zorder=3)
        axes[0].annotate(w, e, textcoords="offset points", xytext=(6, 4),
                         fontsize=9, color=colors[MEANING[w]])
    axes[0].set_title(f"Skip-Gram embedding after {EPOCH} epochs")
    axes[0].set_aspect("equal")
    axes[1].plot(losses)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("cross-entropy")
    axes[1].set_title("training loss")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
