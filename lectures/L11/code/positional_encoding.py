"""Sinusoidal positional encoding and why it is not a vector of indices.

Run it:

    uv run python lectures/L11/code/positional_encoding.py

Attention has no idea in which order the words came -- see the last part of
``self_attention.py``.  The order has to be added to the embedding, and
Vaswani et al. (2017), section 3.5, add it as

.. math::

    \\mathrm{PE}_{(pos,\\,2i)}   &= \\sin\\!\\left(pos / 10\\,000^{2i/d_{\\mathrm{model}}}\\right) \\\\
    \\mathrm{PE}_{(pos,\\,2i+1)} &= \\cos\\!\\left(pos / 10\\,000^{2i/d_{\\mathrm{model}}}\\right)

Here ``i`` counts the pairs of dimensions, not the tokens.  The script checks
the properties that make this work, and compares it with a plain "vector of
indices" (every component equal to the position).
"""

from __future__ import annotations

import numpy as np


def sinusoidal_encoding(n: int, d_model: int) -> np.ndarray:
    """`n x d_model` matrix of sinusoids; row `pos` is added to token `pos`."""
    pos = np.arange(n)[:, None]
    i = np.arange(d_model // 2)[None, :]
    angle = pos / np.power(10000.0, 2.0 * i / d_model)
    PE = np.zeros((n, d_model))
    PE[:, 0::2] = np.sin(angle)
    PE[:, 1::2] = np.cos(angle)
    return PE


def index_encoding(n: int, d_model: int) -> np.ndarray:
    """The alternative the slide names: every component is the index."""
    return np.repeat(np.arange(n, dtype=float)[:, None], d_model, axis=1)


def _check() -> None:
    d_model, n = 64, 64
    PE = sinusoidal_encoding(n, d_model)

    # 1) Every position has the same length, so adding the encoding never
    #    drowns the embedding -- the norm is sqrt(d_model / 2).
    norms = np.linalg.norm(PE, axis=1)
    assert np.allclose(norms, np.sqrt(d_model / 2))

    # 2) The dot product of two encodings depends only on their distance:
    #    PE[pos] . PE[pos + delta] is the same for every pos (standard
    #    deviation over pos below 1e-10).  Every position still has its own
    #    pattern -- only the *similarity* of two positions depends on the
    #    distance alone.
    for delta in range(0, 12):
        products = [PE[p] @ PE[p + delta] for p in range(n - 12)]
        assert np.std(products) < 1e-10, delta
    assert len({tuple(np.round(row, 9)) for row in PE}) == n

    # 3) ... and it drops steeply over the first five positions (32 -> 23.5)
    #    and then only slowly, with ripples: the next twenty positions
    #    together lose less than the first five.
    curve = np.array([PE[0] @ PE[delta] for delta in range(25)])
    assert np.all(np.diff(curve[:6]) < 0)
    assert curve[0] - curve[5] > curve[5] - curve[5:].min() > 0

    # 4) The index vector fails property 1: its norm grows linearly with the
    #    position (8 pos for d_model = 64), so from position 2 on it is longer
    #    than a typical embedding of norm sqrt(d_model) -- and far down the
    #    text it drowns the word -- while the sinusoidal norm never gets there.
    IX = index_encoding(n, d_model)
    ix_norms = np.linalg.norm(IX, axis=1)
    assert np.all(ix_norms[2:] > np.sqrt(d_model))
    assert np.all(norms < np.sqrt(d_model))


def main() -> None:
    import matplotlib.pyplot as plt

    _check()
    d_model, n = 64, 64
    PE = sinusoidal_encoding(n, d_model)
    IX = index_encoding(n, d_model)

    print(f"PE({n} positions, d_model = {d_model})")
    print(f"  every row has the same norm: {np.linalg.norm(PE, axis=1)[:4]}"
          f"  (= sqrt(d_model/2) = {np.sqrt(d_model / 2):.3f})")
    print("  PE[pos] . PE[pos+delta] does not depend on pos:")
    for delta in (0, 1, 2, 5, 10):
        values = [PE[p] @ PE[p + delta] for p in (0, 7, 23)]
        print(f"    delta = {delta:>2}:  "
              + "  ".join(f"{h:7.3f}" for h in values))
    print("\nindex vector instead:")
    for p in (1, 10, 50):
        print(f"  norm at position {p:>2}: {np.linalg.norm(IX[p]):8.2f}"
              f"   (embedding norm is around {np.sqrt(d_model):.2f})")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    m = ax[0].imshow(PE, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
    ax[0].set_xlabel("dimension")
    ax[0].set_ylabel("position")
    ax[0].set_title("sinusoidal positional encoding")
    fig.colorbar(m, ax=ax[0])
    ax[1].plot(range(24), [PE[0] @ PE[d] for d in range(24)], marker="o")
    ax[1].set_xlabel(r"distance $\Delta$")
    ax[1].set_ylabel(r"$\mathrm{PE}_{pos} \cdot \mathrm{PE}_{pos+\Delta}$")
    ax[1].set_title("similarity depends on the distance only")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
