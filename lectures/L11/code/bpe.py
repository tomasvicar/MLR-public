"""Byte-pair encoding (BPE) by hand on a corpus of ten words.

Run it:

    uv run python lectures/L11/code/bpe.py

Byte-pair encoding (Sennrich, Haddow and Birch, 2016, after Gage, 1994) builds
a subword vocabulary from raw text:

1. start from single characters; ``_`` marks the end of a word,
2. count every pair of neighbouring symbols over the whole corpus,
3. merge the most frequent pair into one new symbol, add it to the
   vocabulary, and repeat from step 2.

The number of merges is the one choice: few merges leave short pieces, many
merges turn every frequent word into a single token.  Vaswani et al. (2017)
used BPE with a shared vocabulary of about 37 000 tokens; today's language
models use the same idea with larger vocabularies (GPT-2: 50 257 tokens,
Llama 3: 128 000).  A rare
or new word never falls outside the vocabulary -- in the worst case it is
spelled out from the pieces.

The script runs three merges on the ten words of the slide and prints the
counts that a student computes by hand.
"""

from __future__ import annotations

from collections import Counter

END = "_"
CORPUS = ["token", "tokens", "train", "training", "learning",
          "model", "kings", "layers", "value", "values"]


def split(word: str) -> list[str]:
    """A word as a list of characters with the end-of-word mark."""
    return list(word) + [END]


def pair_counts(words: list[list[str]]) -> Counter:
    """How often every pair of neighbouring symbols occurs in the corpus."""
    counts: Counter = Counter()
    for symbols in words:
        counts.update(zip(symbols, symbols[1:]))
    return counts


def merge(words: list[list[str]], pair: tuple[str, str]) -> list[list[str]]:
    """Replace every occurrence of `pair` by one new symbol."""
    a, b = pair
    out = []
    for symbols in words:
        merged, i = [], 0
        while i < len(symbols):
            if i + 1 < len(symbols) and symbols[i] == a and symbols[i + 1] == b:
                merged.append(a + b)
                i += 2
            else:
                merged.append(symbols[i])
                i += 1
        out.append(merged)
    return out


def learn(corpus: list[str], n_merges: int) -> tuple[list[dict], list[list[str]]]:
    """Run `n_merges` merges; return the steps and the final segmentation.

    Every step records the winning pair, its count and the count of the
    runner-up, so that one can see the choice was not a tie.
    """
    words = [split(w) for w in corpus]
    steps = []
    for _ in range(n_merges):
        ranked = pair_counts(words).most_common()
        (pair, count), (_, runner_up) = ranked[0], ranked[1]
        words = merge(words, pair)
        steps.append({"pair": pair, "token": "".join(pair), "count": count,
                      "runner_up": runner_up,
                      "vocabulary": len(vocabulary(corpus)) + len(steps) + 1})
    return steps, words


def vocabulary(corpus: list[str]) -> set[str]:
    """The starting vocabulary: every character of the corpus plus the mark."""
    return {c for w in corpus for c in split(w)}


def n_tokens(words: list[list[str]]) -> int:
    return sum(len(symbols) for symbols in words)


def _check() -> None:
    """The numbers of the slide *Byte-pair encoding by hand*."""
    assert len(CORPUS) == 10 and len(set(CORPUS)) == 10
    start = [split(w) for w in CORPUS]
    assert len(vocabulary(CORPUS)) == 17          # 16 letters + the end mark
    assert n_tokens(start) == 69                  # 59 letters + 10 end marks
    first = pair_counts(start).most_common(3)
    # i+n: train, training (twice), learning, kings
    assert first == [(("i", "n"), 5), (("s", END), 4), (("n", "g"), 3)], first
    steps, words = learn(CORPUS, 3)
    # three merges, each a strict winner (no tie to break)
    assert [s["token"] for s in steps] == ["in", "s_", "ing"]
    assert [s["count"] for s in steps] == [5, 4, 3]
    assert [s["runner_up"] for s in steps] == [4, 3, 2]
    assert all(s["count"] > s["runner_up"] for s in steps)
    assert [s["vocabulary"] for s in steps] == [18, 19, 20]
    # every merge shortens the corpus by exactly as many symbols as it counted
    lengths = [n_tokens(start)] + [n_tokens(learn(CORPUS, k)[1])
                                   for k in (1, 2, 3)]
    assert [a - b for a, b in zip(lengths, lengths[1:])] == [5, 4, 3]
    assert lengths == [69, 64, 60, 57]
    seg = {w: s for w, s in zip(CORPUS, words)}
    assert seg["training"] == ["t", "r", "a", "in", "ing", "_"]
    assert seg["learning"] == ["l", "e", "a", "r", "n", "ing", "_"]
    assert seg["tokens"] == ["t", "o", "k", "e", "n", "s_"]
    # merging never changes the text: joining the pieces gives the word back
    assert all("".join(s) == w + END for w, s in seg.items())
    # an unseen word is still encoded, from the learned pieces and letters
    unseen = merge(merge(merge([split("kingdoms")], ("i", "n")), ("s", END)),
                   ("in", "g"))[0]
    assert unseen == ["k", "ing", "d", "o", "m", "s_"]


def main() -> None:
    _check()
    words = [split(w) for w in CORPUS]
    print("corpus:", " ".join(CORPUS))
    print(f"start: {len(vocabulary(CORPUS))} symbols in the vocabulary, "
          f"{n_tokens(words)} tokens in the corpus\n")
    for step in range(1, 4):
        ranked = pair_counts(words).most_common(5)
        print(f"step {step}: most frequent pairs  "
              + ", ".join(f"{a}+{b} {n}" for (a, b), n in ranked))
        words = merge(words, ranked[0][0])
        a, b = ranked[0][0]
        print(f"        merge {a} + {b} -> {a + b}; corpus now "
              f"{n_tokens(words)} tokens")
        print("        " + "  ".join(" ".join(s) for s in words))
    print("\nan unseen word: kingdoms ->",
          " ".join(merge(merge(merge([split("kingdoms")], ("i", "n")),
                               ("s", END)), ("in", "g"))[0]))


if __name__ == "__main__":
    main()
