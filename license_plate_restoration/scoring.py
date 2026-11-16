"""Step 7 -- scoring OCR output against the ground-truth plate text.

This first part holds what the OCR gate (step 6) already needs:

* :func:`align` -- Levenshtein distance with a full backtrace.  The aligned
  character pairs are kept because the confusion matrix (which glyph is read
  as which) is built from them later.
* :func:`character_accuracy` -- ``max(0, 1 - edit_distance / len(truth))``,
  i.e. ``1 - CER`` floored at 0 so a long garbage read cannot go negative.
* :func:`scored_prediction` -- the agreed per-source text rule
  (CCPD: last 6 alphanumerics of the prediction).

Everything is pure Python / NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CCPD_SCORED_CHARS = 6        # CCPD truth: city letter + 5 (province glyph dropped)
GAP = ""                      # placeholder for the missing side of an indel


@dataclass(frozen=True)
class Alignment:
    """Result of :func:`align`.

    ``pairs`` is the optimal alignment as ``(truth_char, pred_char)`` tuples,
    left to right; a deletion (truth char not read) is ``(t, "")`` and an
    insertion (spurious read) is ``("", p)``.  ``distance`` equals the number
    of pairs that are not matches.
    """

    distance: int
    pairs: tuple[tuple[str, str], ...]

    @property
    def substitutions(self) -> int:
        return sum(1 for t, p in self.pairs if t and p and t != p)

    @property
    def deletions(self) -> int:
        return sum(1 for t, p in self.pairs if t and not p)

    @property
    def insertions(self) -> int:
        return sum(1 for t, p in self.pairs if p and not t)


def normalize_text(text: str) -> str:
    """Uppercase and keep only ``A-Z`` / ``0-9`` (drops spaces, separators, CJK)."""
    return "".join(c for c in str(text).upper() if ("A" <= c <= "Z") or ("0" <= c <= "9"))


def align(truth: str, pred: str) -> Alignment:
    """Unit-cost Levenshtein distance between two strings, with the alignment.

    ``D[i, j]`` is the distance between ``truth[:i]`` and ``pred[:j]``:

    ``D[i, j] = min(D[i-1, j] + 1,            # delete truth[i-1]
                    D[i, j-1] + 1,            # insert pred[j-1]
                    D[i-1, j-1] + [t != p])   # match / substitute``

    The backtrace walks from ``D[n, m]`` to ``D[0, 0]``, preferring the
    diagonal on ties, so a substitution is reported rather than an
    equivalent delete + insert pair (that keeps the confusion matrix
    meaningful).
    """
    t, p = str(truth), str(pred)
    n, m = len(t), len(p)
    dist = np.zeros((n + 1, m + 1), dtype=np.int64)
    dist[:, 0] = np.arange(n + 1)
    dist[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dist[i, j] = min(dist[i - 1, j] + 1, dist[i, j - 1] + 1,
                             dist[i - 1, j - 1] + (t[i - 1] != p[j - 1]))
    pairs: list[tuple[str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dist[i, j] == dist[i - 1, j - 1] + (t[i - 1] != p[j - 1]):
            pairs.append((t[i - 1], p[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and dist[i, j] == dist[i - 1, j] + 1:
            pairs.append((t[i - 1], GAP))
            i -= 1
        else:
            pairs.append((GAP, p[j - 1]))
            j -= 1
    return Alignment(distance=int(dist[n, m]), pairs=tuple(reversed(pairs)))


def character_accuracy(truth: str, pred: str) -> float:
    """``max(0, 1 - levenshtein(truth, pred) / len(truth))``."""
    if not truth:
        raise ValueError("truth must be non-empty")
    return max(0.0, 1.0 - align(truth, pred).distance / len(truth))


def scored_prediction(pred: str, source: str) -> str:
    """Apply the agreed text rule before comparing with the truth.

    * ``synthetic``: the whole normalised prediction (truth is 10 chars,
      ``AA00AA0000``).
    * ``ccpd_*``: the **last 6** alphanumerics.  The image shows a province
      glyph and a "·" separator that are not in the 6-character truth; the
      glyph is read as an arbitrary Latin character (or dropped) by an
      English-only OCR, so only the tail is comparable.  Shorter predictions
      are kept whole (and counted by the caller).
    """
    text = normalize_text(pred)
    if source.startswith("ccpd"):
        return text[-CCPD_SCORED_CHARS:]
    return text
