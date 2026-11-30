"""Step 7 -- scoring OCR output against the ground-truth plate text.

* **Alignment.**  :func:`levenshtein` / :func:`align` -- unit-cost edit
  distance by dynamic programming, with a backtrace that returns the aligned
  ``(truth, read)`` character pairs (for the confusion matrix).
* **Metrics.**  :func:`cer`, :func:`character_accuracy`, :func:`exact_match`.
* **Text rules.**  :func:`scored_prediction`: CCPD is scored on the last 6
  alphanumerics, with the fixed format rule O->0, I->1 at positions 2-6.
* **Outcome.**  :func:`classify_outcome`: ``correct`` / ``honest`` (wrong,
  confidence < tau) / ``silent`` (wrong, confidence >= tau).
* **Calibration.**  :func:`expected_calibration_error` with reliability data.
* **Confidence candidates** pre-registered in ``report_ujwal.md``:
  :func:`confidence_candidates`.
* **Confusions and gap.**  :func:`confusion_counts`, :func:`confusion_change`,
  :func:`gap_recovered`.

Pure Python / NumPy.  Image metrics (PSNR / SSIM) are *not* redefined here:
the experiments reuse ``experiments/stage8_utils.compute_interior_psnr`` /
``compute_interior_ssim``.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable

import numpy as np

CCPD_SCORED_CHARS = 6        # CCPD truth: city letter + 5 (province glyph dropped)
SYNTHETIC_CHARS = 10         # AA00AA0000
GAP = ""                      # placeholder for the missing side of an indel
DEFAULT_TAU = 70.0            # fixed in advance
TAUS = (50.0, 70.0, 85.0)     # sensitivity table
OUTCOMES = ("correct", "honest", "silent")
CONFIDENCE_CANDIDATES = ("char_min", "word_min", "combined")
# Mainland Chinese plates never use I or O after the first character.
_CCPD_FORMAT_MAP = str.maketrans({"O": "0", "I": "1"})


# --------------------------------------------------------------------------- #
# Alignment
# --------------------------------------------------------------------------- #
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


def _distance_table(t: str, p: str) -> np.ndarray:
    n, m = len(t), len(p)
    dist = np.zeros((n + 1, m + 1), dtype=np.int64)
    dist[:, 0] = np.arange(n + 1)
    dist[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dist[i, j] = min(dist[i - 1, j] + 1, dist[i, j - 1] + 1,
                             dist[i - 1, j - 1] + (t[i - 1] != p[j - 1]))
    return dist


def levenshtein(truth: str, pred: str) -> int:
    """Unit-cost edit distance (insert, delete, substitute)."""
    return int(_distance_table(str(truth), str(pred))[-1, -1])


def align(truth: str, pred: str) -> Alignment:
    """Levenshtein distance between two strings, with the alignment.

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
    dist = _distance_table(t, p)
    pairs: list[tuple[str, str]] = []
    i, j = len(t), len(p)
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
    return Alignment(distance=int(dist[-1, -1]), pairs=tuple(reversed(pairs)))


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def cer(truth: str, pred: str) -> float:
    """Character error rate ``levenshtein / len(truth)`` (can exceed 1)."""
    if not truth:
        raise ValueError("truth must be non-empty")
    return levenshtein(truth, pred) / len(truth)


def character_accuracy(truth: str, pred: str) -> float:
    """``max(0, 1 - CER)`` -- floored so a long garbage read cannot go negative."""
    return max(0.0, 1.0 - cer(truth, pred))


def exact_match(truth: str, pred: str) -> bool:
    return str(truth) == str(pred)


# --------------------------------------------------------------------------- #
# Text rules
# --------------------------------------------------------------------------- #
def ccpd_format_rule(scored: str) -> str:
    """O->0 and I->1 at positions 2-6 of the CCPD scored string.

    Mainland plates never use I or O after the first character (none of the
    450 CCPD truths here does).  Position 1 (the city letter) is untouched.
    On a short read the rule still applies from position 2 on, since the
    true position of each character is unknown.
    """
    return scored[:1] + scored[1:].translate(_CCPD_FORMAT_MAP)


def expected_length(source: str) -> int:
    return CCPD_SCORED_CHARS if source.startswith("ccpd") else SYNTHETIC_CHARS


def scored_prediction(pred: str, source: str, format_rule: bool = True) -> str:
    """The string that is compared with the truth.

    * ``synthetic``: the whole normalised prediction.
    * ``ccpd_*``: the **last 6** alphanumerics (the province glyph and the
      "·" separator are not in the truth), then :func:`ccpd_format_rule`
      unless ``format_rule=False`` (kept only to report the rule's effect).
    """
    text = normalize_text(pred)
    if source.startswith("ccpd"):
        text = text[-CCPD_SCORED_CHARS:]
        return ccpd_format_rule(text) if format_rule else text
    return text


# --------------------------------------------------------------------------- #
# Outcome classifier
# --------------------------------------------------------------------------- #
def classify_outcome(truth: str, pred: str, confidence: float,
                     tau: float = DEFAULT_TAU) -> str:
    """``correct`` (exact match), else ``honest`` if ``confidence < tau``,
    else ``silent`` (a wrong read the OCR is confident about)."""
    if exact_match(truth, pred):
        return "correct"
    return "honest" if float(confidence) < float(tau) else "silent"


def outcome_counts(truths: Iterable[str], preds: Iterable[str],
                   confidences: Iterable[float], tau: float = DEFAULT_TAU) -> dict[str, int]:
    counts = Counter(classify_outcome(t, p, c, tau)
                     for t, p, c in zip(truths, preds, confidences))
    return {k: counts.get(k, 0) for k in OUTCOMES}


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Calibration:
    """ECE and the per-bin data for a reliability diagram.

    ``bin_edges`` has ``n_bins + 1`` entries on [0, 1]; ``count``,
    ``mean_confidence`` and ``accuracy`` have one entry per bin (NaN for an
    empty bin).
    """

    ece: float
    bin_edges: np.ndarray
    count: np.ndarray
    mean_confidence: np.ndarray
    accuracy: np.ndarray


def expected_calibration_error(confidences, correct, n_bins: int = 10,
                               scale: float = 100.0) -> Calibration:
    """``ECE = sum_b n_b / N * |acc_b - conf_b|`` over equal-width bins.

    ``confidences`` are on ``[0, scale]`` (Tesseract: 0-100) and are divided
    by ``scale``.  Bin ``b`` is ``[b/n, (b+1)/n)``; the last bin is closed so
    a confidence of exactly 1 is counted.
    """
    conf = np.asarray(confidences, dtype=np.float64) / float(scale)
    hit = np.asarray(correct, dtype=np.float64)
    if conf.shape != hit.shape or conf.ndim != 1:
        raise ValueError("confidences and correct must be 1-D and the same length")
    if conf.size == 0:
        raise ValueError("no data")
    if np.any((conf < 0) | (conf > 1) | ~np.isfinite(conf)):
        raise ValueError(f"confidences must lie in [0, {scale}]")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.minimum((conf * n_bins).astype(np.int64), n_bins - 1)
    count = np.bincount(idx, minlength=n_bins).astype(np.int64)
    conf_sum = np.bincount(idx, weights=conf, minlength=n_bins)
    hit_sum = np.bincount(idx, weights=hit, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_conf = np.where(count > 0, conf_sum / count, np.nan)
        acc = np.where(count > 0, hit_sum / count, np.nan)
    occupied = count > 0
    ece = float(np.sum(count[occupied] / conf.size
                       * np.abs(acc[occupied] - mean_conf[occupied])))
    return Calibration(ece=ece, bin_edges=edges, count=count,
                       mean_confidence=mean_conf, accuracy=acc)


def confidence_candidates(char_min: float, word_min: float, scored_len: int,
                          expected_len: int) -> dict[str, float]:
    """The three pre-registered candidates (``report_ujwal.md``)."""
    combined = 0.0 if (word_min == 0 or scored_len != expected_len) else float(char_min)
    return {"char_min": float(char_min), "word_min": float(word_min), "combined": combined}


# --------------------------------------------------------------------------- #
# Confusions and gap recovered
# --------------------------------------------------------------------------- #
def confusion_counts(alignments: Iterable) -> Counter:
    """Count ``(truth, read)`` pairs over many alignments.

    Accepts :class:`Alignment` objects or plain pair sequences (e.g. parsed
    from a CSV).  Matches are counted too (``("A", "A")``), so per-character
    error rates can be formed; gaps are ``""``.
    """
    counts: Counter = Counter()
    for ali in alignments:
        pairs = ali.pairs if isinstance(ali, Alignment) else ali
        counts.update((str(t), str(p)) for t, p in pairs)
    return counts


def confusion_rates(counts: Counter) -> dict[tuple[str, str], float]:
    """``P(read = p | truth = t)`` for every non-gap truth character."""
    totals: Counter = Counter()
    for (t, _), n in counts.items():
        if t:
            totals[t] += n
    return {(t, p): n / totals[t] for (t, p), n in counts.items() if t}


def confusion_change(method: Counter, clean: Counter) -> dict[tuple[str, str], float]:
    """Method minus clean confusion **rate** for every off-diagonal pair.

    Comparing rates (not counts) keeps the two comparable when they cover a
    different number of plates.  Positive = the method makes this confusion
    more often than Tesseract does on clean plates.
    """
    m, c = confusion_rates(method), confusion_rates(clean)
    keys = {k for k in set(m) | set(c) if k[0] != k[1]}
    return {k: m.get(k, 0.0) - c.get(k, 0.0) for k in sorted(keys)}


def gap_recovered(method: float, degraded: float, clean: float) -> float:
    """``(method - degraded) / (clean - degraded)``; NaN when there is no gap.

    1 = the clean ceiling is reached, 0 = no better than not restoring,
    negative = worse than not restoring.
    """
    gap = float(clean) - float(degraded)
    if abs(gap) < 1e-12:
        return float("nan")
    return (float(method) - float(degraded)) / gap
