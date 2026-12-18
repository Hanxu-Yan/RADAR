
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Sequence


_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does",
    "for", "from", "how", "in", "is", "it", "of", "on", "or", "that",
    "the", "this", "to", "was", "were", "what", "when", "where", "which",
    "who", "why", "with", "would",
})


def _term_variants(term: str) -> tuple[str, ...]:
    """Preserve the original term and add one conservative English plural normalization."""

    if len(term) > 4 and term.endswith("ies"):
        return term, f"{term[:-3]}y"
    if (
        len(term) >= 3
        and term.endswith("s")
        and not term.endswith(("ss", "is", "us", "as"))
    ):
        return term, term[:-1]
    return (term,)


def tokenize(text: str) -> list[str]:
    """Normalize text while preserving single-character uppercase identifiers such as R and B."""

    terms: list[str] = []
    for raw in re.findall(r"[^\W_]+", str(text), flags=re.UNICODE):
        normalized = raw.casefold()
        if normalized in _STOPWORDS:
            continue
        if len(normalized) == 1 and not (raw.isupper() or raw.isdigit()):
            continue
        terms.extend(_term_variants(normalized))
    return terms


def bm25_scores(
    query: str,
    documents: Sequence[str],
    *,
    k1: float = 1.2,
    b: float = 0.75,
) -> list[float]:
    """Return standard BM25 scores in the same order as documents."""

    if not documents:
        return []
    query_terms = set(tokenize(query))
    if not query_terms:
        return [0.0] * len(documents)

    frequencies = [Counter(tokenize(document)) for document in documents]
    lengths = [sum(counter.values()) for counter in frequencies]
    average_length = sum(lengths) / len(lengths) or 1.0

    document_frequency: Counter[str] = Counter()
    for counter in frequencies:
        document_frequency.update(counter.keys())
    document_count = len(documents)
    idf = {
        term: math.log(
            1.0
            + (
                document_count
                - document_frequency.get(term, 0)
                + 0.5
            )
            / (document_frequency.get(term, 0) + 0.5)
        )
        for term in query_terms
    }

    scores: list[float] = []
    for counter, length in zip(frequencies, lengths):
        norm = k1 * (1.0 - b + b * length / average_length)
        score = sum(
            idf[term]
            * frequency
            * (k1 + 1.0)
            / (frequency + norm)
            for term in query_terms
            if (frequency := counter.get(term, 0))
        )
        scores.append(score)
    return scores


def rank_texts(query: str, documents: Sequence[str]) -> list[tuple[int, float]]:
    """Return only positive-score candidates, ordered by descending score with stable source positions."""

    scores = bm25_scores(query, documents)
    return sorted(
        (
            (index, score)
            for index, score in enumerate(scores)
            if score > 0.0
        ),
        key=lambda item: (-item[1], item[0]),
    )


