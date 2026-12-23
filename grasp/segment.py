"""Stage 1: split text into paragraph nodes."""

from __future__ import annotations

import re

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[A-Z0-9@])|(?<=[.!?])\s+(?=[a-z])")


def word_count(text: str) -> int:
    return len(text.split())


def split_sentences(text: str) -> list[str]:
    parts = [s.strip() for s in _SENT_SPLIT.split(text)]
    return [s for s in parts if s]


def split_paragraphs(text: str) -> list[str]:
    """Blank lines separate paragraphs; if there are none, single newlines do."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if re.search(r"\n\s*\n", text):
        raw = re.split(r"\n\s*\n", text)
    else:
        raw = text.split("\n")
    return [" ".join(p.split()) for p in raw if p.strip()]


def _pack_sentences(sentences: list[str], max_tokens: int) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for sent in sentences:
        n = word_count(sent)
        if current and size + n > max_tokens:
            chunks.append(" ".join(current))
            current, size = [], 0
        if n > max_tokens:
            # A single run-on sentence: hard split by words.
            words = sent.split()
            for i in range(0, len(words), max_tokens):
                chunks.append(" ".join(words[i : i + max_tokens]))
            continue
        current.append(sent)
        size += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def segment(text: str, max_tokens: int = 200, min_words: int = 5) -> list[str]:
    """Text -> list of node texts.

    Paragraphs longer than ``max_tokens`` words are split by sentence. Very short
    paragraphs (headings, stray lines) are merged into the previous node.
    """
    nodes: list[str] = []
    for para in split_paragraphs(text):
        if word_count(para) <= max_tokens:
            pieces = [para]
        else:
            pieces = _pack_sentences(split_sentences(para), max_tokens)
        for piece in pieces:
            if nodes and word_count(piece) < min_words and word_count(nodes[-1]) + word_count(piece) <= max_tokens:
                nodes[-1] = f"{nodes[-1]} {piece}"
            elif nodes and word_count(nodes[-1]) < min_words:
                nodes[-1] = f"{nodes[-1]} {piece}"
            else:
                nodes.append(piece)
    return nodes
