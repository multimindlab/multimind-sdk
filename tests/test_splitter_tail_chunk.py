import random

import pytest

from multimind.splitter import DocumentSplitter, TextSplitter


def _text(n):
    rng = random.Random(0)
    return "".join(rng.choice("abcdefghij ") for _ in range(n))


@pytest.mark.parametrize("n", [1750, 1800, 2600])
def test_last_chunk_is_not_a_repeat_of_the_previous_tail(n):
    text = _text(n)
    chunks = TextSplitter(chunk_size=1000, overlap=200).split_text(text)
    assert chunks[-1].endswith(text.strip()[-50:])
    for prev, last in zip(chunks, chunks[1:]):
        assert last not in prev


def test_document_splitter_total_chunks():
    doc = {"content": _text(1800), "source": "x"}
    parts = DocumentSplitter(chunk_size=1000, overlap=200).split_document(doc)
    assert [p["total_chunks"] for p in parts] == [2, 2]
