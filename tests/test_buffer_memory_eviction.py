"""BufferMemory must evict old messages, not hang, when the token limit is reached.

The limit is checked against the incoming message, so the buffer itself is
still within ``max_tokens`` when the first message has to go.
"""

import asyncio

import pytest

from multimind.memory.buffer import BufferMemory
from multimind.memory.buffer_window import BufferWindowMemory


def _fail_on_endless_eviction(memory, limit=50):
    """Turn an eviction loop that makes no progress into a failure."""
    calls = 0
    remove_oldest = memory._remove_oldest

    def counted():
        nonlocal calls
        calls += 1
        if calls > limit:
            raise AssertionError("add_message() keeps evicting without making room")
        remove_oldest()

    memory._remove_oldest = counted
    return memory


def _add_all(memory, contents):
    async def run():
        for i, content in enumerate(contents):
            await memory.add_message({"role": "user", "content": content}, {"n": i})

    asyncio.run(run())


def _contents(memory):
    return [message["content"] for message in memory.messages]


@pytest.mark.parametrize("strategy", ["sliding", "fifo", "lru"])
def test_oldest_message_is_evicted_when_the_new_one_does_not_fit(strategy):
    memory = _fail_on_endless_eviction(BufferMemory(max_tokens=10, strategy=strategy))
    _add_all(memory, ["a b c d", "e f g h", "i j k l"])

    assert _contents(memory) == ["e f g h", "i j k l"]
    assert memory.total_tokens == 8
    assert memory.message_tokens == [4, 4]
    assert [m["metadata"] for m in memory.get_messages_with_metadata()] == [{"n": 1}, {"n": 2}]


def test_several_messages_are_evicted_for_one_large_message():
    memory = _fail_on_endless_eviction(BufferMemory(max_tokens=10))
    _add_all(memory, ["a b c", "d e f", "g h i", "1 2 3 4 5 6 7"])

    assert _contents(memory) == ["g h i", "1 2 3 4 5 6 7"]
    assert memory.total_tokens == 10


def test_max_messages_keeps_the_newest_messages():
    memory = _fail_on_endless_eviction(BufferMemory(max_messages=2))
    _add_all(memory, ["a", "b", "c", "d"])

    assert _contents(memory) == ["c", "d"]


def test_token_window_larger_than_the_buffer_limit():
    memory = _fail_on_endless_eviction(
        BufferWindowMemory(window_type="tokens", window_value=100, max_tokens=10)
    )
    _add_all(memory, ["a b c d", "e f g h", "i j k l"])

    assert _contents(memory) == ["e f g h", "i j k l"]
