"""Tests for the async-aware call helper in frameworks/ezkl_worker.py. They need no EZKL installation."""
import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frameworks import ezkl_worker as w  # noqa: E402


def test_plain_function_is_called_directly():
    assert w._call(lambda a, b=1: a + b, 2, b=3) == 5


def test_function_needing_event_loop_is_retried_inside_a_loop():
    def needs_loop(x):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            raise RuntimeError("no running event loop")
        fut = asyncio.get_running_loop().create_future()
        fut.set_result(x * 2)
        return fut

    assert w._call(needs_loop, 21) == 42


def test_other_runtime_errors_are_not_swallowed():
    def broken():
        raise RuntimeError("something else")

    with pytest.raises(RuntimeError, match="something else"):
        w._call(broken)


def test_returned_coroutine_is_awaited():
    async def coro():
        return "done"

    assert w._call(coro) == "done"


def test_timed_records_the_label():
    timings = {}
    assert w._timed("x", timings, lambda: 7) == 7
    assert "x" in timings and timings["x"] >= 0
