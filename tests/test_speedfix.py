"""Speed fix for the local name pass: per-chunk answer cache, parallel chunks, bounded budgets.

Everything is invented. The stub client counts calls and never touches a network.
"""
import json
import threading
import time

import pytest

from hermes_pii import names_llm
from hermes_pii.names_llm import LocalNameModelUnavailable, NameSecondPass

EMPTY = {k: [] for k in names_llm.KINDS}


class Stub:
    """Answers with every capitalised two-word string it finds as a person. Records chunks and concurrency."""

    def __init__(self, delay=0.0, fail_on=None, model="test-org/m1"):
        self.calls, self.fail_on, self.delay = [], fail_on, delay
        self.last_model, self.max_tokens = model, 6000
        self.active = self.peak = 0
        self.lock = threading.Lock()

    def complete(self, messages, max_tokens=None, thinking=False):
        chunk = messages[1]["content"]
        with self.lock:
            self.calls.append((chunk, thinking))
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            if self.delay:
                time.sleep(self.delay)
            if self.fail_on and self.fail_on in chunk:
                return "not json", {}, "length"
            import re
            people = sorted(set(re.findall(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", chunk)))
            return json.dumps(dict(EMPTY, person=people)), {"prompt_tokens": 10, "completion_tokens": 5}, "stop"
        finally:
            with self.lock:
                self.active -= 1


def long_text(n_lines, start=0, name="Priya Ramanathan"):
    return "\n".join(f"line {i}: ring {name} about order {i} " + "x" * 60 for i in range(start, start + n_lines)) + "\n"


def test_limits_are_the_agreed_ones():
    assert names_llm.FIRST_ATTEMPT_MAX_TOKENS == 3000
    assert names_llm.RETRY_MAX_TOKENS == 3000
    assert names_llm.RETRY_REASONING_EFFORT == "low"
    assert names_llm.NAME_PASS_PARALLEL == 3


def test_same_chunk_is_asked_once_and_answer_is_reused():
    stub = Stub()
    sp = NameSecondPass(stub, max_chars=4000)
    text = "Please ring Priya Ramanathan today."
    out1 = sp.apply(text)
    out2 = sp.apply(text)
    assert out1 == out2 and "Priya" not in out1
    assert len(stub.calls) == 1
    assert sp.stats["cache_hits"] == 1 and sp.stats["cache_misses"] == 1


def test_changed_tail_only_asks_the_changed_chunk():
    stub = Stub()
    sp = NameSecondPass(stub, max_chars=1000)
    base = long_text(40)
    sp.apply(base)
    first = len(stub.calls)
    assert first >= 3
    sp.apply(base + "extra last line for Delia Whitcombe\n")
    assert len(stub.calls) - first == 1  # only the last chunk differs


def test_masking_is_identical_with_and_without_cache():
    text = long_text(30) + "and Marcus Tester called\n"
    cached = NameSecondPass(Stub(), max_chars=1000)
    cached.apply(text)
    warm = cached.apply(text)
    cold = NameSecondPass(Stub(), max_chars=1000, cache_entries=0).apply(text)
    assert warm == cold and "Priya" not in warm and "Marcus" not in warm


def test_failed_chunks_are_never_cached_and_good_ones_survive():
    stub = Stub(fail_on="BADCHUNK")
    sp = NameSecondPass(stub, max_chars=1000, parallel=1)
    text = long_text(12) + "BADCHUNK " + "y" * 900 + "\n"
    with pytest.raises(LocalNameModelUnavailable) as info:
        sp.apply(text)
    assert info.value.reason == "bad_output"
    done = len(stub.calls)
    with pytest.raises(LocalNameModelUnavailable):
        sp.apply(text)
    # the good chunks come from the cache; only the failing chunk (first try + its retry) is asked again
    assert len(stub.calls) - done == 2
    assert all(thinking for chunk, thinking in stub.calls[-1:])


def test_answer_cache_is_cleared_when_the_loaded_model_changes():
    stub = Stub(model="org/a")
    sp = NameSecondPass(stub, max_chars=4000)
    text = "Please ring Priya Ramanathan today."
    sp.apply(text)
    stub.last_model = "org/b"
    sp.apply(text)
    assert len(stub.calls) == 2


def test_cache_is_bounded_hashed_and_memory_only():
    stub = Stub()
    sp = NameSecondPass(stub, max_chars=4000, cache_entries=3)
    for i in range(6):
        sp.apply(f"Please ring Priya Ramanathan about {i}")
    assert len(sp._answers) == 3
    assert all(len(k) == 64 and int(k, 16) >= 0 for k in sp._answers)
    assert not any("Priya" in k for k in sp._answers)


def test_identical_chunks_inside_one_text_are_asked_once():
    stub = Stub()
    sp = NameSecondPass(stub, max_chars=500)
    block = "ring Priya Ramanathan\n" * 22   # 484 chars: exactly one chunk
    assert len(list(sp.chunks(block * 3))) == 3
    sp.apply(block * 3)
    assert len(stub.calls) == 1


def test_chunks_run_in_parallel_up_to_three_and_keep_order():
    stub = Stub(delay=0.15)
    sp = NameSecondPass(stub, max_chars=1000)
    text = "\n".join(f"{n} Smithers wrote on line {i} " + "z" * 40
                     for i, n in enumerate(["Aaa", "Bbb", "Ccc", "Ddd", "Eee", "Fff"] * 8)) + "\n"
    chunks = list(sp.chunks(text))
    assert len(chunks) >= 4
    started = time.perf_counter()
    persons, _ = sp.find(text)
    took = time.perf_counter() - started
    assert 2 <= stub.peak <= 3
    assert took < 0.15 * len(chunks) * 0.8  # clearly faster than one after the other
    assert persons == sorted(set(persons), key=persons.index)  # no duplicates
    assert persons[0] == "Aaa Smithers"  # first chunk's person first: chunk order is kept


def test_parallel_failure_withholds_the_whole_text():
    stub = Stub(delay=0.05, fail_on="BADCHUNK")
    sp = NameSecondPass(stub, max_chars=1000, retries=0)
    text = long_text(10) + "BADCHUNK " + "q" * 900 + "\n" + long_text(10, start=100, name="Delia Whitcombe")
    with pytest.raises(LocalNameModelUnavailable):
        sp.apply(text)


def test_timeout_in_one_parallel_chunk_raises_the_transport_reason():
    class Slow(Stub):
        def complete(self, messages, max_tokens=None, thinking=False):
            if "TIMEOUT" in messages[1]["content"]:
                raise LocalNameModelUnavailable("timeout")
            return super().complete(messages, max_tokens, thinking)

    sp = NameSecondPass(Slow(delay=0.02), max_chars=1000)
    with pytest.raises(LocalNameModelUnavailable) as info:
        sp.apply(long_text(10) + "TIMEOUT " + "w" * 900 + "\n" + long_text(10, start=50, name="Delia Whitcombe"))
    assert info.value.reason == "timeout"
