import pytest

from engine.block_allocator import BlockAllocator
from engine.scheduler import Scheduler, Sequence, SequenceStatus


def make(prompt_len, max_new=4, eos=None):
    return Sequence(prompt_token_ids=list(range(1, prompt_len + 1)),
                    max_new_tokens=max_new, eos_token_id=eos)


def run_to_completion(sched, token=7, max_steps=10_000):
    """Fake model: always samples `token`. Returns number of steps."""
    steps = 0
    while sched.has_unfinished():
        out = sched.schedule()
        assert not out.is_empty or out.aborted_seqs or out.preempted_seqs
        for s in out.prefill_seqs + out.decode_seqs:
            sched.append_token(s, token)
        steps += 1
        assert steps < max_steps, "scheduler livelock"
    return steps


def test_prefill_then_decode_and_finish():
    a = BlockAllocator(16, 4)
    s = Scheduler(a)
    seq = make(5, max_new=3)
    s.add_request(seq)

    out = s.schedule()
    assert out.prefill_seqs == [seq] and out.num_batched_tokens == 5
    s.append_token(seq, 7)
    out = s.schedule()
    assert out.decode_seqs == [seq] and out.num_batched_tokens == 1
    s.append_token(seq, 7)
    s.schedule()
    s.append_token(seq, 7)
    assert seq.status is SequenceStatus.FINISHED
    assert seq.output_token_ids == [7, 7, 7]
    assert a.num_free_blocks == 16  # everything returned


def test_eos_finishes_early():
    a = BlockAllocator(16, 4)
    s = Scheduler(a)
    seq = make(3, max_new=50, eos=2)
    s.add_request(seq)
    s.schedule()
    s.append_token(seq, 2)
    assert seq.status is SequenceStatus.FINISHED and not s.has_unfinished()


def test_continuous_batching_admits_new_request_mid_flight():
    """A request arriving later joins the running batch without waiting."""
    s = Scheduler(BlockAllocator(64, 4))
    long_seq = make(4, max_new=20)
    s.add_request(long_seq)
    out = s.schedule()
    s.append_token(long_seq, 7)

    short = make(4, max_new=2)
    s.add_request(short)
    out = s.schedule()
    assert out.decode_seqs == [long_seq] and out.prefill_seqs == [short]


def test_max_num_seqs_and_token_budget_respected():
    s = Scheduler(BlockAllocator(1000, 4), max_num_seqs=2, max_num_batched_tokens=10)
    seqs = [make(4) for _ in range(4)]
    for q in seqs:
        s.add_request(q)
    out = s.schedule()
    assert len(out.prefill_seqs) == 2 and out.num_batched_tokens == 8
    assert len(s.waiting) == 2


def test_fcfs_no_queue_jumping():
    s = Scheduler(BlockAllocator(1000, 4), max_num_batched_tokens=10)
    big, small = make(8), make(2)
    first = make(4)
    for q in (first, big, small):
        s.add_request(q)
    out = s.schedule()
    # budget 10: `first` (4) fits, `big` (8) doesn't -> stop, `small` must wait.
    assert out.prefill_seqs == [first]
    assert list(s.waiting) == [big, small]


def test_preemption_when_cache_full_and_everything_completes():
    # 4 blocks * 4 slots = 16 KV slots shared by 2 seqs needing 4+8 = 12 each.
    a = BlockAllocator(4, 4)
    s = Scheduler(a)
    x, y = make(4, max_new=8), make(4, max_new=8)
    s.add_request(x)
    s.add_request(y)
    preempted = []
    steps = 0
    while s.has_unfinished():
        out = s.schedule()
        preempted += out.preempted_seqs
        for q in out.prefill_seqs + out.decode_seqs:
            s.append_token(q, 7)
        assert a.num_used_blocks <= a.num_blocks
        steps += 1
        assert steps < 1000
    assert preempted, "expected at least one preemption"
    assert preempted[0] is y  # youngest is evicted, oldest keeps progressing
    assert x.status is y.status is SequenceStatus.FINISHED
    assert len(x.output_token_ids) == len(y.output_token_ids) == 8
    assert a.num_free_blocks == 4


def test_request_that_can_never_fit_is_aborted():
    s = Scheduler(BlockAllocator(2, 4))  # 8 slots total
    too_long = make(20)
    ok = make(3)
    s.add_request(too_long)
    s.add_request(ok)
    out = s.schedule()
    assert out.aborted_seqs == [too_long] and too_long.status is SequenceStatus.ABORTED
    assert out.prefill_seqs == [ok]


def test_abort_running_frees_blocks():
    a = BlockAllocator(8, 4)
    s = Scheduler(a)
    q = make(6)
    s.add_request(q)
    s.schedule()
    assert a.num_used_blocks == 2
    s.abort(q)
    assert a.num_free_blocks == 8 and not s.has_unfinished()


def test_many_requests_stress_no_leak():
    a = BlockAllocator(20, 4)
    s = Scheduler(a, max_num_seqs=8, max_num_batched_tokens=64)
    for i in range(50):
        s.add_request(make(1 + i % 9, max_new=1 + (i * 7) % 13))
    run_to_completion(s)
    assert a.num_free_blocks == 20


def test_invalid_sequence_rejected():
    with pytest.raises(ValueError):
        Sequence(prompt_token_ids=[], max_new_tokens=3)
    with pytest.raises(ValueError):
        Sequence(prompt_token_ids=[1], max_new_tokens=0)


def test_abort_after_finish_keeps_finished():
    a = BlockAllocator(8, 4)
    s = Scheduler(a)
    q = make(3, max_new=1)
    s.add_request(q)
    s.schedule()
    s.append_token(q, 7)
    assert q.status is SequenceStatus.FINISHED
    s.abort(q)
    assert q.status is SequenceStatus.FINISHED
    assert a.num_free_blocks == 8


def test_abort_waiting_request():
    s = Scheduler(BlockAllocator(8, 4), max_num_seqs=1)
    first, second = make(3), make(3)
    s.add_request(first)
    s.add_request(second)
    s.schedule()                       # only `first` admitted
    s.abort(second)
    assert second.status is SequenceStatus.ABORTED and list(s.waiting) == []
