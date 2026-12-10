import pytest

from engine.block_allocator import BlockAllocator, BlockTable, OutOfBlocksError


def test_allocate_and_free_roundtrip():
    a = BlockAllocator(num_blocks=4, block_size=16)
    ids = [a.allocate() for _ in range(4)]
    assert sorted(ids) == [0, 1, 2, 3]
    assert a.num_free_blocks == 0
    with pytest.raises(OutOfBlocksError):
        a.allocate()
    for b in ids:
        a.free(b)
    assert a.num_free_blocks == 4


def test_double_free_and_bad_id_rejected():
    a = BlockAllocator(2, 4)
    b = a.allocate()
    a.free(b)
    with pytest.raises(ValueError):
        a.free(b)
    with pytest.raises(IndexError):
        a.free(99)


def test_fork_refcount():
    a = BlockAllocator(2, 4)
    b = a.allocate()
    a.fork(b)
    assert a.ref_count(b) == 2
    a.free(b)
    assert a.num_free_blocks == 1  # still held by the other owner
    a.free(b)
    assert a.num_free_blocks == 2


@pytest.mark.parametrize("tokens,expected", [(0, 0), (1, 1), (16, 1), (17, 2), (33, 3)])
def test_blocks_needed(tokens, expected):
    assert BlockAllocator(10, 16).blocks_needed(tokens) == expected


def test_block_table_grows_and_maps_slots():
    a = BlockAllocator(8, 4)
    t = BlockTable(a)
    t.ensure_capacity(5)
    assert len(t.blocks) == 2 and t.capacity == 8
    b0, b1 = t.blocks
    assert t.slot(0) == b0 * 4
    assert t.slot(3) == b0 * 4 + 3
    assert t.slot(4) == b1 * 4
    with pytest.raises(IndexError):
        t.slot(8)
    t.ensure_capacity(8)  # already fits, no new block
    assert len(t.blocks) == 2
    t.release()
    assert a.num_free_blocks == 8 and t.blocks == []


def test_ensure_capacity_is_all_or_nothing():
    a = BlockAllocator(3, 4)
    t = BlockTable(a)
    with pytest.raises(OutOfBlocksError):
        t.ensure_capacity(13)  # needs 4 blocks, only 3 exist
    assert a.num_free_blocks == 3 and t.blocks == []
