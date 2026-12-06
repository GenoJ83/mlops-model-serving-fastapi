from src.domain_extensions.dynamic_batching import MicroBatchAccumulator


def test_micro_batch_flushing():
    acc = MicroBatchAccumulator(max_batch_size=3)
    fn = lambda xs: [x * 10 for x in xs]
    assert acc.enqueue(1, fn) == []
    assert acc.enqueue(2, fn) == []
    assert acc.enqueue(3, fn) == [10, 20, 30]
    assert acc.enqueue(4, fn) == []
    assert acc.flush(fn) == [40]
    assert acc.flushed_batches == 2
