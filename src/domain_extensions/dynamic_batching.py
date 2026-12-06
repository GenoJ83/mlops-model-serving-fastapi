from typing import Any, Callable, List


class MicroBatchAccumulator:
    """Accumulates inference requests and flushes when max_batch_size is reached."""

    def __init__(self, max_batch_size: int = 8) -> None:
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be >= 1")
        self.max_batch_size = max_batch_size
        self._buffer: List[Any] = []
        self.flushed_batches: int = 0

    def enqueue(self, item: Any, batch_fn: Callable[[List[Any]], List[Any]]) -> List[Any]:
        self._buffer.append(item)
        if len(self._buffer) >= self.max_batch_size:
            return self.flush(batch_fn)
        return []

    def flush(self, batch_fn: Callable[[List[Any]], List[Any]]) -> List[Any]:
        if not self._buffer:
            return []
        batch = list(self._buffer)
        self._buffer.clear()
        self.flushed_batches += 1
        return batch_fn(batch)
