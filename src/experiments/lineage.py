import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class LineageNode:
    run_id: str
    dataset_hash: str
    config_hash: str
    parent_run_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class DatasetLineageTracker:
    """Tracks immutable SHA-256 dataset/config hashes and parent-child run provenance."""

    def __init__(self) -> None:
        self._nodes: Dict[str, LineageNode] = {}

    @staticmethod
    def fingerprint(payload: Any) -> str:
        serialized = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(serialized).hexdigest()

    def register(
        self,
        run_id: str,
        dataset_summary: Any,
        config: Dict[str, Any],
        parent_run_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> LineageNode:
        if parent_run_id is not None and parent_run_id not in self._nodes:
            raise ValueError(f"Unknown parent_run_id: {parent_run_id}")
        node = LineageNode(
            run_id=run_id,
            dataset_hash=self.fingerprint(dataset_summary),
            config_hash=self.fingerprint(config),
            parent_run_id=parent_run_id,
            metadata=dict(metadata or {}),
        )
        self._nodes[run_id] = node
        return node

    def ancestry(self, run_id: str) -> List[str]:
        if run_id not in self._nodes:
            raise KeyError(f"Unknown run_id: {run_id}")
        chain: List[str] = []
        current: Optional[str] = run_id
        seen = set()
        while current is not None:
            if current in seen:
                raise RuntimeError("Cycle detected in lineage DAG")
            seen.add(current)
            chain.append(current)
            current = self._nodes[current].parent_run_id
        return chain
