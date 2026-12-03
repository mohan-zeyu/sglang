"""Trace which spec-v2 verify rows start from the same recurrent checkpoint.

A verify block starts with the request's last committed token, so the target's
recurrent state entering the block covers ``origin_input_ids + output_ids[:-1]``.
Two rows with equal hashes of that prefix enter verify with bit-identical state
(identical token history), whatever their draft tokens are. Measurement only;
enabled by SGLANG_SPEC_CHECKPOINT_TRACE_PATH.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from array import array
from typing import IO, TYPE_CHECKING, List, Optional, Sequence

from sglang.srt.environ import envs

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req


class CheckpointTracer:
    def __init__(self, path: str):
        self._file: IO[str] = open(f"{path}.{os.getpid()}.jsonl", "a", buffering=1)
        self._step = 0

    def record(
        self,
        *,
        reqs: Sequence[Req],
        accept_lens: Sequence[int],
        still_in_batch_rows: Sequence[bool],
    ) -> None:
        rows = []
        for req, accept_len, live in zip(reqs, accept_lens, still_in_batch_rows):
            if not live or len(req.output_ids) == 0:
                continue
            prompt = array("q", req.origin_input_ids).tobytes()
            h = hashlib.blake2b(prompt, digest_size=8)
            h.update(req.output_ids[:-1].tobytes())
            rows.append(
                [
                    req.rid,
                    hashlib.blake2b(prompt, digest_size=8).hexdigest(),
                    h.hexdigest(),
                    len(req.origin_input_ids) + len(req.output_ids) - 1,
                    req.spec_verify_ct,
                    int(accept_len),
                ]
            )
        if rows:
            line = {"step": self._step, "t": time.time(), "rows": rows}
            self._file.write(json.dumps(line, separators=(",", ":")) + "\n")
        self._step += 1


_tracer: Optional[CheckpointTracer] = None
_initialized = False


def get_checkpoint_tracer() -> Optional[CheckpointTracer]:
    global _tracer, _initialized
    if not _initialized:
        path = envs.SGLANG_SPEC_CHECKPOINT_TRACE_PATH.get()
        _tracer = CheckpointTracer(path) if path else None
        _initialized = True
    return _tracer


ROW_FIELDS: List[str] = [
    "rid",
    "prompt_hash",
    "checkpoint_hash",
    "checkpoint_len",
    "verify_idx",
    "accept_len",
]
