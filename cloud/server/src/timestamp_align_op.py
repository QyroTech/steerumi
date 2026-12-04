"""Nearest-neighbor lookup on a sorted timestamp sequence."""

import bisect
from typing import Sequence


def nearest_sorted_index(sorted_ts: Sequence[float], query_ts: float) -> int:
    """Return the index nearest to ``query_ts`` in ascending ``sorted_ts``, or 0 if empty."""
    n = len(sorted_ts)
    if n == 0:
        return 0
    pos = bisect.bisect_left(sorted_ts, query_ts)
    if pos == 0:
        return 0
    if pos == n:
        return n - 1
    before = sorted_ts[pos - 1]
    after = sorted_ts[pos]
    if abs(query_ts - before) <= abs(query_ts - after):
        return pos - 1
    return pos
