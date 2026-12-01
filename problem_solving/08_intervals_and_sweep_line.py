"""
================================================================================
FILE 08 (BONUS): INTERVALS & SWEEP-LINE EVENT ALGORITHMS
================================================================================
Target Level: LeetCode Medium / Quant Portfolio & Execution Assessments

THREE GOLDEN RULES FOR INTERVAL PROBLEMS `[start, end]`:
--------------------------------------------------------
1. Merging Overlapping Intervals -> **Sort by `start` time ascending!**
   Once sorted (`A.start <= B.start`), two intervals `A` and `B` overlap iff:
       `B.start <= A.end`
   And their merged union is `[A.start, max(A.end, B.end)]`!

2. Maximizing Non-Overlapping Events / Minimizing Removals ->
   **Sort by `end` time ascending!** (Greedy Earliest-Deadline-First theorem:
   finishing as early as possible leaves maximum remaining timeline for future events!)

3. Peak Concurrent Exposure / Overlapping Count (Sweep-Line Algorithm) ->
   Split every interval `[start, end)` into TWO discrete point events on the time axis:
     - `(start, +delta)`  (position opened / exposure added)
     - `(end,   -delta)`  (position closed / exposure released)
   Sort all 2N events by timestamp and compute the running prefix sum!
   *Tie-breaker rule*: If an interval `[1, 2]` and `[2, 3]` do NOT overlap at `t=2`,
   process `-delta` BEFORE `+delta` at tied timestamps (tuple `(t, -delta)` vs `(t, +delta)`!).
================================================================================
"""

from typing import List, Tuple


# ==============================================================================
# PATTERN 1: Sort by Start Time (LeetCode 56 - Merge Intervals)
# ==============================================================================
def merge_intervals(intervals: List[List[int]]) -> List[List[int]]:
    """
    PROBLEM (LeetCode 56):
    Given an array of `intervals` where `intervals[i] = [start_i, end_i]`, merge
    all overlapping intervals and return non-overlapping intervals covering the input.

    Complexity:
        Time:  O(N log N) due to sorting.
        Space: O(N) for output.
    """
    if not intervals:
        return []

    # Sort by start time ascending
    intervals.sort(key=lambda x: x[0])
    merged = [intervals[0][:]]

    for start, end in intervals[1:]:
        last_end = merged[-1][1]
        if start <= last_end:
            # Overlap! Extend the current merged interval's right boundary
            # (Need `max` because [1, 10] completely swallows [2, 5]!)
            merged[-1][1] = max(last_end, end)
        else:
            # Disjoint! Start a fresh interval
            merged.append([start, end])

    return merged


# ==============================================================================
# PATTERN 2: Sort by End Time (LeetCode 435 - Non-overlapping Intervals)
# ==============================================================================
def erase_overlap_intervals(intervals: List[List[int]]) -> int:
    """
    PROBLEM (LeetCode 435):
    Given an array of intervals `[start, end)`, return the MINIMUM number of
    intervals you need to remove to make the rest non-overlapping.

    DUAL FORMULATION (Classic Optimization Trick):
    Minimizing removals == `N - (Maximum number of mutually compatible intervals)`!
    Sort by `end` time ascending: always greedily keep the interval that finishes
    EARLIEST so we block as little future timeline as possible!

    Complexity:
        Time:  O(N log N)
        Space: O(1) extra space.
    """
    if not intervals:
        return 0

    # Sort strictly by END time!
    intervals.sort(key=lambda x: x[1])

    kept_count = 0
    prev_end = float("-inf")

    for start, end in intervals:
        if start >= prev_end:
            # Compatible with our greedy schedule -> keep it!
            kept_count += 1
            prev_end = end
        # Else: overlaps, and since current `end >= prev_end`, discarding current
        # is ALWAYS at least as good as discarding the earlier-ending one!

    return len(intervals) - kept_count


# ==============================================================================
# PATTERN 3: Sweep-Line Algorithm (LC 253 Meeting Rooms II / Peak Gross Margin)
# ==============================================================================
def peak_concurrent_notional(trades: List[Tuple[int, int, float]]) -> float:
    """
    PROBLEM (LeetCode 253 Meeting Rooms II / LC 1094 Car Pooling / Quant Risk):
    Each trade `(entry_ts, exit_ts, gross_notional)` ties up `gross_notional`
    capital over the half-open interval `[entry_ts, exit_ts)`.
    Compute the PEAK concurrent gross notional required across the entire day!
    (If `gross_notional == 1` for every item, this is literally LeetCode 253
    "Meeting Rooms II"!)

    SWEEP-LINE EVENT DECOMPOSITION:
    Convert each interval into `(entry_ts, 1, +notional)` and `(exit_ts, 0, -notional)`.
    Notice the middle tie-breaker `0` vs `1`!
    At an exact boundary timestamp `t`, exits (`0`) sort BEFORE entries (`1`), so
    capital freed at `t` can immediately fund a new trade entering at `t` without
    double-counting!

    Complexity:
        Time:  O(N log N)
        Space: O(N)
    """
    events: List[Tuple[int, int, float]] = []
    for entry_ts, exit_ts, notional in trades:
        events.append((entry_ts, 1, +notional))  # 1 = process AFTER exits at tied t
        events.append((exit_ts, 0, -notional))   # 0 = process BEFORE entries at tied t

    events.sort()

    current_notional = 0.0
    peak_notional = 0.0

    for _, _, delta in events:
        current_notional += delta
        if current_notional > peak_notional:
            peak_notional = current_notional

    return peak_notional


if __name__ == "__main__":
    assert merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]
    assert erase_overlap_intervals([[1, 2], [2, 3], [3, 4], [1, 3]]) == 1
    assert peak_concurrent_notional([(900, 1000, 5e6), (930, 1030, 8e6), (1000, 1100, 4e6)]) == 12e6
    print("File 08: All assertions passed!")