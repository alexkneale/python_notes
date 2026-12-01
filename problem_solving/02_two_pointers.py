"""
================================================================================
FILE 02: TWO POINTERS
================================================================================
Target Level: LeetCode Medium / Quant Coding Assessments

MATHEMATICAL INTUITION (WHY TWO POINTERS WORKS):
------------------------------------------------
Suppose you are searching over pairs of indices (L, R) with 0 <= L < R < N.
Naively, the search space is an upper-triangular N x N grid containing N(N-1)/2
pairs -> O(N^2).

When we initialize `L = 0` and `R = N - 1`, we stand at the TOP-RIGHT corner
of the index matrix (row L=0, column R=N-1).
If the array is sorted (or has a monotonic objective), a single test at (L, R)
lets us prove mathematically that EITHER:
  - Every remaining pair (L, r) in row L is suboptimal -> increment `L += 1`
    (eliminating an ENTIRE ROW of candidates in O(1)!), OR
  - Every remaining pair (l, R) in column R is suboptimal -> decrement `R -= 1`
    (eliminating an ENTIRE COLUMN of candidates in O(1)!).

Since there are N rows and N columns, we can take at most N steps before `L == R`.
Thus O(N^2) collapses to O(N) time and O(1) extra space!

THREE FLAVORS OF TWO POINTERS:
------------------------------
1. Converging (Opposite Ends): `L = 0, R = N - 1` moving inward (2Sum Sorted,
   3Sum, Container With Most Water, Valid Palindrome).
2. Parallel (Two Arrays / Merge): `i = 0` on array A, `j = 0` on array B
   (synchronizing two irregular timestamped market tick streams!).
3. Fast & Slow (Floyd's Tortoise & Hare): `slow` moves 1 step, `fast` moves 2
   steps (cycle detection, finding middle of linked list, in-place array compaction).
================================================================================
"""

from typing import List, Tuple


# ==============================================================================
# PATTERN 1: Converging Pointers + Deduplication (LeetCode 15 - 3Sum)
# ==============================================================================
def three_sum(nums: List[int]) -> List[List[int]]:
    """
    PROBLEM:
    Given an integer array `nums`, return all UNIQUE triplets `[nums[i], nums[j], nums[k]]`
    such that `i != j != k` and `nums[i] + nums[j] + nums[k] == 0`.
    Notice: Solution set must NOT contain duplicate triplets!

    STRATEGY:
    1. Sort `nums` in O(N log N). Why?
       - Sorting unlocks O(N) converging Two Pointers for the inner 2Sum problem.
       - Sorting places identical numbers adjacent to each other, making duplicate
         skipping trivial without tuple-hashing overhead!
    2. Outer loop fixes `nums[i]`. Now we need `nums[L] + nums[R] == -nums[i]`
       for `L = i + 1` and `R = N - 1`.
    3. Early termination: Since `nums` is sorted, if `nums[i] > 0`, no elements
       to its right can sum with it to 0 -> `break` immediately!

    Complexity:
        Time:  O(N log N) sort + O(N^2) nested two-pointer scan = O(N^2).
        Space: O(1) extra space (excluding output and Python's Timsort scratch space).
    """
    nums.sort()
    n = len(nums)
    results = []

    for i in range(n - 2):
        # Optimization: smallest element in triplet is already > 0 -> impossible!
        if nums[i] > 0:
            break

        # Deduplication Rule 1: Skip duplicate values for the anchor `i`
        if i > 0 and nums[i] == nums[i - 1]:
            continue

        left = i + 1
        right = n - 1

        while left < right:
            total = nums[i] + nums[left] + nums[right]

            if total < 0:
                # Sum is too small; since array is sorted ascending, ONLY moving
                # `left` rightward can increase the sum.
                left += 1
            elif total > 0:
                # Sum is too large; ONLY moving `right` leftward can decrease it.
                right -= 1
            else:
                # Exact match found!
                results.append([nums[i], nums[left], nums[right]])
                left += 1
                right -= 1

                # Deduplication Rule 2: Advance `left` past identical values
                while left < right and nums[left] == nums[left - 1]:
                    left += 1
                # Deduplication Rule 3: Retreat `right` past identical values
                while left < right and nums[right] == nums[right + 1]:
                    right -= 1

    return results


# ==============================================================================
# PATTERN 2: Bottleneck Elimination (LeetCode 11 - Container With Most Water)
# ==============================================================================
def max_area_container(height: List[int]) -> int:
    """
    PROBLEM:
    Given `n` vertical lines where line `i` has height `height[i]`, find two lines
    that together with the x-axis form a container holding the maximum water:
        Area(L, R) = (R - L) * min(height[L], height[R])
    Notice: `height` is NOT sorted! Why does Two Pointers still work?!

    RIGOROUS PROOF BY ELIMINATION (Interviewers LOVE hearing this):
    Start at maximum width: `L = 0`, `R = N - 1`.
    Suppose without loss of generality that `height[L] <= height[R]`.
    Consider ANY other pair `(L, r)` that keeps `L` fixed and moves `R` inward (`L < r < R`):
        1. Width strictly shrinks: `(r - L) < (R - L)`.
        2. Height is capped by the shorter wall `height[L]`:
               min(height[L], height[r]) <= height[L] = min(height[L], height[R]).
    Therefore, `Area(L, r) < Area(L, R)` for EVERY `r` between `L` and `R`!
    We have just proven mathematically that line `L` can NEVER form a larger
    container with any inner partner—so discarding `L` (`L += 1`) is 100% safe!

    Complexity:
        Time:  O(N) - single pass.
        Space: O(1).
    """
    left, right = 0, len(height) - 1
    best_area = 0

    while left < right:
        width = right - left
        # Always move the bottleneck (shorter) wall inward
        if height[left] <= height[right]:
            best_area = max(best_area, width * height[left])
            left += 1
        else:
            best_area = max(best_area, width * height[right])
            right -= 1

    return best_area


# ==============================================================================
# PATTERN 3: Quant Application - As-Of Join on Irregular Time Series
# ==============================================================================
def asof_join_quotes_to_trades(
    trade_times: List[int],
    quote_times: List[int],
    quote_mid_prices: List[float],
) -> List[Tuple[int, float]]:
    """
    QUANT INTERVIEW CLASSIC (Equivalent to `pandas.merge_asof`):
    You have two sorted, irregularly spaced nanosecond timestamp arrays:
      - `trade_times`: timestamps when executions occurred.
      - `quote_times` & `quote_mid_prices`: NBBO quote updates.
    For each trade at time `t`, find the most recent quote mid-price at or BEFORE `t`
    (strictly avoiding lookahead bias!). Return `(t, NaN)` if no quote occurred yet.

    INSIGHT (Monotonic Parallel Pointers):
    Because `trade_times` is non-decreasing, the index `q_idx` of the latest valid
    quote for `trade_times[i]` is ALSO monotonically non-decreasing!
    We NEVER reset `q_idx` back to 0!

    Complexity:
        Time:  O(len(trades) + len(quotes)) - each pointer only moves forward!
        Space: O(1) auxiliary space.
    """
    result = []
    q_idx = -1
    num_quotes = len(quote_times)

    for t in trade_times:
        # Advance quote pointer while the NEXT quote happened at or before trade time `t`
        while (q_idx + 1) < num_quotes and quote_times[q_idx + 1] <= t:
            q_idx += 1

        if q_idx == -1:
            result.append((t, float("nan")))
        else:
            result.append((t, quote_mid_prices[q_idx]))

    return result


if __name__ == "__main__":
    assert three_sum([-1, 0, 1, 2, -1, -4]) == [[-1, -1, 2], [-1, 0, 1]]
    assert max_area_container([1, 8, 6, 2, 5, 4, 8, 3, 7]) == 49
    joined = asof_join_quotes_to_trades(
        trade_times=[100, 105, 120],
        quote_times=[102, 104, 105, 115, 125],
        quote_mid_prices=[50.0, 50.1, 50.2, 50.5, 50.9],
    )
    assert joined[1] == (105, 50.2) and joined[2] == (120, 50.5)
    print("File 02: All assertions passed!")
