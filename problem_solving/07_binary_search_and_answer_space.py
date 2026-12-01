"""
================================================================================
FILE 07 (BONUS): BINARY SEARCH & SEARCHING THE ANSWER SPACE
================================================================================
Target Level: LeetCode Medium / Quant Numerical & Optimization Assessments

WHY BEGINNERS GET INFINITE LOOPS IN BINARY SEARCH (AND HOW NEVER TO):
---------------------------------------------------------------------
Forget memorizing 5 fragile `left <= right` vs `left < right` variants!
View Binary Search through **Monotonic Step Functions** (just like bisection
root-finding in numerical methods):

Suppose over an integer domain `[lo, hi]`, we have a Boolean condition `feasible(x)`
that transitions monotonically from `False` to `True`:
    x:            lo   lo+1  lo+2  ...  x*   x*+1  ...  hi
    feasible(x):   F     F     F   ...   T     T   ...   T

We want the **FIRST `x` where `feasible(x)` is `True`** (the minimal valid `x*`):
    while lo < hi:
        mid = lo + (hi - lo) // 2    # Rounds DOWN toward `lo` (never equals `hi`!)
        if feasible(mid):
            hi = mid                 # `mid` works! Keep `mid` in search space `[lo, mid]`
        else:
            lo = mid + 1             # `mid` failed! Exclude `mid` -> `[mid + 1, hi]`
    return lo                        # Terminates cleanly at `lo == hi == x*`!

WHY THIS NEVER INFINITE-LOOPS:
Because `lo < hi` implies `mid < hi`:
  - Branch 1 sets `hi = mid < old_hi` (strictly shrinks interval!).
  - Branch 2 sets `lo = mid + 1 > old_lo` (strictly shrinks interval!).
Zero off-by-one bugs, ever!

WHEN TO USE "BINARY SEARCH ON THE ANSWER SPACE":
------------------------------------------------
Trigger Phrase: "Minimize the maximum X..." OR "Find the minimum capacity / speed /
capital K such that a task can be completed within H steps."
Whenever checking *whether* a proposed answer `X` works (`feasible(X)`) takes O(N)
greedy simulation, AND `X` works => `X + 1` also works (monotonicity!), wrap
`feasible(X)` inside Binary Search for O(N log(Range)) total time!
================================================================================
"""

import math
from typing import List


# ==============================================================================
# PATTERN 1: Binary Search on Answer Space (LeetCode 875 - Koko / VWAP Execution)
# ==============================================================================
def min_execution_rate(order_buckets: List[int], max_hours: int) -> int:
    """
    PROBLEM (LeetCode 875 - Koko Eating Bananas, reframed in Execution Terms):
    You have `len(order_buckets)` independent parent orders of sizes `order_buckets[i]`.
    Each hour, your execution engine can work on at most ONE parent order and slice
    up to `rate` lots per hour (if an order has `< rate` lots left, it finishes
    that order and waits until next hour).
    Find the MINIMUM integer hourly execution `rate` to clear all parent orders
    within `max_hours`!

    MONOTONICITY CHECK:
    - Minimum possible rate: `lo = 1` lot/hour.
    - Maximum needed rate:   `hi = max(order_buckets)` (clears every bucket in 1 hr!).
    - Given candidate `rate`, total hours needed is `sum(ceil(b / rate) for b in buckets)`.
    - If `rate` finishes within `max_hours`, any `rate' > rate` ALSO finishes within
      `max_hours` -> `[False, False, ..., True, True]`!

    Complexity:
        Time:  O(N * log(max(order_buckets)))
        Space: O(1)
    """
    def can_clear_in_time(rate: int) -> bool:
        # Trick: ceil(a / b) in exact integer arithmetic is `(a + b - 1) // b`
        hours_needed = sum((bucket + rate - 1) // rate for bucket in order_buckets)
        return hours_needed <= max_hours

    lo, hi = 1, max(order_buckets)

    while lo < hi:
        mid = (lo + hi) // 2
        if can_clear_in_time(mid):
            hi = mid      # `mid` is feasible; try to find an even smaller rate
        else:
            lo = mid + 1  # `mid` is too slow; rate MUST be at least `mid + 1`

    return lo


# ==============================================================================
# PATTERN 2: Piecewise Monotonic Search (LC 33 - Search in Rotated Sorted Array)
# ==============================================================================
def search_rotated_sorted_array(nums: List[int], target: int) -> int:
    """
    PROBLEM (LeetCode 33 - Top-10 Most Asked Medium Interview Question):
    A strictly increasing array `[0, 1, 2, 4, 5, 6, 7]` was rotated at an unknown
    pivot to `[4, 5, 6, 7, 0, 1, 2]`. Given `target`, return its index in O(log N)
    time, or `-1` if absent.

    KEY STRUCTURAL INVARIANT:
    Slice a rotated sorted array at ANY midpoint `mid`: AT LEAST ONE HALF
    (`[lo..mid]` OR `[mid..hi]`) MUST BE STRICTLY SORTED (contiguous without wrap-around)!
    How do we know which half is cleanly sorted?
      - Check `nums[lo] <= nums[mid]`!
        - If True: Left half `[lo..mid]` is sorted! We can trivially test whether
          `nums[lo] <= target < nums[mid]`! If yes, go left; else go right!
        - If False: Right half `[mid..hi]` MUST be sorted! Test whether
          `nums[mid] < target <= nums[hi]`! If yes, go right; else go left!

    Complexity:
        Time:  O(log N)
        Space: O(1)
    """
    lo, hi = 0, len(nums) - 1

    while lo <= hi:
        mid = (lo + hi) // 2
        if nums[mid] == target:
            return mid

        # Case A: Left half [lo .. mid] is cleanly sorted
        if nums[lo] <= nums[mid]:
            if nums[lo] <= target < nums[mid]:
                hi = mid - 1
            else:
                lo = mid + 1
        # Case B: Right half [mid .. hi] is cleanly sorted
        else:
            if nums[mid] < target <= nums[hi]:
                lo = mid + 1
            else:
                hi = mid - 1

    return -1


# ==============================================================================
# PATTERN 3: Quant Classic - Continuous Implied Volatility Bisection / Brent Idea
# ==============================================================================
def implied_vol_bisection(
    market_call_price: float, S: float, K: float, T: float, r: float
) -> float:
    """
    CONNECTING DSA TO YOUR DERIVATIVES PRICING ENGINE:
    Black-Scholes Call price C(sigma) has strictly positive Vega (dC/dsigma > 0),
    meaning `C(sigma)` is strictly monotonically increasing on `sigma in (0, inf)`!
    Continuous Binary Search (Bisection) is 100% guaranteed to bracket Implied Vol
    even when Newton-Raphson explodes near deep OTM wings where Vega -> 0!
    """
    def norm_cdf(x: float) -> float:
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    def bs_call(sigma: float) -> float:
        d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        return S * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)

    lo, hi = 1e-6, 5.0  # 0.0001% to 500% annualized vol
    for _ in range(60):  # 2^-60 shrinks interval to ~10^-18 machine precision!
        mid = 0.5 * (lo + hi)
        if bs_call(mid) < market_call_price:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


if __name__ == "__main__":
    assert min_execution_rate([3, 6, 7, 11], 8) == 4
    assert search_rotated_sorted_array([4, 5, 6, 7, 0, 1, 2], 0) == 4
    iv = implied_vol_bisection(market_call_price=10.45058, S=100, K=100, T=1.0, r=0.05)
    assert abs(iv - 0.20) < 1e-4
    print("File 07: All assertions passed!")
