"""
================================================================================
FILE 01: ARRAYS, HASHING & PREFIX SUMS
================================================================================
Target Level: LeetCode Medium / Quant Coding Assessments

MATHEMATICAL & CS FOUNDATIONS FOR FIRST-TIME LEARNERS:
------------------------------------------------------
1. Dynamic Arrays (Python `list`):
   - Stored as a contiguous block of pointers in RAM.
   - Indexing `arr[i]` is O(1) because memory address = base_addr + i * 8 bytes.
   - Appending `arr.append(x)` is O(1) *amortized* (Python over-allocates space
     so resizing only happens logarithmically often).
   - CRITICAL TRAP: `arr.pop(0)` or `arr.insert(0, x)` or `x in arr` are ALL O(N)!
     Deleting from index 0 forces Python to shift N-1 elements left in memory.
     Inside an O(N) loop, a hidden `x in arr` silently turns your code into O(N^2),
     causing "Time Limit Exceeded" (TLE) on inputs of N = 10^5.

2. Hash Tables (Python `dict` and `set`):
   - Under the hood, a `dict` is an array of buckets indexed by `hash(key) % size`.
   - Lookup (`key in d`), Insertion (`d[key] = val`), and Deletion (`del d[key]`)
     are ALL O(1) average time!
   - Keys MUST be immutable ("hashable"): `int`, `float`, `str`, `tuple` work;
     `list`, `set`, `dict` CANNOT be keys because mutating them would change
     their hash and lose them inside the table.
   - Tip: Convert a `list` to a `tuple(my_list)` if you need to hash a sequence/state!

3. Prefix Sums (Discrete Integration):
   - Given a series x_0, x_1, ..., x_{n-1} (think daily log-returns or PnL ticks),
     define the prefix sum P_k = sum_{i=0}^{k-1} x_i, with P_0 = 0.
   - Any contiguous subarray sum from index `i` to `j` (inclusive) is simply:
         sum(x[i : j+1]) = P_{j+1} - P_i
   - Just like the Fundamental Theorem of Calculus (integral from a to b = F(b) - F(a)),
     prefix sums turn O(N) range-sum queries into O(1) subtraction!

WHEN TO USE THIS PATTERN:
-------------------------
- You need O(1) historical lookups ("Have I seen value X before, and where?").
- You are counting frequencies or grouping items by an invariant property.
- You see the words "contiguous subarray sum equals K / divisible by K" ->
  NOTE: If numbers can be NEGATIVE (like PnL or returns), Sliding Window FAILS!
  Prefix Sum + Hash Map is the exact mathematical tool required.
================================================================================
"""

from collections import defaultdict, Counter
from typing import List


# ==============================================================================
# PATTERN 1: Canonical Equivalence & Hashing (LeetCode 49 - Group Anagrams)
# ==============================================================================
def group_anagrams(strs: List[str]) -> List[List[str]]:
    """
    PROBLEM:
    Given an array of strings, group the anagrams together.
    Example: ["eat", "tea", "tan", "ate", "nat", "bat"]
          -> [["eat", "tea", "ate"], ["tan", "nat"], ["bat"]]

    CORE INSIGHT (Equivalence Classes):
    In mathematics, we group objects into equivalence classes by mapping them
    to a canonical invariant representation f(x) such that:
        x ~ y  <==>  f(x) == f(y)

    Approach A: Sort each string -> f("eat") = "aet". Cost per string of length K
                is O(K log K).
    Approach B (Optimal): Map each string to its 26-letter frequency vector!
                f("eat") = (1, 0, 0, 0, 1, ..., 1, ...) as a 26-tuple.
                Since tuples are immutable, this 26-tuple is a valid `dict` key!
                Cost per string is strictly O(K).

    Complexity:
        Time:  O(N * K), where N = number of strings, K = max string length.
        Space: O(N * K) to store the grouped outputs in the hash map.
    """
    # defaultdict(list) automatically creates an empty [] if a key doesn't exist yet,
    # avoiding messy `if key not in d: d[key] = []` boilerplate.
    groups = defaultdict(list)

    for word in strs:
        # Fixed-size array of 26 zeros for lowercase 'a' through 'z'
        char_counts = [0] * 26
        for ch in word:
            # ord(ch) - ord('a') maps 'a'->0, 'b'->1, ..., 'z'->25
            char_counts[ord(ch) - ord('a')] += 1

        # Lists are mutable (unhashable), so convert to `tuple` for O(1) hashing
        canonical_key = tuple(char_counts)
        groups[canonical_key].append(word)

    return list(groups.values())


# ==============================================================================
# PATTERN 2: Prefix Sum + Hash Map (LeetCode 560 - Subarray Sum Equals K)
# ==============================================================================
def subarray_sum_equals_k(nums: List[int], k: int) -> int:
    """
    PROBLEM:
    Given an integer array `nums` (which MAY contain negative numbers and zeros!)
    and an integer `k`, return the total number of contiguous subarrays whose
    sum equals `k`.

    QUANT CONTEXT:
    Imagine `nums` is a stream of tick-by-tick PnL changes (positive and negative).
    How many historical trading intervals produced an exact net PnL of `k`?

    MATHEMATICAL DERIVATION:
    Let P[j] be the cumulative sum from index 0 up to current index j.
    We want to count how many earlier starting indices (i + 1) satisfy:
        P[j] - P[i] == k
    Rearranging algebraically:
        P[i] == P[j] - k

    As we iterate j from 0 to N-1 maintaining `current_prefix_sum` (which is P[j]),
    we simply ask our hash map:
        "How many times in the past did a prefix sum equal (current_prefix_sum - k)?"
    Each occurrence corresponds to a valid subarray ending at j!

    CRITICAL BASE CASE:
    Before processing any elements, we have an "empty prefix" of sum 0 occurring ONCE:
        prefix_counts = {0: 1}
    Why? Suppose `nums = [5]` and `k = 5`. At index 0, `current_prefix_sum = 5`.
    We look up `5 - 5 = 0`. Without `{0: 1}`, we would miss subarrays that start
    at index 0!

    Complexity:
        Time:  O(N) - single pass through `nums`, O(1) hash operations per step.
        Space: O(N) - hash map stores at most N+1 distinct prefix sums.
    """
    # Maps {historical_prefix_sum: number_of_times_seen_so_far}
    prefix_counts = defaultdict(int)
    prefix_counts[0] = 1  # Base case: empty prefix has sum 0

    current_prefix_sum = 0
    valid_subarrays = 0

    for x in nums:
        current_prefix_sum += x
        target_prior_prefix = current_prefix_sum - k

        # Step 1: Query history BEFORE recording current_prefix_sum
        # (If k == 0, recording first would falsely match current index with itself!)
        if target_prior_prefix in prefix_counts:
            valid_subarrays += prefix_counts[target_prior_prefix]

        # Step 2: Record current prefix sum into history
        prefix_counts[current_prefix_sum] += 1

    return valid_subarrays


# ==============================================================================
# PATTERN 3: Prefix & Suffix Accumulation (LeetCode 238 - Product Except Self)
# ==============================================================================
def product_except_self(nums: List[int]) -> List[int]:
    """
    PROBLEM:
    Given an integer array `nums`, return an array `answer` such that `answer[i]`
    is equal to the product of all elements of `nums` except `nums[i]`.
    Constraint: Must run in O(N) time and WITHOUT using the division operator!
    (Division fails anyway if `nums` contains zeros!)

    MATHEMATICAL INSIGHT:
    Split the product around index `i` into two independent halves:
        answer[i] = (nums[0] * ... * nums[i-1]) * (nums[i+1] * ... * nums[N-1])
                  = LeftPrefixProduct[i]        * RightSuffixProduct[i]

    Instead of allocating two extra arrays of size N, we compute LeftPrefixProduct
    directly into `answer` in Pass 1 (left-to-right), and multiply by a running
    scalar `right_product` in Pass 2 (right-to-left) for O(1) auxiliary space!

    Complexity:
        Time:  O(N) - two linear passes.
        Space: O(1) extra space (excluding the output array).
    """
    n = len(nums)
    answer = [1] * n

    # Pass 1 (Left -> Right): After step i, answer[i] holds product of nums[0..i-1]
    left_running_prod = 1
    for i in range(n):
        answer[i] = left_running_prod
        left_running_prod *= nums[i]

    # Pass 2 (Right -> Left): Multiply answer[i] by product of nums[i+1..n-1]
    right_running_prod = 1
    for i in range(n - 1, -1, -1):
        answer[i] *= right_running_prod
        right_running_prod *= nums[i]

    return answer


# ==============================================================================
# PATTERN 4: Hash Set Sequence Discovery (LeetCode 128 - Longest Consecutive Seq)
# ==============================================================================
def longest_consecutive_sequence(nums: List[int]) -> int:
    """
    PROBLEM:
    Given an unsorted array of integers `nums`, return the length of the longest
    consecutive elements sequence (e.g., [100, 4, 200, 1, 3, 2] -> [1,2,3,4] -> 4).
    Constraint: MUST run in O(N) time (so sorting in O(N log N) is forbidden!).

    STATE-SPACE PRUNING INSIGHT:
    Beginners often try checking `x+1, x+2, ...` from EVERY number `x`, which
    degenerates to O(N^2) on `[1, 2, 3, 4, 5]`.
    How do we guarantee each number is visited at most twice?
    Only start counting a streak from `x` IF `x` is the TRUE START of a streak!
    How do we test if `x` is the start of a streak in O(1)?
        Check `(x - 1) not in num_set`!

    If `x - 1` IS in `num_set`, `x` is merely the middle of some streak starting
    earlier—skip it immediately!

    Complexity:
        Time:  O(N) - the inner `while` loop only ever runs from streak starts,
               so across the ENTIRE execution, each unique element is stepped over
               at most once by the `while` loop!
        Space: O(N) for the hash set.
    """
    num_set = set(nums)  # O(N) construction, removes duplicates automatically
    best_streak = 0

    for x in num_set:
        # CRITICAL GATEKEEPER: Only start a forward scan at a sequence boundary!
        if (x - 1) not in num_set:
            current_num = x
            current_streak = 1

            while (current_num + 1) in num_set:
                current_num += 1
                current_streak += 1

            best_streak = max(best_streak, current_streak)

    return best_streak


# ==============================================================================
# PATTERN 5: Quant Classic - Max Drawdown & Kadane's Invariant (O(N) One-Pass)
# ==============================================================================
def max_drawdown_from_equity_curve(prices: List[float]) -> float:
    """
    QUANT INTERVIEW CLASSIC:
    Given a strictly positive price/NAV series P_0, P_1, ..., P_{n-1}, compute the
    Maximum Percentage Drawdown:
        MDD = max_{0 <= i <= j < n} (P_i - P_j) / P_i

    INSIGHT (Running High-Water Mark):
    For any fixed ending time `j`, what historical index `i <= j` maximizes
    `(P_i - P_j) / P_i = 1 - P_j / P_i`?
    Clearly, the maximum `P_i` seen on `[0, j]` (the running Peak / High-Water Mark)!
    Maintaining a running prefix extremum reduces O(N^2) pairs to O(N) time and O(1) space.
    (Note: LeetCode 121 "Best Time to Buy and Sell Stock" is the exact dual of this,
     tracking a running *minimum* instead of a running *maximum*.)
    """
    if not prices:
        return 0.0

    running_peak = prices[0]
    max_dd = 0.0

    for price in prices:
        if price > running_peak:
            running_peak = price
        else:
            drawdown = (running_peak - price) / running_peak
            if drawdown > max_dd:
                max_dd = drawdown

    return max_dd


if __name__ == "__main__":
    assert len(group_anagrams(["eat", "tea", "tan", "ate", "nat", "bat"])) == 3
    assert subarray_sum_equals_k([1, -1, 1, 1, 1], 2) == 4
    assert product_except_self([1, 2, 3, 4]) == [24, 12, 8, 6]
    assert longest_consecutive_sequence([100, 4, 200, 1, 3, 2]) == 4
    assert abs(max_drawdown_from_equity_curve([100, 120, 90, 110, 84, 130]) - 0.30) < 1e-9
    print("File 01: All assertions passed!")
