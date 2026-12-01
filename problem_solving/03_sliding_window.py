"""
================================================================================
FILE 03: SLIDING WINDOW
================================================================================
Target Level: LeetCode Medium / Quant Coding Assessments

THE CORE UNIVERSAL TEMPLATE (VARIABLE-SIZE SLIDING WINDOW):
-----------------------------------------------------------
Think of a Sliding Window `[left, right]` as a caterpillar crawling left-to-right:
  1. `right` expands one step at a time (`for right in range(n):`), ingesting
     `arr[right]` into our window state (a running sum, frequency map, etc.).
  2. Whenever the window VIOLATES a validity constraint, `left` inches forward
     (`while window_is_invalid: ... left += 1`), evicting `arr[left]` until
     the window is valid again.
  3. Update the optimal answer with the valid window `[left, right]`.

WHY IS THIS O(N) DESPITE HAVING A `while` LOOP INSIDE A `for` LOOP?!
--------------------------------------------------------------------
Amortized Analysis! Look at the pointer `left`:
  - `left` starts at 0, ONLY increments (`left += 1`), and NEVER moves backward!
  - Therefore, across the ENTIRE `for` loop of N iterations, the inner `while`
    body can execute AT MOST N times in total!
  - Total work = N expansions + (<= N) contractions = 2N operations = O(N)!

CRITICAL BOUNDARY CHECK (WHEN SLIDING WINDOW FAILS!):
-----------------------------------------------------
Variable-size sliding window relies on a MONOTONICITY PROPERTY:
  - Expanding `right` makes the constraint "more tight / closer to violation".
  - Shrinking `left` makes the constraint "more relaxed / restores validity".
This holds for character frequencies, unique counts, and sums of NON-NEGATIVE
numbers. If an array has NEGATIVE numbers and asks for subarray sums, shrinking
`left` might INCREASE the sum instead of decreasing it -> Use Prefix Sums (File 01)!
================================================================================
"""

from collections import defaultdict, deque
from typing import List


# ==============================================================================
# PATTERN 1: Variable Window (LeetCode 3 - Longest Substring Without Repeats)
# ==============================================================================
def length_of_longest_substring_unique(s: str) -> int:
    """
    PROBLEM:
    Given a string `s`, find the length of the longest substring without
    repeating characters. Example: "abcabcbb" -> "abc" -> 3.

    INVARIANT:
    Window `s[left : right + 1]` must contain strictly unique characters
    (every character in the window has count <= 1).

    Complexity:
        Time:  O(N) - each character enters once via `right` and leaves at most
               once via `left` (or jumps directly via last-seen index).
        Space: O(min(N, |Alphabet|)) for the dictionary.
    """
    char_counts = defaultdict(int)
    left = 0
    max_len = 0

    for right, ch in enumerate(s):
        # Step 1: Expand window by ingesting s[right]
        char_counts[ch] += 1

        # Step 2: Shrink from `left` while the invariant (count <= 1) is broken
        # Notice ONLY `ch` (the newly added char) could possibly have count > 1!
        while char_counts[ch] > 1:
            evicted_char = s[left]
            char_counts[evicted_char] -= 1
            left += 1

        # Step 3: Window [left, right] is guaranteed valid here!
        max_len = max(max_len, right - left + 1)

    return max_len


# ==============================================================================
# PATTERN 2: Frequency-Dominant Window (LeetCode 424 - Longest Repeating Char Replacement)
# ==============================================================================
def character_replacement(s: str, k: int) -> int:
    """
    PROBLEM:
    You are given an uppercase string `s` and an integer `k`. You can choose any
    character of the string and change it to any other uppercase character at most
    `k` times. Return the length of the longest substring containing the same
    letter you can get after performing the above operations.

    MATHEMATICAL FORMULATION OF VALIDITY:
    Suppose our current window `s[left : right + 1]` has length `L = right - left + 1`.
    If we want to turn ALL characters in this window into the SAME letter using
    minimal replacements, which letter should we keep?
    Obviously, the MOST FREQUENT letter in the window! Let its count be `max_freq`.
    Then the number of characters we MUST replace is:
        replacements_needed = window_length - max_freq

    Therefore, a window is VALID if and only if:
        (right - left + 1) - max_freq <= k

    Complexity:
        Time:  O(N).
        Space: O(26) = O(1).
    """
    counts = defaultdict(int)
    left = 0
    max_freq = 0
    best_len = 0

    for right, ch in enumerate(s):
        counts[ch] += 1
        # Track highest single-character frequency seen in a candidate window
        max_freq = max(max_freq, counts[ch])

        # If replacements needed > k, slide `left` by 1 to cap window growth
        while (right - left + 1) - max_freq > k:
            counts[s[left]] -= 1
            left += 1

        best_len = max(best_len, right - left + 1)

    return best_len


# ==============================================================================
# PATTERN 3: Quant Essential - Rolling Window Max via Monotonic Deque (LC 239)
# ==============================================================================
def sliding_window_maximum(nums: List[int], k: int) -> List[int]:
    """
    PROBLEM (LeetCode 239 - Hard/Medium Borderline, HUGE in Quant Interviews!):
    Given a stream of prices `nums` and a rolling lookback window size `k`,
    compute the rolling `k`-tick High for every window position in O(N) time!
    (Naively calling `max(nums[i:i+k])` takes O(N * k), which dies when k = 50,000!)

    WHAT IS `collections.deque`?
    A doubly-linked block list supporting O(1) append/pop on BOTH ends:
      - `dq.append(x)` / `dq.pop()`       -> O(1) right end
      - `dq.appendleft(x)` / `dq.popleft()` -> O(1) left end

    CORE DOMINANCE INSIGHT:
    Suppose index `i < j` are both inside our current window, AND `nums[i] <= nums[j]`.
    Think about `nums[i]`:
      1. `nums[i]` is OLDER than `nums[j]`, so it will expire from the window FIRST.
      2. `nums[i]` is SMALLER (or equal) to `nums[j]`.
    Therefore, `nums[i]` is STRICTLY DOMINATED—it can NEVER be the maximum of the
    current window OR any future window! We can throw `i` in the trash immediately!

    By evicting all smaller-or-equal older indices from the back of a `deque`
    before appending `j`, the indices in `dq` always have STRICTLY DECREASING values:
        nums[dq[0]] > nums[dq[1]] > nums[dq[2]] > ...
    So the window maximum is ALWAYS sitting at `nums[dq[0]]` in O(1)!

    Complexity:
        Time:  O(N) - every index enters `dq` once and leaves `dq` at most once!
        Space: O(k) - `dq` holds at most `k` indices.
    """
    dq = deque()  # Stores INDICES (not values!), so we can check expiration!
    rolling_highs = []

    for right, val in enumerate(nums):
        # 1. Evict expired front index if it fell outside [right - k + 1, right]
        if dq and dq[0] < right - k + 1:
            dq.popleft()

        # 2. Maintain monotonic decreasing order: pop dominated indices from back
        while dq and nums[dq[-1]] <= val:
            dq.pop()

        # 3. Push current index
        dq.append(right)

        # 4. Once we have seen at least `k` elements, record front as rolling max
        if right >= k - 1:
            rolling_highs.append(nums[dq[0]])

    return rolling_highs


if __name__ == "__main__":
    assert length_of_longest_substring_unique("abcabcbb") == 3
    assert character_replacement("AABABBA", 1) == 4
    assert sliding_window_maximum([1, 3, -1, -3, 5, 3, 6, 7], 3) == [3, 3, 5, 5, 6, 7]
    print("File 03: All assertions passed!")
