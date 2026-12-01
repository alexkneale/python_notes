"""
================================================================================
DYNAMIC PROGRAMMING: MATRIX CHAIN MULTIPLICATION (INTERVAL / PARTITION DP)
================================================================================

TABLE OF CONTENTS:
1. RECAP & THE CORE INTUITION: THE "SPLIT POINT k IN RANGE [i, j]" PATTERN
2. THE ARCHETYPE (MATRIX CHAIN MULTIPLICATION): REC, MEMO, TABULATION & RECONSTRUCTION
3. THE PROGRESSION ENGINE: FIRST ACTION VS. LAST ACTION & BOUNDARY SENTINELS
4. VARIATION 1: MINIMUM COST TO CUT A STICK (SORTED CUT BOUNDARIES & SENTINELS)
   - Naive Recursion, Top-Down Memoization, Bottom-Up DP (Length-Ordered Tabulation)
5. VARIATION 2: BURST BALLOONS (REVERSE THINKING: CHOOSING THE *LAST* ELEMENT)
   - Naive Recursion, Top-Down Memoization, Bottom-Up DP (Open/Closed Interval Tabulation)
6. VARIATION 3: PALINDROME PARTITIONING II (2D INTERVAL DP TO 1D PREFIX REDUCTION)
   - 2D Interval Recursion, 2D Interval Memoization, 2D Tabulation & O(n^2) 1D DP
7. VARIATION 4: MINIMUM SCORE TRIANGULATION OF POLYGON (ADJACENT VERTEX BASE CASE)
   - Naive Recursion, Top-Down Memoization, Bottom-Up DP (Tabulation)
8. COMPARATIVE SUMMARY TABLE: TRANSITIONS, SPLIT POINTS & COMPLEXITIES
9. RUNNABLE TESTS & VERIFICATION
================================================================================
"""

from typing import Dict, Tuple, List


# ==============================================================================
# SECTION 1: THE CORE INTUITION: THE "SPLIT POINT k IN RANGE [i, j]" PATTERN
# ==============================================================================
"""
THE INTERVAL / PARTITION DP PATTERN EXPLAINED:
----------------------------------------------
In linear DP (like Kadane's or Knapsack), we grow a prefix `0...i` or suffix
`i...n-1` one element at a time. However, many problems involve combining,
splitting, or reducing subsegments where the result depends on the *order* of
operations across an arbitrary contiguous range `[i, j]`.

To solve these problems, we define our state over an **interval** `dp[i][j]`:
    "The optimal cost/value to solve the subproblem on the range `[i, j]`."

Key Characteristics:
1. The "Try Every Split Point `k`" Decision:
   To solve a large interval `[i, j]`, we iterate through every possible
   partition point `k` between `i` and `j`. Splitting at `k` breaks `[i, j]`
   into two smaller, independent sub-intervals (e.g., `[i, k]` and `[k + 1, j]`),
   plus the cost of combining them at `k`:
       dp[i][j] = min/max over k in [i...j] of:
                  dp[i][k] + dp[k + 1][j] + cost(i, k, j)

2. Bottom-Up Iteration Order (By Interval Length!):
   Because `dp[i][j]` depends on *smaller* intervals (`[i, k]` has smaller
   length than `[i, j]`, and `k + 1 > i`), a standard row-by-row `for i ... for j`
   loop will fail (`dp[k + 1][j]` sits in a *lower* row not yet computed!).
   Therefore, in Bottom-Up Tabulation, the outer loop ALWAYS iterates over the
   **interval length** `L = j - i + 1` from smallest to largest (or `i` backwards
   from `n - 1` down to `0` and `j` forwards from `i + 1` to `n - 1`).

3. Time & Space Complexity Signature:
   - Number of states `(i, j)`: `O(n^2)`
   - Work per state (looping `k` from `i` to `j`): `O(n)`
   - Total Time Complexity: `O(n^3)` | Total Space Complexity: `O(n^2)`
   (Except when symmetric structure allows reduction to 1D prefix DP in `O(n^2)`!).
"""


# ==============================================================================
# SECTION 2: THE ARCHETYPE: MATRIX CHAIN MULTIPLICATION (MCM)
# ==============================================================================
"""
Problem:
Given an array `dims` of length `n` representing the dimensions of `n - 1`
matrices where the `i`-th matrix `A_i` (for `1 <= i <= n - 1`) has dimensions
`dims[i - 1] x dims[i]`, find the minimum number of scalar multiplications
needed to multiply the entire chain `A_1 * A_2 * ... * A_{n-1}`.

Background:
Multiplying a `(p x q)` matrix by a `(q x r)` matrix costs `p * q * r` scalar
multiplications and produces a `(p x r)` matrix. Matrix multiplication is
associative, so `(A_1 A_2) A_3` and `A_1 (A_2 A_3)` yield the same result,
but can have drastically different computational costs!

State Definition:
`dp[i][j]` = minimum scalar multiplications to multiply matrices `A_i ... A_j`.
(Note: Matrix `A_i` has dimensions `dims[i - 1] x dims[i]`).

Base Case:
`dp[i][i] = 0` (A single matrix requires 0 multiplications).

Recurrence:
For `k` from `i` to `j - 1` (splitting after matrix `A_k`):
- Left subchain `A_i ... A_k` results in a `dims[i - 1] x dims[k]` matrix.
- Right subchain `A_{k+1} ... A_j` results in a `dims[k] x dims[j]` matrix.
- Multiplying the two resulting matrices costs `dims[i - 1] * dims[k] * dims[j]`.

dp[i][j] = min_{i <= k < j} (
    dp[i][k] + dp[k + 1][j] + dims[i - 1] * dims[k] * dims[j]
)
"""

# ------------------------------------------------------------------------------
# 2.1 Pure Recursion
# ------------------------------------------------------------------------------
def mcm_recursive(dims: List[int]) -> int:
    """
    Pure Recursive Solution.
    Tries every split point `k` between `i` and `j - 1`.
    Time:  O(Catalan(n)) ~ O(4^n / n^1.5) - Exponential branching.
    Space: O(n) - Maximum recursion tree depth.
    """
    def solve(i: int, j: int) -> int:
        # Base case: single matrix requires 0 scalar multiplications
        if i >= j:
            return 0

        min_cost = float("inf")
        for k in range(i, j):
            cost = (
                solve(i, k)
                + solve(k + 1, j)
                + dims[i - 1] * dims[k] * dims[j]
            )
            min_cost = min(min_cost, cost)

        return int(min_cost)

    n = len(dims)
    return solve(1, n - 1) if n > 1 else 0


# ------------------------------------------------------------------------------
# 2.2 Top-Down DP (Memoization)
# ------------------------------------------------------------------------------
def mcm_memoization(dims: List[int]) -> int:
    """
    Top-Down DP with Memoization.
    Caches the optimal cost for each subchain `(i, j)`.
    Time:  O(n^3) - O(n^2) states, each taking O(n) to iterate split `k`.
    Space: O(n^2) - Memoization table + O(n) recursion stack.
    """
    memo: Dict[Tuple[int, int], int] = {}

    def solve(i: int, j: int) -> int:
        if i >= j:
            return 0
        if (i, j) in memo:
            return memo[(i, j)]

        min_cost = float("inf")
        for k in range(i, j):
            cost = (
                solve(i, k)
                + solve(k + 1, j)
                + dims[i - 1] * dims[k] * dims[j]
            )
            if cost < min_cost:
                min_cost = cost

        memo[(i, j)] = int(min_cost)
        return memo[(i, j)]

    n = len(dims)
    return solve(1, n - 1) if n > 1 else 0


# ------------------------------------------------------------------------------
# 2.3 Bottom-Up DP (Tabulation by Chain Length)
# ------------------------------------------------------------------------------
def mcm_tabulation(dims: List[int]) -> int:
    """
    Bottom-Up DP (2D Diagonal / Length-Ordered Table).
    Computes solutions for chains of length 2, then 3, ..., up to `n - 1`.
    Time:  O(n^3)
    Space: O(n^2)
    """
    n = len(dims)
    if n <= 2:
        return 0

    # dp[i][j] stores min cost for multiplying matrices A_i ... A_j
    dp = [[0] * n for _ in range(n)]

    # length is the number of matrices in the subchain (from 2 to n - 1)
    for length in range(2, n):
        for i in range(1, n - length + 1):
            j = i + length - 1
            dp[i][j] = int(float("inf"))
            for k in range(i, j):
                cost = dp[i][k] + dp[k + 1][j] + dims[i - 1] * dims[k] * dims[j]
                if cost < dp[i][j]:
                    dp[i][j] = cost

    return dp[1][n - 1]


# ------------------------------------------------------------------------------
# 2.4 Bonus: Reconstructing the Optimal Parenthesization String
# ------------------------------------------------------------------------------
def mcm_with_parenthesization(dims: List[int]) -> Tuple[int, str]:
    """
    Tracks the optimal split index `k` in a `split[i][j]` table and recursively
    reconstructs the exact parenthesization string (e.g., "((A1(A2A3))A4)").
    Time:  O(n^3), Space: O(n^2).
    """
    n = len(dims)
    if n <= 1:
        return 0, ""

    dp = [[0] * n for _ in range(n)]
    split = [[0] * n for _ in range(n)]

    for length in range(2, n):
        for i in range(1, n - length + 1):
            j = i + length - 1
            dp[i][j] = int(float("inf"))
            for k in range(i, j):
                cost = dp[i][k] + dp[k + 1][j] + dims[i - 1] * dims[k] * dims[j]
                if cost < dp[i][j]:
                    dp[i][j] = cost
                    split[i][j] = k

    def build_expr(i: int, j: int) -> str:
        if i == j:
            return f"A{i}"
        k = split[i][j]
        return f"({build_expr(i, k)}{build_expr(k + 1, j)})"

    return dp[1][n - 1], build_expr(1, n - 1)


# ==============================================================================
# SECTION 3: THE PROGRESSION ENGINE: FIRST ACTION VS. LAST ACTION & SENTINELS
# ==============================================================================
"""
How do we adapt Matrix Chain Multiplication's `[i, j]` partition engine to harder
interval problems? Everything comes down to three design choices:

1. ADDING BOUNDARY SENTINELS (Minimum Cost to Cut a Stick):
   - Instead of indexing over every unit of length `1...N` (which could be `10^6`),
     we sort the discrete cut positions and pad them with `[0]` at the start and
     `[N]` at the end: `pts = [0] + sorted(cuts) + [N]`.
   - Now `dp[i][j]` represents the stick segment from `pts[i]` to `pts[j]`.

2. FIRST ACTION VS. LAST ACTION (Burst Balloons vs. Cut a Stick):
   - In "Cut a Stick", choosing `k` as the **FIRST** cut cleanly divides the stick
     into two independent sticks `[i, k]` and `[k, j]`.
   - In "Burst Balloons", if we burst balloon `k` **FIRST**, balloons `k - 1` and
     `k + 1` become adjacent! The left and right subproblems are NO LONGER
     INDEPENDENT!
   - Solution: Invert the timeline! Choose `k` as the **LAST** balloon to burst
     in the open interval `(i, j)`. Because `i` and `j` are outside the interval
     and survive until the end, when `k` is finally burst last, its neighbors are
     GUARANTEED to be `i` and `j`!

3. SYMMETRY & 1D PREFIX REDUCTION (Palindrome Partitioning II):
   - Whenever we partition a string into valid pieces (like palindromes), any split
     `[i...k]` and `[k+1...j]` is associative and has a uniform "+1 cut" cost.
   - Instead of an `O(n^3)` 2D split `dp[i][j]`, we can precompute `is_pal[i][j]`
     in `O(n^2)` and run a 1D DP `dp[i]` ("min cuts for prefix `s[0...i]`"),
     reducing time complexity from `O(n^3)` to `O(n^2)`!
"""


# ==============================================================================
# SECTION 4: VARIATION 1: MINIMUM COST TO CUT A STICK
# ==============================================================================
"""
Problem (LeetCode 1547):
Given a wooden stick of length `n` units (labeled from `0` to `n`) and an integer
array `cuts` where `cuts[i]` denotes a position you must perform a cut at.
The cost of one cut is the length of the stick currently being cut.
Return the minimum total cost of the cuts.

Insight (Boundary Sentinels):
Pad and sort `cuts` into `pts = [0] + sorted(cuts) + [n]`.
Define `dp[i][j]` as the minimum cost to perform all cuts strictly between
endpoint `pts[i]` and endpoint `pts[j]`.

Base Case:
If `j - i <= 1`, there are NO cut points strictly between `i` and `j`, so cost is `0`.

Recurrence:
Try making the FIRST cut at every cut index `k` strictly between `i` and `j`
(`i < k < j`). The current stick has length `pts[j] - pts[i]`:
dp[i][j] = min_{i < k < j} (
    (pts[j] - pts[i]) + dp[i][k] + dp[k][j]
)
"""

def min_cost_stick_rec(n: int, cuts: List[int]) -> int:
    """Pure Recursion over padded cut coordinates: Exponential time."""
    pts = [0] + sorted(cuts) + [n]

    def solve(i: int, j: int) -> int:
        # No cuts strictly between pts[i] and pts[j]
        if j - i <= 1:
            return 0

        best = float("inf")
        stick_len = pts[j] - pts[i]
        for k in range(i + 1, j):
            cost = stick_len + solve(i, k) + solve(k, j)
            best = min(best, cost)
        return int(best)

    return solve(0, len(pts) - 1)


def min_cost_stick_memo(n: int, cuts: List[int]) -> int:
    """Top-Down Memoization: O(m^3) time, O(m^2) space where m = len(cuts)."""
    pts = [0] + sorted(cuts) + [n]
    memo: Dict[Tuple[int, int], int] = {}

    def solve(i: int, j: int) -> int:
        if j - i <= 1:
            return 0
        if (i, j) in memo:
            return memo[(i, j)]

        best = float("inf")
        stick_len = pts[j] - pts[i]
        for k in range(i + 1, j):
            cost = stick_len + solve(i, k) + solve(k, j)
            if cost < best:
                best = cost

        memo[(i, j)] = int(best)
        return memo[(i, j)]

    return solve(0, len(pts) - 1)


def min_cost_stick_dp(n: int, cuts: List[int]) -> int:
    """Bottom-Up Tabulation: O(m^3) time, O(m^2) space where m = len(cuts)."""
    pts = [0] + sorted(cuts) + [n]
    m = len(pts)
    dp = [[0] * m for _ in range(m)]

    # diff = j - i (must be at least 2 to have a cut k strictly between i and j)
    for diff in range(2, m):
        for i in range(m - diff):
            j = i + diff
            stick_len = pts[j] - pts[i]
            dp[i][j] = min(
                stick_len + dp[i][k] + dp[k][j]
                for k in range(i + 1, j)
            )

    return dp[0][m - 1]


# ==============================================================================
# SECTION 5: VARIATION 2: BURST BALLOONS (CHOOSING THE *LAST* ELEMENT)
# ==============================================================================
"""
Problem (LeetCode 312):
You are given `n` balloons, indexed from `0` to `n - 1`. Each balloon is painted
with a number on it represented by an array `nums`. If you burst the `i`-th
balloon, you will get `nums[i - 1] * nums[i] * nums[i + 1]` coins. If `i - 1` or
`i + 1` goes out of bounds, treat it as a virtual balloon with value `1`.
Return the maximum coins you can collect by bursting the balloons wisely.

Why "First Burst" Fails & "Last Burst" Succeeds:
If we burst `k` FIRST in `[i, j]`, `k-1` and `k+1` become adjacent, coupling the
left and right subproblems.
Instead, pad `nums` with virtual boundary balloons: `vals = [1] + nums + [1]`.
Define `dp[i][j]` = max coins obtained by bursting all balloons in the **closed**
subrange `[i, j]` (where `1 <= i <= j <= n`, and `vals[i - 1]` and `vals[j + 1]`
are the unburst boundary neighbors outside `[i, j]`).

If balloon `k` (`i <= k <= j`) is the **LAST** balloon to burst in `[i, j]`:
1. All balloons in `[i, k - 1]` are already burst -> `dp[i][k - 1]` coins.
2. All balloons in `[k + 1, j]` are already burst -> `dp[k + 1][j]` coins.
3. Finally, `k` is burst while flanked immediately by `vals[i - 1]` and `vals[j + 1]`,
   yielding `vals[i - 1] * vals[k] * vals[j + 1]` coins!

Recurrence:
dp[i][j] = max_{i <= k <= j} (
    dp[i][k - 1] + dp[k + 1][j] + vals[i - 1] * vals[k] * vals[j + 1]
)
"""

def burst_balloons_rec(nums: List[int]) -> int:
    """Pure Recursion choosing the LAST balloon k to burst in [i, j]."""
    vals = [1] + nums + [1]

    def solve(i: int, j: int) -> int:
        if i > j:
            return 0

        max_coins = 0
        for k in range(i, j + 1):
            # Balloon k is burst LAST in [i, j]
            coins = (
                solve(i, k - 1)
                + solve(k + 1, j)
                + vals[i - 1] * vals[k] * vals[j + 1]
            )
            max_coins = max(max_coins, coins)
        return max_coins

    return solve(1, len(nums))


def burst_balloons_memo(nums: List[int]) -> int:
    """Top-Down Memoization: O(n^3) time, O(n^2) space."""
    vals = [1] + nums + [1]
    memo: Dict[Tuple[int, int], int] = {}

    def solve(i: int, j: int) -> int:
        if i > j:
            return 0
        if (i, j) in memo:
            return memo[(i, j)]

        max_coins = 0
        for k in range(i, j + 1):
            coins = (
                solve(i, k - 1)
                + solve(k + 1, j)
                + vals[i - 1] * vals[k] * vals[j + 1]
            )
            if coins > max_coins:
                max_coins = coins

        memo[(i, j)] = max_coins
        return max_coins

    return solve(1, len(nums))


def burst_balloons_dp(nums: List[int]) -> int:
    """Bottom-Up Tabulation by Interval Length: O(n^3) time, O(n^2) space."""
    n = len(nums)
    vals = [1] + nums + [1]
    # Size (n + 2) x (n + 2) so k - 1 == 0 and k + 1 == n + 1 are safely 0
    dp = [[0] * (n + 2) for _ in range(n + 2)]

    for length in range(1, n + 1):
        for i in range(1, n - length + 2):
            j = i + length - 1
            best = 0
            boundary_prod = vals[i - 1] * vals[j + 1]
            for k in range(i, j + 1):
                coins = dp[i][k - 1] + dp[k + 1][j] + boundary_prod * vals[k]
                if coins > best:
                    best = coins
            dp[i][j] = best

    return dp[1][n]


# ==============================================================================
# SECTION 6: VARIATION 3: PALINDROME PARTITIONING II (MINIMUM CUTS)
# ==============================================================================
"""
Problem (LeetCode 132):
Given a string `s`, partition `s` such that every substring of the partition is
a palindrome. Return the minimum cuts needed for a palindrome partitioning of `s`.

Approach A (Standard 2D Interval DP - O(n^3)):
`dp[i][j]` = minimum cuts needed to partition `s[i...j]` into palindromes.
- If `s[i...j]` is already a palindrome, `dp[i][j] = 0`.
- Otherwise, try every split `k` from `i` to `j - 1`:
  `dp[i][j] = min(1 + dp[i][k] + dp[k + 1][j])`.

Approach B (Optimized 1D Prefix Partition DP - O(n^2)):
Notice that in `1 + dp[i][k] + dp[k + 1][j]`, we don't need both sides to be
arbitrary subproblems! Any valid partitioning of `s[0...i]` MUST have a *last*
palindrome segment `s[k...i]`.
1. Precompute `is_pal[k][i]` for all substrings in `O(n^2)` time using Interval DP!
2. Define 1D state `cuts[i]` = min cuts for prefix `s[0...i]`.
   - If `is_pal[0][i]` is True: `cuts[i] = 0`.
   - Else, for every `k` (`1 <= k <= i`) where `s[k...i]` is a palindrome:
     `cuts[i] = min(cuts[i], cuts[k - 1] + 1)`.
This slashes the time complexity from `O(n^3)` down to `O(n^2)`!
"""

def min_pal_cuts_rec(s: str) -> int:
    """Pure 2D Interval Recursion: Try every split k if s[i..j] isn't a palindrome."""
    def is_palindrome(i: int, j: int) -> bool:
        while i < j:
            if s[i] != s[j]:
                return False
            i += 1
            j -= 1
        return True

    def solve(i: int, j: int) -> int:
        if i >= j or is_palindrome(i, j):
            return 0

        min_cuts = j - i  # Worst case: cut between every single character
        for k in range(i, j):
            cuts = 1 + solve(i, k) + solve(k + 1, j)
            min_cuts = min(min_cuts, cuts)
        return min_cuts

    return solve(0, len(s) - 1) if s else 0


def min_pal_cuts_memo(s: str) -> int:
    """Top-Down 2D Interval Memoization: O(n^3) time, O(n^2) space."""
    memo: Dict[Tuple[int, int], int] = {}

    def is_palindrome(i: int, j: int) -> bool:
        while i < j:
            if s[i] != s[j]:
                return False
            i += 1
            j -= 1
        return True

    def solve(i: int, j: int) -> int:
        if i >= j or is_palindrome(i, j):
            return 0
        if (i, j) in memo:
            return memo[(i, j)]

        min_cuts = j - i
        for k in range(i, j):
            cuts = 1 + solve(i, k) + solve(k + 1, j)
            if cuts < min_cuts:
                min_cuts = cuts

        memo[(i, j)] = min_cuts
        return min_cuts

    return solve(0, len(s) - 1) if s else 0


def min_pal_cuts_2d_dp(s: str) -> int:
    """Bottom-Up 2D Interval Tabulation (MCM Style): O(n^3) time, O(n^2) space."""
    n = len(s)
    if n <= 1:
        return 0

    is_pal = [[False] * n for _ in range(n)]
    dp = [[0] * n for _ in range(n)]

    for i in range(n):
        is_pal[i][i] = True

    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            if s[i] == s[j] and (length == 2 or is_pal[i + 1][j - 1]):
                is_pal[i][j] = True
                dp[i][j] = 0
            else:
                dp[i][j] = min(
                    1 + dp[i][k] + dp[k + 1][j]
                    for k in range(i, j)
                )

    return dp[0][n - 1]


def min_pal_cuts_optimized(s: str) -> int:
    """
    Bottom-Up O(n^2) Time Optimization:
    Combines 2D Interval DP for `is_pal[k][i]` with 1D Prefix DP for `cuts[i]`.
    Time:  O(n^2)
    Space: O(n^2) for palindrome table (can also be done in O(n) space via center expansion).
    """
    n = len(s)
    if n <= 1:
        return 0

    is_pal = [[False] * n for _ in range(n)]
    cuts = [0] * n

    for i in range(n):
        min_c = i  # Maximum possible cuts for s[0...i] is i
        for k in range(i + 1):
            if s[k] == s[i] and (i - k <= 1 or is_pal[k + 1][i - 1]):
                is_pal[k][i] = True
                if k == 0:
                    min_c = 0
                else:
                    min_c = min(min_c, cuts[k - 1] + 1)
        cuts[i] = min_c

    return cuts[n - 1]


# ==============================================================================
# SECTION 7: VARIATION 4: MINIMUM SCORE TRIANGULATION OF POLYGON
# ==============================================================================
"""
Problem (LeetCode 1039):
You have a convex `n`-sided polygon where each vertex has an integer value
`values[i]`. You triangulate the polygon into `n - 2` triangles. The weight of
each triangle is the product of the values of its vertices.
Return the smallest possible total score of the triangulation.

Insight (Isomorphism to Matrix Chain Multiplication):
Consider the base edge between vertex `i` and vertex `j` (`i < j`).
In any valid triangulation of the sub-polygon spanning vertices `i, i+1, ..., j`,
the edge `(i, j)` MUST belong to exactly one triangle `(i, k, j)` for some third
vertex `k` strictly between `i` and `j` (`i < k < j`)!
Choosing `k` splits the polygon `[i...j]` into:
  1. Left sub-polygon `[i...k]`
  2. Triangle `(i, k, j)` with weight `values[i] * values[k] * values[j]`
  3. Right sub-polygon `[k...j]`

Base Case:
If `j - i < 2` (fewer than 3 vertices), no triangle can be formed -> score = 0.

Recurrence:
dp[i][j] = min_{i < k < j} (
    dp[i][k] + dp[k][j] + values[i] * values[k] * values[j]
)
"""

def min_triangulation_rec(values: List[int]) -> int:
    """Pure Recursion over polygon vertex intervals [i, j]."""
    def solve(i: int, j: int) -> int:
        if j - i < 2:
            return 0

        min_score = float("inf")
        for k in range(i + 1, j):
            score = (
                solve(i, k)
                + solve(k, j)
                + values[i] * values[k] * values[j]
            )
            min_score = min(min_score, score)
        return int(min_score)

    return solve(0, len(values) - 1)


def min_triangulation_memo(values: List[int]) -> int:
    """Top-Down Memoization: O(n^3) time, O(n^2) space."""
    memo: Dict[Tuple[int, int], int] = {}

    def solve(i: int, j: int) -> int:
        if j - i < 2:
            return 0
        if (i, j) in memo:
            return memo[(i, j)]

        min_score = float("inf")
        for k in range(i + 1, j):
            score = (
                solve(i, k)
                + solve(k, j)
                + values[i] * values[k] * values[j]
            )
            if score < min_score:
                min_score = score

        memo[(i, j)] = int(min_score)
        return memo[(i, j)]

    return solve(0, len(values) - 1)


def min_triangulation_dp(values: List[int]) -> int:
    """Bottom-Up Tabulation by Vertex Span: O(n^3) time, O(n^2) space."""
    n = len(values)
    dp = [[0] * n for _ in range(n)]

    # span = j - i (need at least 2, i.e., 3 vertices, to form a triangle)
    for span in range(2, n):
        for i in range(n - span):
            j = i + span
            edge_prod = values[i] * values[j]
            dp[i][j] = min(
                dp[i][k] + dp[k][j] + edge_prod * values[k]
                for k in range(i + 1, j)
            )

    return dp[0][n - 1]


# ==============================================================================
# SECTION 8: COMPARATIVE SUMMARY TABLE
# ==============================================================================
"""
+-------------------------------+----------------------+----------------------------------------------------+
| Problem                       | Meaning of Split `k` | Recurrence & Optimal Complexity                    |
+-------------------------------+----------------------+----------------------------------------------------+
| Matrix Chain Multiplication   | LAST multiplication  | dp[i][j] = min(dp[i][k] + dp[k+1][j]               |
| (Archetype)                   | splitting A_i..A_j   |            + dims[i-1] * dims[k] * dims[j])        |
|                               | (i <= k < j)         | Time: O(n^3) | Space: O(n^2)                       |
+-------------------------------+----------------------+----------------------------------------------------+
| Minimum Cost to Cut a Stick   | FIRST cut made       | dp[i][j] = min((pts[j] - pts[i])                   |
| (Boundary Sentinels)          | strictly in (i, j)   |            + dp[i][k] + dp[k][j])                  |
|                               | (i < k < j)          | Time: O(m^3) | Space: O(m^2)  [m = len(cuts)]      |
+-------------------------------+----------------------+----------------------------------------------------+
| Burst Balloons                | LAST balloon burst   | dp[i][j] = max(dp[i][k-1] + dp[k+1][j]             |
| (Reverse Timeline)            | in closed [i, j]     |            + vals[i-1] * vals[k] * vals[j+1])      |
|                               | (i <= k <= j)        | Time: O(n^3) | Space: O(n^2)                       |
+-------------------------------+----------------------+----------------------------------------------------+
| Palindrome Partitioning II    | 2D: Split point k    | 2D: min(1 + dp[i][k] + dp[k+1][j]) -> O(n^3)       |
| (2D Interval -> 1D Prefix)    | 1D: Start of LAST    | 1D: cuts[i] = min(cuts[k-1] + 1) if is_pal[k][i]   |
|                               | palindrome s[k..i]   | Time: O(n^2) | Space: O(n^2)                       |
+-------------------------------+----------------------+----------------------------------------------------+
| Polygon Triangulation         | Third vertex k       | dp[i][j] = min(dp[i][k] + dp[k][j]                 |
| (Geometric Interval DP)       | forming triangle     |            + values[i] * values[k] * values[j])    |
|                               | with base edge (i,j) | Time: O(n^3) | Space: O(n^2)                       |
+-------------------------------+----------------------+----------------------------------------------------+
"""


# ==============================================================================
# SECTION 9: RUNNABLE TESTS & VERIFICATION
# ==============================================================================
if __name__ == "__main__":
    print("=" * 78)
    print("TESTING MATRIX CHAIN & INTERVAL / PARTITION DP: REC vs MEMO vs TAB")
    print("=" * 78)

    # 1. Matrix Chain Multiplication (Archetype)
    # 4 matrices: A1(40x20), A2(20x30), A3(30x10), A4(10x30)
    # Optimal: (A1(A2A3))A4 -> (20*30*10) + (40*20*10) + (40*10*30) = 6000 + 8000 + 12000 = 26000
    dims = [40, 20, 30, 10, 30]
    mcm_r = mcm_recursive(dims)
    mcm_m = mcm_memoization(dims)
    mcm_t = mcm_tabulation(dims)
    best_cost, best_parens = mcm_with_parenthesization(dims)
    print(f"1. Matrix Chain Multiplication({dims}):")
    print(f"   Rec: {mcm_r} | Memo: {mcm_m} | Tab: {mcm_t}")
    print(f"   Optimal Parenthesization: {best_parens} (Cost = {best_cost})")
    assert mcm_r == mcm_m == mcm_t == best_cost == 26000
    assert best_parens == "((A1(A2A3))A4)"
    print("   [SUCCESS] All Matrix Chain Multiplication variants returned 26000.\n")

    # 2. Minimum Cost to Cut a Stick
    stick_n = 7
    cuts = [1, 3, 4, 5]
    # Optimal cut order: 3 (cost 7), 1 (cost 3), 4 (cost 4), 5 (cost 2) -> Total = 16
    cs_r = min_cost_stick_rec(stick_n, cuts)
    cs_m = min_cost_stick_memo(stick_n, cuts)
    cs_t = min_cost_stick_dp(stick_n, cuts)
    print(f"2. Minimum Cost to Cut a Stick(n={stick_n}, cuts={cuts}):")
    print(f"   Rec: {cs_r} | Memo: {cs_m} | Tab: {cs_t}")
    assert cs_r == cs_m == cs_t == 16
    print("   [SUCCESS] All Minimum Cost to Cut a Stick variants returned 16.\n")

    # 3. Burst Balloons
    balloons = [3, 1, 5, 8]
    # Burst order: 1 (3*1*5=15) -> 5 (3*5*8=120) -> 3 (1*3*8=24) -> 8 (1*8*1=8) -> Total = 167
    bb_r = burst_balloons_rec(balloons)
    bb_m = burst_balloons_memo(balloons)
    bb_t = burst_balloons_dp(balloons)
    print(f"3. Burst Balloons({balloons}):")
    print(f"   Rec: {bb_r} | Memo: {bb_m} | Tab: {bb_t}")
    assert bb_r == bb_m == bb_t == 167
    print("   [SUCCESS] All Burst Balloons variants returned 167.\n")

    # 4. Palindrome Partitioning II (Minimum Cuts)
    s_pal = "aabbc"
    # Valid palindrome partition: "aa" | "bb" | "c" -> 2 cuts
    pp_r = min_pal_cuts_rec(s_pal)
    pp_m = min_pal_cuts_memo(s_pal)
    pp_t2d = min_pal_cuts_2d_dp(s_pal)
    pp_opt = min_pal_cuts_optimized(s_pal)
    print(f"4. Palindrome Partitioning II('{s_pal}'):")
    print(f"   Rec: {pp_r} | Memo: {pp_m} | 2D Tab: {pp_t2d} | 1D Opt O(n^2): {pp_opt}")
    assert pp_r == pp_m == pp_t2d == pp_opt == 2
    assert min_pal_cuts_optimized("racecar") == 0
    print("   [SUCCESS] All Palindrome Partitioning II variants returned 2 (and 0 for 'racecar').\n")

    # 5. Minimum Score Triangulation of Polygon
    poly = [1, 3, 1, 4, 1, 5]
    # Optimal triangulation uses inner triangle (1, 1, 1) -> Total = 3 + 4 + 5 + 1 = 13
    pt_r = min_triangulation_rec(poly)
    pt_m = min_triangulation_memo(poly)
    pt_t = min_triangulation_dp(poly)
    print(f"5. Minimum Score Triangulation of Polygon({poly}):")
    print(f"   Rec: {pt_r} | Memo: {pt_m} | Tab: {pt_t}")
    assert pt_r == pt_m == pt_t == 13
    print("   [SUCCESS] All Polygon Triangulation variants returned 13.\n")

    print("=" * 78)
    print("[ALL TESTS PASSED] Matrix Chain & Interval / Partition DP verified!")
    print("=" * 78)
