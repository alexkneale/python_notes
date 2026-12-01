"""
================================================================================
FILE 04: STACKS & MONOTONIC STACKS
================================================================================
Target Level: LeetCode Medium / Quant Coding Assessments

1. STANDARD STACK MECHANICS:
   - Last-In, First-Out (LIFO).
   - In Python, a plain `list` IS the optimal stack:
       - Push: `stack.append(x)` -> O(1) amortized
       - Pop:  `stack.pop()`     -> O(1)
       - Peek: `stack[-1]`       -> O(1)
   - Whenever a problem has nested structure (parentheses, AST parsing, function
     calls, undo history) where the *most recent unresolved item* must be matched
     first, use a Stack.

2. MONOTONIC STACKS (THE SECRET WEAPON FOR MEDIUM LEETCODE):
   - Trigger Phrase: "For EVERY element `i`, find the FIRST element to its right
     (or left) that is strictly GREATER (or SMALLER) than `arr[i]`."
   -Quant Example: Given daily closing prices, for each day `i`, how many days
    must you hold until the price breaks strictly above `prices[i]` (stopping time)?
   - Naive nested loops take O(N^2). A Monotonic Stack solves ALL N stopping
     times simultaneously in a SINGLE O(N) pass!

   HOW IT WORKS:
   Imagine elements waiting in a stack of "unresolved days" looking for a higher
   future price. As long as today's price is <= yesterday's price, the stack
   stays monotonically decreasing (no earlier day gets resolved yet).
   The moment a spike `prices[today]` arrives, it pops and resolves EVERY waiting
   day on top of the stack whose price is `< prices[today]`!
================================================================================
"""

from typing import List


# ==============================================================================
# PATTERN 1: Auxiliary State Stack (LeetCode 155 - Min Stack)
# ==============================================================================
class MinStack:
    """
    PROBLEM:
    Design a stack that supports `push`, `pop`, `top`, and retrieving the
    minimum element (`getMin`) ALL in strictly O(1) worst-case time!

    WHY THIS MATTERS:
    If you only stored a single scalar `self.current_min`, what happens when
    someone `pop()`s that minimum element? You wouldn't know the *second* smallest
    element without scanning the remaining stack in O(N)!

    INSIGHT (Prefix State Snapshot):
    Notice a stack can ONLY add or remove from the top; elements underneath
    cannot change while items sit above them!
    So at each stack slot `i`, we store `(val, min_of_stack_from_0_to_i)`.
    When we pop slot `i`, slot `i - 1` STILL remembers its exact historical min!
    """

    def __init__(self) -> None:
        # Each entry is a tuple: (value, running_min_at_this_depth)
        self._stack: List[tuple[int, int]] = []

    def push(self, val: int) -> None:
        if not self._stack:
            self._stack.append((val, val))
        else:
            current_min = min(val, self._stack[-1][1])
            self._stack.append((val, current_min))

    def pop(self) -> None:
        self._stack.pop()

    def top(self) -> int:
        return self._stack[-1][0]

    def getMin(self) -> int:
        return self._stack[-1][1]


# ==============================================================================
# PATTERN 2: Monotonic Decreasing Stack (LeetCode 739 - Daily Temperatures)
# ==============================================================================
def days_until_higher_price(prices: List[float]) -> List[int]:
    """
    PROBLEM (LeetCode 739 - Daily Temperatures / First Passage Stopping Time):
    Given an array `prices`, return an array `wait_days` such that `wait_days[i]`
    is the number of days you have to wait after day `i` to observe a strictly
    higher price. If no future day has a higher price, `wait_days[i] == 0`.

    TRACE EXAMPLE: `prices = [73, 74, 75, 71, 69, 72, 76, 73]`
      - i=0 (73): push index 0. Stack indices: [0] (vals: [73])
      - i=1 (74): 74 > 73! Pop 0 -> wait_days[0] = 1 - 0 = 1. Push 1. Stack: [1]
      - i=2 (75): 75 > 74! Pop 1 -> wait_days[1] = 2 - 1 = 1. Push 2. Stack: [2]
      - i=3 (71): 71 <= 75. Push 3. Stack: [2, 3] (vals: [75, 71])
      - i=4 (69): 69 <= 71. Push 4. Stack: [2, 3, 4] (vals: [75, 71, 69] -> decreasing!)
      - i=5 (72): 72 > 69 -> pop 4 (wait=1); 72 > 71 -> pop 3 (wait=2); 72 <= 75 stop!
                  Push 5. Stack: [2, 5] (vals: [75, 72])
      - i=6 (76): 76 > 72 -> pop 5 (wait=1); 76 > 75 -> pop 2 (wait=4). Push 6.
      - i=7 (73): Push 7. End of loop -> indices [6, 7] stay 0 in `wait_days`!

    AMORTIZED COMPLEXITY PROOF:
    Each index `0 .. N-1` is `append`ed to `stack` EXACTLY ONCE and `pop`ped
    AT MOST ONCE. Maximum total stack operations <= 2N -> strictly O(N) time!
    """
    n = len(prices)
    wait_days = [0] * n
    stack: List[int] = []  # Stores INDICES of unresolved days (decreasing prices)

    for today_idx, today_price in enumerate(prices):
        # Resolve all waiting earlier days whose price was beaten by today_price
        while stack and today_price > prices[stack[-1]]:
            prev_idx = stack.pop()
            wait_days[prev_idx] = today_idx - prev_idx

        stack.append(today_idx)

    return wait_days


# ==============================================================================
# PATTERN 3: Stack + Sorting Simulation (LeetCode 853 - Car Fleet)
# ==============================================================================
def car_fleet(target: int, position: List[int], speed: List[int]) -> int:
    """
    PROBLEM:
    `N` cars are driving along a single-lane highway toward `target` miles.
    Car `i` starts at `position[i]` with `speed[i]`. Cars cannot pass each other:
    if a faster car catches up to a slower car ahead, its speed drops to match
    the slower car, forming a single "fleet". Return the total number of fleets
    arriving at `target`.

    PHYSICS / KINEMATICS INSIGHT:
    Forget simulating discrete time ticks `dt`!
    Compute each car's unobstructed arrival time:
        eta_i = (target - position[i]) / speed[i]

    Sort cars from CLOSEST to `target` back to FURTHEST from `target`.
    Process cars in that order:
      - The car closest to `target` has nobody blocking it; it forms a fleet
        arriving at `eta_0`.
      - Suppose the car behind it has unobstructed `eta_1 <= eta_0`. Since it starts
        BEHIND car 0 yet would arrive EARLIER (or at the same time), its trajectory
        MUST intersect car 0 before `target`! It merges into car 0's fleet (arrival
        time stays `eta_0`, capped by the slower leader!).
      - If `eta_1 > eta_0`, it NEVER catches car 0 -> it becomes the leader of a
        BRAND NEW slower fleet behind car 0!

    Complexity:
        Time:  O(N log N) due to sorting by starting position.
        Space: O(N) for sorted pairs and stack.
    """
    # Pair up (position, unobstructed_eta) and sort descending by position
    cars = sorted(
        [(pos, (target - pos) / spd) for pos, spd in zip(position, speed)],
        reverse=True,
    )

    fleet_etas: List[float] = []

    for _, eta in cars:
        # Only forms a NEW fleet if it arrives strictly later than the fleet ahead
        if not fleet_etas or eta > fleet_etas[-1]:
            fleet_etas.append(eta)

    return len(fleet_etas)


if __name__ == "__main__":
    ms = MinStack()
    ms.push(-2)
    ms.push(0)
    ms.push(-3)
    assert ms.getMin() == -3
    ms.pop()
    assert ms.top() == 0 and ms.getMin() == -2

    assert days_until_higher_price([73, 74, 75, 71, 69, 72, 76, 73]) == [1, 1, 4, 2, 1, 1, 0, 0]
    assert car_fleet(12, [10, 8, 0, 5, 3], [2, 4, 1, 1, 3]) == 3
    print("File 04: All assertions passed!")
