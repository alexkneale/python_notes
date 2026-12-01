"""
================================================================================
FILE 05: HEAPS / PRIORITY QUEUES & LIMIT ORDER BOOKS
================================================================================
Target Level: LeetCode Medium-Hard / Desk Quant & Microstructure Interviews

HOW A BINARY HEAP WORKS UNDER THE HOOD:
---------------------------------------
A Binary Heap is a Complete Binary Tree packed flat inside a standard Python `list`
(zero pointer overhead, super cache-friendly!):
  - Root (minimum element in a Min-Heap) sits at index `0`.
  - For any node at index `i`:
      - Left Child index:  `2 * i + 1`
      - Right Child index: `2 * i + 2`
      - Parent index:      `(i - 1) // 2`
  - Heap Property (Min-Heap): `heap[parent] <= heap[child]` for every node.
    NOTE: A heap is NOT fully sorted! Only `heap[0]` is guaranteed to be the
    minimum! Siblings have no ordering relationship.

TIME COMPLEXITIES OF PYTHON'S `heapq` MODULE:
---------------------------------------------
  - Peek minimum:          `heap[0]`               -> O(1)
  - Push element:          `heapq.heappush(h, x)`  -> O(log N) (sifts up tree height)
  - Pop minimum:           `heapq.heappop(h)`      -> O(log N) (swaps root with last, sifts down)
  - Build heap in-place:   `heapq.heapify(arr)`    -> O(N)!! (NOT O(N log N)—convergent geometric series!)

CRITICAL PYTHON `heapq` GOTCHAS:
--------------------------------
1. Python ONLY provides a **Min-Heap**!
   To simulate a **Max-Heap** for numbers, negate values upon push AND pop:
       `heapq.heappush(max_heap, -x)`  and  `val = -heapq.heappop(max_heap)`
2. Tuple Tie-Breaking:
   If you push tuples `(priority, tie_breaker, payload)`, Python compares element 0
   first; if tied, it compares element 1, etc.
   WARNING: Never let comparison reach an unorderable custom object (like a `dict`
   or custom class without `__lt__`), or Python raises `TypeError`! Always place
   a unique monotonic integer `seq_id` before any unorderable object!
3. Lazy Deletion Pattern:
   Removing an arbitrary element from the middle of a heap takes O(N) unless you
   use **Lazy Deletion**: mark cancelled IDs in a hash set `cancelled_ids` in O(1),
   and simply discard stale cancelled orders whenever they bubble up to `heap[0]`!
================================================================================
"""

import heapq
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Tuple


# ==============================================================================
# PATTERN 1: Bounded Min-Heap of Size K (LeetCode 347 / 215 - Top K Elements)
# ==============================================================================
def top_k_frequent(nums: List[int], k: int) -> List[int]:
    """
    PROBLEM:
    Given an integer array `nums` and an integer `k`, return the `k` most
    frequent elements in better than O(N log N) time.

    COUNTER-INTUITIVE INSIGHT (Why use a MIN-heap to find the LARGEST K?!):
    If you want the Top K largest frequencies, maintain a MIN-heap capped at
    size `k`!
      - `min_heap[0]` is the SMALLEST ("weakest") member currently in the VIP club
        of Top-K elements.
      - When a new candidate arrives, if `len(heap) > k`, `heappop` immediately
        kicks out the weakest member in O(log k)!
      - At the end, only the `k` strongest champions survive in the heap!

    Complexity:
        Time:  O(N + U log k), where U <= N is unique elements. Notice when k << N
               (e.g., top 10 signals out of 10,000,000), O(N log 10) is effectively O(N)!
        Space: O(U) for Counter + O(k) for the heap.
    """
    freq_map = Counter(nums)  # O(N)
    min_heap: List[Tuple[int, int]] = []  # Stores (frequency, number)

    for num, freq in freq_map.items():
        heapq.heappush(min_heap, (freq, num))
        if len(min_heap) > k:
            heapq.heappop(min_heap)  # Evict lowest frequency in O(log k)

    return [num for freq, num in min_heap]


# ==============================================================================
# PATTERN 2: Two-Heap Streaming Median (LeetCode 295 - Quant Interview Staple!)
# ==============================================================================
class StreamingMedianTracker:
    """
    PROBLEM (LeetCode 295 - Find Median from Data Stream):
    Ticks arrive one by one in real time. Support:
      - `add_tick(price)` in O(log N)
      - `get_median()`    in O(1)

    ARCHITECTURE (Two Balanced Heaps):
    Partition all seen numbers into two halves around the median:
      1. `lower_half` (MAX-Heap via negation): holds the smaller half of numbers.
         Its top (`-lower_half[0]`) is the LARGEST of the small numbers!
      2. `upper_half` (MIN-Heap): holds the larger half of numbers.
         Its top (`upper_half[0]`) is the SMALLEST of the large numbers!

    TWO INVARIANTS WE MAINTAIN AFTER EVERY INSERTION:
      - Order Invariant:  max(lower_half) <= min(upper_half)
      - Size Invariant:   len(lower_half) == len(upper_half)  OR
                          len(lower_half) == len(upper_half) + 1
    """

    def __init__(self) -> None:
        self.lower_half: List[float] = []  # Max-heap (stored negated!)
        self.upper_half: List[float] = []  # Min-heap (stored positive)

    def add_tick(self, val: float) -> None:
        # Step 1: Push to `lower_half`, then move `lower_half`'s max to `upper_half`
        # This guarantees the Order Invariant (every element in upper >= lower)!
        heapq.heappush(self.lower_half, -val)
        largest_of_lower = -heapq.heappop(self.lower_half)
        heapq.heappush(self.upper_half, largest_of_lower)

        # Step 2: Restore Size Invariant if `upper_half` grew larger than `lower_half`
        if len(self.upper_half) > len(self.lower_half):
            smallest_of_upper = heapq.heappop(self.upper_half)
            heapq.heappush(self.lower_half, -smallest_of_upper)

    def get_median(self) -> float:
        if len(self.lower_half) > len(self.upper_half):
            return -self.lower_half[0]
        return (-self.lower_half[0] + self.upper_half[0]) / 2.0


# ==============================================================================
# PATTERN 3: Price-Time Priority Limit Order Book (LOB) with Lazy Cancellation
# ==============================================================================
@dataclass
class TradeFill:
    buy_order_id: int
    sell_order_id: int
    execution_price: float
    quantity: int


class LimitOrderBook:
    """
    DESK QUANT / EXCHANGE MATCHING ENGINE TUTORIAL:
    Implements continuous double-auction matching under **Price-Time Priority** (FIFO):
      1. BIDS (Buy orders): Highest price has priority. Tie-breaker: EARLIEST arrival!
         -> Heap tuple: `(-price, timestamp_seq, order_id)`
            Why does `-price` work with `+timestamp_seq`?
            In a Min-Heap:
              - Price 101.5 -> -101.5 < -101.0 (Price 101.0), so 101.5 wins!
              - If two bids are at 101.5, `-101.5 == -101.5`, so Python compares
                `timestamp_seq`: seq 1 < seq 2, so the EARLIER order wins!
      2. ASKS (Sell orders): Lowest price has priority. Tie-breaker: EARLIEST arrival!
         -> Heap tuple: `(+price, timestamp_seq, order_id)`

      3. LAZY CANCELLATION:
         In real order books, >90% of limit orders are cancelled before filling!
         Removing an order from the middle of a heap would scan O(N).
         Instead, we keep `self.active_qty[order_id]`. Cancelling sets
         `active_qty[order_id] = 0` in O(1)! Before reading the top of bid/ask
         heaps, `_clean_top()` pops any dead `qty == 0` orders in O(log N) amortized.
    """

    def __init__(self) -> None:
        self.bids: List[Tuple[float, int, int]] = []  # (-price, seq, order_id)
        self.asks: List[Tuple[float, int, int]] = []  # (+price, seq, order_id)
        self.active_qty: Dict[int, int] = {}          # {order_id: remaining_qty}
        self._seq: int = 0

    def _clean_bids(self) -> None:
        """Evict cancelled or fully-filled orders sitting at top of bid book."""
        while self.bids and self.active_qty.get(self.bids[0][2], 0) == 0:
            heapq.heappop(self.bids)

    def _clean_asks(self) -> None:
        """Evict cancelled or fully-filled orders sitting at top of ask book."""
        while self.asks and self.active_qty.get(self.asks[0][2], 0) == 0:
            heapq.heappop(self.asks)

    def cancel_order(self, order_id: int) -> bool:
        """O(1) Lazy Cancellation."""
        if self.active_qty.get(order_id, 0) > 0:
            self.active_qty[order_id] = 0
            return True
        return False

    def submit_limit_order(
        self, order_id: int, side: str, price: float, qty: int
    ) -> List[TradeFill]:
        """
        Matches an incoming aggressive limit order against resting liquidity,
        then rests any residual unfilled quantity on the book.
        Note: Trades execute at the RESTING (passive maker's) limit price!
        """
        self._seq += 1
        fills: List[TradeFill] = []
        remaining = qty

        if side.upper() == "BUY":
            # Cross against resting Asks as long as best_ask <= buy_limit_price
            while remaining > 0:
                self._clean_asks()
                if not self.asks or self.asks[0][0] > price:
                    break

                ask_price, _, ask_id = self.asks[0]
                resting_qty = self.active_qty[ask_id]
                traded_qty = min(remaining, resting_qty)

                fills.append(TradeFill(order_id, ask_id, ask_price, traded_qty))
                remaining -= traded_qty
                self.active_qty[ask_id] -= traded_qty

                if self.active_qty[ask_id] == 0:
                    heapq.heappop(self.asks)

            # Rest residual quantity on the Bid book
            if remaining > 0:
                self.active_qty[order_id] = remaining
                heapq.heappush(self.bids, (-price, self._seq, order_id))

        elif side.upper() == "SELL":
            # Cross against resting Bids as long as best_bid >= sell_limit_price
            while remaining > 0:
                self._clean_bids()
                if not self.bids or (-self.bids[0][0]) < price:
                    break

                neg_bid_price, _, bid_id = self.bids[0]
                bid_price = -neg_bid_price
                resting_qty = self.active_qty[bid_id]
                traded_qty = min(remaining, resting_qty)

                fills.append(TradeFill(bid_id, order_id, bid_price, traded_qty))
                remaining -= traded_qty
                self.active_qty[bid_id] -= traded_qty

                if self.active_qty[bid_id] == 0:
                    heapq.heappop(self.bids)

            # Rest residual quantity on the Ask book
            if remaining > 0:
                self.active_qty[order_id] = remaining
                heapq.heappush(self.asks, (price, self._seq, order_id))

        return fills

    def get_bbo(self) -> Tuple[float | None, float | None]:
        """Returns (Best Bid Price, Best Ask Price) in amortized O(1)."""
        self._clean_bids()
        self._clean_asks()
        best_bid = -self.bids[0][0] if self.bids else None
        best_ask = self.asks[0][0] if self.asks else None
        return best_bid, best_ask


if __name__ == "__main__":
    assert set(top_k_frequent([1, 1, 1, 2, 2, 3], 2)) == {1, 2}

    tracker = StreamingMedianTracker()
    for p in [100.0, 102.0, 101.0]:
        tracker.add_tick(p)
    assert tracker.get_median() == 101.0

    lob = LimitOrderBook()
    lob.submit_limit_order(1, "SELL", 100.5, 50)
    lob.submit_limit_order(2, "SELL", 100.5, 30)  # Later timestamp at same price
    lob.submit_limit_order(3, "SELL", 100.0, 20)  # Better ask price!
    lob.cancel_order(1)                           # Lazy-cancel order #1
    trades = lob.submit_limit_order(4, "BUY", 100.5, 40)
    # Should fill 20 @ 100.0 (order #3), skip cancelled #1, fill 20 @ 100.5 (order #2)!
    assert trades == [
        TradeFill(4, 3, 100.0, 20),
        TradeFill(4, 2, 100.5, 20),
    ]
    assert lob.get_bbo() == (None, 100.5)
    print("File 05: All assertions passed!")
