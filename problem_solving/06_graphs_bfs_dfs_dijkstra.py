"""
================================================================================
FILE 06: GRAPHS — DFS, BFS, TOPOLOGICAL SORT & DIJKSTRA
================================================================================
Target Level: LeetCode Medium / Quant Research & Desk Quant Interviews

HOW TO REPRESENT A GRAPH IN PYTHON:
-----------------------------------
Suppose a graph G = (V, E) has |V| vertices and |E| edges.
1. Adjacency List (USE THIS 95% OF THE TIME):
     - Unweighted: `adj = defaultdict(list)`  -> `adj[u].append(v)`
     - Weighted:   `adj = defaultdict(list)`  -> `adj[u].append((v, weight))`
     - Space: O(V + E). Iterating neighbors of `u` takes O(degree(u)).
2. Implicit 2D Grid Graph:
     - A matrix `grid[r][c]` of size M x N IS a graph where each cell `(r, c)`
       is a node with up to 4 neighbors: `[(r+1,c), (r-1,c), (r,c+1), (r,c-1)]`!
3. Adjacency Matrix:
     - `mat[u][v] = weight`. Space O(V^2). Only use when V is small (e.g., V <= 500)
       and the graph is dense (like an N x N FX cross-rate matrix!).

WHICH GRAPH ALGORITHM DO I PICK? (MEMORIZE THIS DECISION TREE!):
----------------------------------------------------------------
1. Explore connected components, flood-fill islands, detect cycles, or explore
   all paths -> **DFS** (Recursion or explicit Stack) OR **BFS**. Time: O(V + E).
2. SHORTEST PATH in an **UNWEIGHTED** graph (every edge costs 1 step) ->
   **BFS** (`collections.deque`)! NEVER use DFS for shortest path (DFS explores
   deep arbitrary winding paths first!). Time: O(V + E).
3. Dependency ordering / Scheduling / Pricing DAG evaluation order / Detecting
   circular dependencies -> **Topological Sort (Kahn's BFS with In-Degrees)**.
4. SHORTEST PATH in a **NON-NEGATIVE WEIGHTED** graph (`weight >= 0`) ->
   **Dijkstra's Algorithm** (Min-Heap Priority Queue). Time: O((V + E) log V).
5. Negative weights OR **FX Triangular/Multi-hop Arbitrage Detection** ->
   **Bellman-Ford** (O(V * E)).
   *Quant Math Note*: In FX markets, converting USD -> EUR -> GBP -> USD multiplies
   rates: `R_1 * R_2 * R_3 > 1` (arbitrage!). Taking `-log(R)` turns multiplication
   into addition: `(-log R_1) + (-log R_2) + (-log R_3) < 0`—a **Negative Weight
   Cycle**! Dijkstra FAILS on negative cycles; Bellman-Ford detects them!
================================================================================
"""

import heapq
import math
from collections import defaultdict, deque
from typing import List, Tuple


# ==============================================================================
# PATTERN 1: Multi-Source Shortest-Path BFS on 2D Grid (LC 994 - Rotting Oranges)
# ==============================================================================
def oranges_rotting_multi_source_bfs(grid: List[List[int]]) -> int:
    """
    PROBLEM (LeetCode 994 - Canonical Multi-Source BFS):
    In an M x N grid: `0` = empty, `1` = fresh node, `2` = infected/source node.
    Every minute, any fresh node 4-directionally adjacent to a source node becomes
    infected. Return the minimum minutes until NO fresh nodes remain, or `-1` if
    impossible. (Think contagion spread across a grid or wavefront propagation!)

    CRITICAL BFS RULES FOR INTERVIEWS:
    1. ALWAYS use `collections.deque` and `.popleft()` (O(1))—NEVER `list.pop(0)` (O(N))!
    2. Mark a neighbor as visited/infected THE MOMENT YOU ENQUEUE IT, NOT when
       you pop it! Why? If you wait until pop time, 3 different neighbors might
       push the SAME cell into the queue before it gets popped, causing exponential
       duplicate queue blowup!
    3. Multi-Source Trick: Push ALL initial `t = 0` sources into `queue` BEFORE
       starting the BFS loop—the wavefront expands from all sources in parallel!

    Complexity:
        Time:  O(M * N) - each cell visited at most once.
        Space: O(M * N) - queue size bounded by grid size.
    """
    rows, cols = len(grid), len(grid[0])
    queue: deque[Tuple[int, int]] = deque()
    fresh_count = 0

    # Initialize t = 0 wavefront
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == 2:
                queue.append((r, c))
            elif grid[r][c] == 1:
                fresh_count += 1

    if fresh_count == 0:
        return 0

    minutes = 0
    directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]

    # Level-by-level BFS: each outer iteration represents EXACTLY 1 discrete time step!
    while queue and fresh_count > 0:
        minutes += 1
        current_wave_size = len(queue)

        for _ in range(current_wave_size):
            r, c = queue.popleft()
            for dr, dc in directions:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 1:
                    grid[nr][nc] = 2  # Mark visited IMMEDIATELY upon enqueue!
                    fresh_count -= 1
                    queue.append((nr, nc))

    return minutes if fresh_count == 0 else -1


# ==============================================================================
# PATTERN 2: DAG Cycle Detection & Topological Sort (LC 207 / 210 - Course Schedule)
# ==============================================================================
def topological_order_kahns(
    num_nodes: int, dependencies: List[Tuple[int, int]]
) -> List[int]:
    """
    PROBLEM (LeetCode 210 - Course Schedule II / Desk Quant Pricing Graph):
    Desk Quant pricing libraries represent curves, vol surfaces, and derivative
    trades as a **Directed Acyclic Graph (DAG)** (e.g., Goldman Sachs' SecDB /
    Bank of America's Quartz / JPMorgan's Athena!).
    Given `dependencies` where `(target, prereq)` means `prereq` must be computed
    BEFORE `target`, return a valid evaluation order, or `[]` if a circular
    dependency (cycle) exists!

    KAHN'S ALGORITHM (In-Degree Peeling):
    - `in_degree[u]` = number of unresolved prerequisites pointing into `u`.
    - Any node with `in_degree == 0` can be evaluated IMMEDIATELY!
    - Enqueue all `in_degree == 0` nodes. Pop `u`, append to `order`, and decrement
      `in_degree[v]` for all dependents `v` of `u`. Whenever `in_degree[v]` hits 0,
      enqueue `v`!
    - CYCLE DETECTION THEOREM: If a cycle exists (A -> B -> A), NO node in the
      cycle ever reaches `in_degree == 0`! Thus `len(order) < num_nodes` iff a
      cycle exists!

    Complexity:
        Time:  O(V + E)
        Space: O(V + E)
    """
    adj = defaultdict(list)
    in_degree = [0] * num_nodes

    for target, prereq in dependencies:
        adj[prereq].append(target)  # Directed edge: prereq -> target
        in_degree[target] += 1

    # Seed queue with all source nodes (0 prerequisites)
    queue = deque([u for u in range(num_nodes) if in_degree[u] == 0])
    topo_order: List[int] = []

    while queue:
        u = queue.popleft()
        topo_order.append(u)

        for v in adj[u]:
            in_degree[v] -= 1
            if in_degree[v] == 0:
                queue.append(v)

    # If not all nodes were processed, a cycle prevented remaining nodes from hitting 0
    return topo_order if len(topo_order) == num_nodes else []


# ==============================================================================
# PATTERN 3: Dijkstra's Shortest Path (LeetCode 743 - Network Delay Time)
# ==============================================================================
def dijkstra_network_delay(
    edges: List[Tuple[int, int, float]], num_nodes: int, start_node: int
) -> float:
    """
    PROBLEM (LeetCode 743 - Network Delay Time):
    You have `num_nodes` labeled `1` to `num_nodes` (think colocation microwave
    relays between London LD4, Frankfurt FR2, Chicago, Tokyo) and directed latency
    edges `(u, v, latency_ms)` where `latency_ms >= 0`.
    A packet leaves `start_node` at `t = 0`. Return the minimum time for ALL nodes
    to receive the signal, or `-1.0` if any node is unreachable.

    HOW DIJKSTRA WORKS (Greedy Wavefront Relaxation):
    Maintain `dist[u] = inf` (best known distance to `u`), with `dist[start] = 0`.
    Push `(0.0, start_node)` into a Min-Heap.
    Repeatedly pop `(d, u)`—the closest unfinalized node:
      1. LAZY SKIP (Crucial Optimization!): Because Python `heapq` has no
         `decrease_key`, we may have pushed `(10, u)` earlier and `(6, u)` later.
         When `(10, u)` eventually pops, check `if d > dist[u]: continue`!
      2. Because all edge weights are >= 0, no detour through other nodes can ever
         improve upon `d`! Node `u` is now permanently optimal.
      3. Relax outgoing edges `(u, v, w)`: if `d + w < dist[v]`, update `dist[v]`
         and push `(dist[v], v)` into the heap!

    Complexity:
        Time:  O((V + E) log V)
        Space: O(V + E)
    """
    adj = defaultdict(list)
    for u, v, weight in edges:
        adj[u].append((v, weight))

    dist = {node: math.inf for node in range(1, num_nodes + 1)}
    dist[start_node] = 0.0

    # Min-heap of (cumulative_distance, node)
    min_heap: List[Tuple[float, int]] = [(0.0, start_node)]

    while min_heap:
        current_dist, u = heapq.heappop(min_heap)

        # Skip stale outdated heap entries!
        if current_dist > dist[u]:
            continue

        for v, weight in adj[u]:
            candidate_dist = current_dist + weight
            if candidate_dist < dist[v]:
                dist[v] = candidate_dist
                heapq.heappush(min_heap, (candidate_dist, v))

    max_latency = max(dist.values())
    return max_latency if max_latency < math.inf else -1.0


# ==============================================================================
# PATTERN 4: Quant Bonus - FX Currency Arbitrage via Bellman-Ford Negative Cycle
# ==============================================================================
def has_fx_arbitrage(
    currencies: List[str], quotes: List[Tuple[str, str, float]]
) -> bool:
    """
    CLASSIC QUANT INTERVIEW PROBLEM (Jane Street / Citadel / Optiver favorite!):
    Given FX exchange rates `(src_ccy, dst_ccy, rate)` where 1 unit of `src_ccy`
    buys `rate` units of `dst_ccy`, determine if there exists a cyclic sequence
    of trades starting and ending in the same currency that yields > 1.0 units!

    MATHEMATICAL REDUCTION:
    Arbitrage cycle condition:
        r_1 * r_2 * ... * r_k > 1
    Take natural log on both sides and multiply by -1:
        (-ln r_1) + (-ln r_2) + ... + (-ln r_k) < 0
    Define edge weight `w(u, v) = -math.log(rate)`.
    Now FX arbitrage exists IF AND ONLY IF the directed graph contains a
    **Negative-Weight Cycle**!

    Bellman-Ford relaxes all E edges V-1 times (since any simple path without
    cycles has at most V-1 edges). If ANY edge can STILL be relaxed on iteration V,
    a negative cycle MUST exist!

    Complexity:
        Time:  O(V * E)
        Space: O(V)
    """
    # Initialize all distances to 0.0 (equivalent to connecting a virtual source
    # node to every currency with weight 0 so disconnected components are checked too!)
    dist = {ccy: 0.0 for ccy in currencies}
    log_edges = [(u, v, -math.log(rate)) for u, v, rate in quotes]
    v_count = len(currencies)

    # Relax all edges V - 1 times
    for _ in range(v_count - 1):
        updated = False
        for u, v, w in log_edges:
            if dist[u] + w < dist[v] - 1e-12:
                dist[v] = dist[u] + w
                updated = True
        if not updated:
            return False  # Converged early -> no negative cycle!

    # V-th check: if any edge STILL decreases distance, negative cycle exists!
    for u, v, w in log_edges:
        if dist[u] + w < dist[v] - 1e-12:
            return True

    return False


if __name__ == "__main__":
    assert oranges_rotting_multi_source_bfs([[2, 1, 1], [1, 1, 0], [0, 1, 1]]) == 4
    order = topological_order_kahns(4, [(1, 0), (2, 0), (3, 1), (3, 2)])
    assert order[0] == 0 and order[-1] == 3
    assert dijkstra_network_delay([(2, 1, 1.0), (2, 3, 1.0), (3, 4, 1.0)], 4, 2) == 2.0
    # Triangular FX arbitrage: USD -> EUR (0.92) -> GBP (0.86) -> USD (1.28) => prod = 1.0127 > 1!
    assert has_fx_arbitrage(
        ["USD", "EUR", "GBP"],
        [("USD", "EUR", 0.92), ("EUR", "GBP", 0.86), ("GBP", "USD", 1.28)],
    ) is True
    print("File 06: All assertions passed!")
