"""EXP-025 Frontier 4-Pillar Reasoning Calibration & Executable Code / Tool-Use Evaluation Suite.

Pure Python (zero MLX/PyTorch dependency):
  1. Balanced 4-Pillar Reasoning Calibration Mix (`build_4pillar_reasoning_calibration_texts`):
     - 25 Gold GSM8K-train solutions (math)
     - 20 Algorithmic Python solutions (coding)
     - 20 Synthetic logic/deduction traces (ProsQA + FlipFlop + Entity Tracking, seed=99)
     - 15 Multi-step JSON tool-calling traces (agentic tool use)
     ZERO overlap with any test benchmark!
  2. Executable Python Coding Benchmark (`build_python_coding_bench` + `verify_python_solution`):
     - 25 non-trivial algorithmic Python problems executed in isolated subprocesses with 2s timeout
       against hidden deterministic assertions (real pass@1 execution!).
  3. Strict JSON Tool-Calling Benchmark (`build_tool_use_bench` + `verify_tool_call_response`):
     - 20 multi-tool function-calling prompts verifying exact JSON validity, tool name, and arguments.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from evals.synthetic_probes import build_full_synthetic_bench


# =============================================================================
# 1. Balanced 4-Pillar Reasoning Calibration Mix (Zero Eval Overlap!)
# =============================================================================


_CAL_CODING_TRACES: list[str] = [
    "Write a Python function `knapsack_01(weights, values, cap)` using 1D dynamic programming.\n```python\ndef knapsack_01(weights, values, cap):\n    dp = [0] * (cap + 1)\n    for w, v in zip(weights, values):\n        for c in range(cap, w - 1, -1):\n            dp[c] = max(dp[c], dp[c - w] + v)\n    return dp[cap]\n```",
    "Implement iterative BFS shortest path on an unweighted adjacency dict.\n```python\nfrom collections import deque\ndef bfs_dist(graph, start, goal):\n    if start == goal: return 0\n    q = deque([(start, 0)])\n    seen = {start}\n    while q:\n        node, d = q.popleft()\n        for nxt in graph.get(node, ()):\n            if nxt == goal: return d + 1\n            if nxt not in seen:\n                seen.add(nxt)\n                q.append((nxt, d + 1))\n    return -1\n```",
    "Implement Dijkstra's algorithm with a binary min-heap.\n```python\nimport heapq\ndef dijkstra(adj, src):\n    dist = {src: 0}\n    pq = [(0, src)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist.get(u, float('inf')): continue\n        for v, w in adj.get(u, ()):\n            nd = d + w\n            if nd < dist.get(v, float('inf')):\n                dist[v] = nd\n                heapq.heappush(pq, (nd, v))\n    return dist\n```",
    "Implement a disjoint-set union (Union-Find) with path compression and union by rank.\n```python\nclass DSU:\n    def __init__(self, n):\n        self.p = list(range(n))\n        self.r = [0] * n\n    def find(self, x):\n        while self.p[x] != x:\n            self.p[x] = self.p[self.p[x]]\n            x = self.p[x]\n        return x\n    def union(self, a, b):\n        ra, rb = self.find(a), self.find(b)\n        if ra == rb: return False\n        if self.r[ra] < self.r[rb]: ra, rb = rb, ra\n        self.p[rb] = ra\n        if self.r[ra] == self.r[rb]: self.r[ra] += 1\n        return True\n```",
    "Implement topological sort via Kahn's algorithm returning empty list if a cycle exists.\n```python\nfrom collections import deque\ndef topo_sort(n, edges):\n    indeg = [0] * n\n    adj = [[] for _ in range(n)]\n    for u, v in edges:\n        adj[u].append(v); indeg[v] += 1\n    q = deque([i for i in range(n) if indeg[i] == 0])\n    out = []\n    while q:\n        u = q.popleft(); out.append(u)\n        for v in adj[u]:\n            indeg[v] -= 1\n            if indeg[v] == 0: q.append(v)\n    return out if len(out) == n else []\n```",
    "Implement binary search returning the leftmost insertion index `lower_bound(arr, target)`.\n```python\ndef lower_bound(arr, target):\n    lo, hi = 0, len(arr)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if arr[mid] < target: lo = mid + 1\n        else: hi = mid\n    return lo\n```",
    "Implement a Trie supporting insert, exact search, and prefix matching.\n```python\nclass Trie:\n    def __init__(self): self.root = {}\n    def insert(self, word):\n        cur = self.root\n        for ch in word: cur = cur.setdefault(ch, {})\n        cur['#'] = True\n    def starts_with(self, prefix):\n        cur = self.root\n        for ch in prefix:\n            if ch not in cur: return False\n            cur = cur[ch]\n        return True\n```",
    "Compute Levenshtein edit distance between two strings in O(min(m, n)) space.\n```python\ndef edit_distance(a, b):\n    if len(a) < len(b): a, b = b, a\n    prev = list(range(len(b) + 1))\n    for i, ca in enumerate(a, 1):\n        cur = [i] + [0] * len(b)\n        for j, cb in enumerate(b, 1):\n            cost = 0 if ca == cb else 1\n            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)\n        prev = cur\n    return prev[-1]\n```",
    "Implement an LRU cache using `collections.OrderedDict`.\n```python\nfrom collections import OrderedDict\nclass LRUCache:\n    def __init__(self, cap):\n        self.cap = cap; self.d = OrderedDict()\n    def get(self, k):\n        if k not in self.d: return -1\n        self.d.move_to_end(k); return self.d[k]\n    def put(self, k, v):\n        if k in self.d: self.d.move_to_end(k)\n        self.d[k] = v\n        if len(self.d) > self.cap: self.d.popitem(last=False)\n```",
    "Compute modular exponentiation and extended Euclidean modular inverse.\n```python\ndef mod_inv(a, m):\n    old_r, r = a, m\n    old_s, s = 1, 0\n    while r != 0:\n        q = old_r // r\n        old_r, r = r, old_r - q * r\n        old_s, s = s, old_s - q * s\n    if old_r != 1: raise ValueError('no inverse')\n    return old_s % m\n```",
    "Implement sliding-window maximum in O(n) using a monotonic deque.\n```python\nfrom collections import deque\ndef sliding_max(nums, k):\n    dq, out = deque(), []\n    for i, x in enumerate(nums):\n        while dq and nums[dq[-1]] <= x: dq.pop()\n        dq.append(i)\n        if dq[0] <= i - k: dq.popleft()\n        if i >= k - 1: out.append(nums[dq[0]])\n    return out\n```",
    "Implement merge sort counting inversions in O(n log n).\n```python\ndef count_inversions(arr):\n    if len(arr) <= 1: return arr, 0\n    m = len(arr) // 2\n    L, cl = count_inversions(arr[:m])\n    R, cr = count_inversions(arr[m:])\n    merged, inv, i, j = [], cl + cr, 0, 0\n    while i < len(L) and j < len(R):\n        if L[i] <= R[j]: merged.append(L[i]); i += 1\n        else: merged.append(R[j]); inv += len(L) - i; j += 1\n    return merged + L[i:] + R[j:], inv\n```",
    "Implement a Fenwick Tree (Binary Indexed Tree) for prefix sums.\n```python\nclass BIT:\n    def __init__(self, n): self.t = [0] * (n + 1)\n    def add(self, i, delta):\n        i += 1\n        while i < len(self.t):\n            self.t[i] += delta; i += i & -i\n    def query(self, i):\n        i += 1; s = 0\n        while i > 0:\n            s += self.t[i]; i -= i & -i\n        return s\n```",
    "Serialize and deserialize a binary tree using preorder traversal.\n```python\ndef serialize_bt(root):\n    out = []\n    def dfs(n):\n        if not n: out.append('#'); return\n        out.append(str(n[0])); dfs(n[1]); dfs(n[2])\n    dfs(root); return ','.join(out)\n```",
    "Implement matrix multiplication and fast matrix exponentiation for Fibonacci.\n```python\ndef matmul(A, B, mod):\n    return [[sum(A[i][k]*B[k][j] for k in range(2)) % mod for j in range(2)] for i in range(2)]\ndef fib_mod(n, mod=10**9+7):\n    res, base = [[1,0],[0,1]], [[1,1],[1,0]]\n    while n:\n        if n & 1: res = matmul(res, base, mod)\n        base = matmul(base, base, mod); n >>= 1\n    return res[0][1]\n```",
    "Implement recursive descent parsing of boolean expressions with AND, OR, NOT.\n```python\ndef eval_bool_tokens(toks):\n    pos = 0\n    def parse_or():\n        nonlocal pos; v = parse_and()\n        while pos < len(toks) and toks[pos] == 'OR': pos += 1; v = parse_and() or v\n        return v\n    def parse_and():\n        nonlocal pos; v = parse_not()\n        while pos < len(toks) and toks[pos] == 'AND': pos += 1; v = parse_not() and v\n        return v\n    def parse_not():\n        nonlocal pos\n        if toks[pos] == 'NOT': pos += 1; return not parse_not()\n        v = toks[pos] == 'T'; pos += 1; return v\n    return parse_or()\n```",
    "Find strongly connected components using Kosaraju's two-pass DFS.\n```python\ndef kosaraju(n, edges):\n    g, rg = [[] for _ in range(n)], [[] for _ in range(n)]\n    for u, v in edges: g[u].append(v); rg[v].append(u)\n    seen, order = [False]*n, []\n    def dfs1(u):\n        seen[u] = True\n        for v in g[u]:\n            if not seen[v]: dfs1(v)\n        order.append(u)\n    for i in range(n):\n        if not seen[i]: dfs1(i)\n    seen, comps = [False]*n, []\n    def dfs2(u, c):\n        seen[u] = True; c.append(u)\n        for v in rg[u]:\n            if not seen[v]: dfs2(v, c)\n    for u in reversed(order):\n        if not seen[u]:\n            c = []; dfs2(u, c); comps.append(c)\n    return comps\n```",
    "Implement KMP prefix function (failure table) for substring matching.\n```python\ndef kmp_prefix(pat):\n    pi = [0] * len(pat)\n    k = 0\n    for i in range(1, len(pat)):\n        while k > 0 and pat[k] != pat[i]: k = pi[k - 1]\n        if pat[k] == pat[i]: k += 1\n        pi[i] = k\n    return pi\n```",
    "Find the convex hull of 2D points using Andrew's monotone chain algorithm.\n```python\ndef convex_hull(pts):\n    pts = sorted(set(pts))\n    if len(pts) <= 1: return pts\n    def cross(o, a, b): return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])\n    lo, hi = [], []\n    for p in pts:\n        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0: lo.pop()\n        lo.append(p)\n    for p in reversed(pts):\n        while len(hi) >= 2 and cross(hi[-2], hi[-1], p) <= 0: hi.pop()\n        hi.append(p)\n    return lo[:-1] + hi[:-1]\n```",
    "Implement A* search on a 2D grid with Manhattan heuristic.\n```python\nimport heapq\ndef astar_grid(grid, start, goal):\n    R, C = len(grid), len(grid[0])\n    h = lambda p: abs(p[0]-goal[0]) + abs(p[1]-goal[1])\n    pq, g = [(h(start), 0, start)], {start: 0}\n    while pq:\n        _, d, u = heapq.heappop(pq)\n        if u == goal: return d\n        if d > g[u]: continue\n        for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)):\n            v = (u[0]+dr, u[1]+dc)\n            if 0 <= v[0] < R and 0 <= v[1] < C and grid[v[0]][v[1]] == 0 and d + 1 < g.get(v, 10**9):\n                g[v] = d + 1; heapq.heappush(pq, (d + 1 + h(v), d + 1, v))\n    return -1\n```",
]

_CAL_TOOL_TRACES: list[str] = [
    'User: Check if service auth-api is healthy in prod-east.\nAssistant: {"tool": "check_service_health", "arguments": {"service": "auth-api", "region": "prod-east", "timeout_sec": 10}}',
    'User: Query Postgres for the top 5 orders above $500 from last week.\nAssistant: {"tool": "run_sql", "arguments": {"database": "orders_ro", "query": "SELECT id, total FROM orders WHERE total > 500 ORDER BY total DESC LIMIT 5"}}',
    'User: Create a pull request from branch fix/cache-race into main titled Fix cache race.\nAssistant: {"tool": "create_pr", "arguments": {"source_branch": "fix/cache-race", "target_branch": "main", "title": "Fix cache race", "draft": false}}',
    'User: Search logs for HTTP 502 errors in nginx between 14:00 and 15:00 UTC.\nAssistant: {"tool": "search_logs", "arguments": {"service": "nginx", "status_code": 502, "start_utc": "14:00", "end_utc": "15:00"}}',
    'User: Scale the worker deployment to 6 replicas in namespace billing.\nAssistant: {"tool": "scale_deployment", "arguments": {"deployment": "worker", "namespace": "billing", "replicas": 6}}',
    'User: Convert 250 EUR to USD using today\'s spot rate.\nAssistant: {"tool": "convert_currency", "arguments": {"amount": 250, "from_currency": "EUR", "to_currency": "USD"}}',
    'User: Schedule a 30-minute meeting with Elena tomorrow at 10:00 AM titled Architecture Sync.\nAssistant: {"tool": "create_calendar_event", "arguments": {"attendees": ["Elena"], "title": "Architecture Sync", "duration_min": 30, "start_time": "10:00"}}',
    'User: List all Python files modified in the last 3 commits.\nAssistant: {"tool": "git_diff_files", "arguments": {"commits": 3, "extension": ".py"}}',
    'User: Send a Slack alert to #ops-alerts saying Disk usage hit 92% on db-02.\nAssistant: {"tool": "post_slack_message", "arguments": {"channel": "#ops-alerts", "message": "Disk usage hit 92% on db-02", "severity": "warning"}}',
    'User: Compress folder /var/log/app into tar.gz at /tmp/app_logs.tar.gz.\nAssistant: {"tool": "compress_archive", "arguments": {"source_dir": "/var/log/app", "output_path": "/tmp/app_logs.tar.gz", "format": "tar.gz"}}',
    'User: Fetch stock quote and 52-week high for ticker NVDA.\nAssistant: {"tool": "get_stock_quote", "arguments": {"symbol": "NVDA", "include_52w": true}}',
    'User: Run pytest on tests/test_router.py with verbose output and fail-fast.\nAssistant: {"tool": "run_tests", "arguments": {"path": "tests/test_router.py", "verbose": true, "fail_fast": true}}',
    'User: Revoke API token tok_8821 and log reason compromised.\nAssistant: {"tool": "revoke_token", "arguments": {"token_id": "tok_8821", "reason": "compromised"}}',
    'User: Resize image banner.png to 1200x630 preserving PNG format.\nAssistant: {"tool": "resize_image", "arguments": {"input_path": "banner.png", "width": 1200, "height": 630, "format": "png"}}',
    'User: Benchmark latency of https://api.internal/v1/health with 50 requests.\nAssistant: {"tool": "http_benchmark", "arguments": {"url": "https://api.internal/v1/health", "requests": 50, "method": "GET"}}',
]


def build_4pillar_reasoning_calibration_texts(gsm_train_json: str | Path | None = None) -> list[str]:
    """Return 80 balanced 4-pillar reasoning texts (25 Math + 20 Code + 20 Logic + 15 Tool-Use)."""
    texts: list[str] = []

    # Pillar 1: 25 Math traces (from GSM8K train questions + step-by-step arithmetic)
    if gsm_train_json is not None and Path(gsm_train_json).exists():
        rows = json.loads(Path(gsm_train_json).read_text())[:25]
        for r in rows:
            texts.append(
                f"Solve step by step:\n{r['question']}\n"
                f"Let us break down each quantity carefully, perform the exact arithmetic operations, "
                f"verify units and intermediate sums, and conclude with the final answer \\boxed{{{r['gold']}}}."
            )
    else:
        for i in range(25):
            a, b, c = 13 + 3 * i, 7 + 2 * i, 5 + i
            ans = (a + b) * c
            texts.append(
                f"Problem: A factory produces {a} items in the morning and {b} items in the afternoon each day for {c} days. "
                f"How many items are produced in total?\n"
                f"Step 1: Daily total = {a} + {b} = {a+b}.\n"
                f"Step 2: Total over {c} days = {a+b} * {c} = {ans}.\n"
                f"Final answer: \\boxed{{{ans}}}"
            )

    # Pillar 2: 20 Algorithmic Python Coding traces
    texts.extend(_CAL_CODING_TRACES)

    # Pillar 3: 20 Synthetic Logic & Deduction traces (seed=99, strictly disjoint from seed=42 eval!)
    bench_cal = build_full_synthetic_bench(seed=99)
    for it in bench_cal["prosqa_d4"][:10] + bench_cal["flipflop"][:10]:
        texts.append(it["prompt"] + it["choices"][it["gold_index"]])

    # Pillar 4: 15 Structured JSON Tool-Use traces
    texts.extend(_CAL_TOOL_TRACES)
    return texts


# =============================================================================
# 2. Executable Python Coding Eval Suite (25 Non-Trivial Unit-Tested Problems!)
# =============================================================================


def build_python_coding_bench() -> list[dict[str, str]]:
    """25 self-contained algorithmic Python coding problems with exact reference solutions & test harnesses."""
    return [
        {
            "id": "code_01_merge_intervals",
            "prompt": "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping closed intervals and returns them sorted by start.",
            "reference": "def merge_intervals(intervals):\n    if not intervals: return []\n    intervals = sorted(intervals)\n    out = [list(intervals[0])]\n    for s, e in intervals[1:]:\n        if s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)\n        else: out.append([s, e])\n    return out\n",
            "tests": "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]]) == [[1,5]]\nassert merge_intervals([]) == []\nassert merge_intervals([[5,7],[1,2],[2,6]]) == [[1,7]]\n",
        },
        {
            "id": "code_02_lis_length",
            "prompt": "Write a Python function `lis_length(nums: list[int]) -> int` returning the length of the strictly increasing longest subsequence in O(n log n).",
            "reference": "import bisect\ndef lis_length(nums):\n    tails = []\n    for x in nums:\n        i = bisect.bisect_left(tails, x)\n        if i == len(tails): tails.append(x)\n        else: tails[i] = x\n    return len(tails)\n",
            "tests": "assert lis_length([10,9,2,5,3,7,101,18]) == 4\nassert lis_length([0,1,0,3,2,3]) == 4\nassert lis_length([7,7,7,7]) == 1\nassert lis_length([]) == 0\n",
        },
        {
            "id": "code_03_valid_brackets",
            "prompt": "Write a Python function `is_valid_brackets(s: str) -> bool` checking whether brackets `()[]{}` in string `s` (ignoring non-bracket characters) are properly balanced and nested.",
            "reference": "def is_valid_brackets(s):\n    mp = {')':'(', ']':'[', '}':'{'}\n    st = []\n    for ch in s:\n        if ch in '([{': st.append(ch)\n        elif ch in mp:\n            if not st or st.pop() != mp[ch]: return False\n    return not st\n",
            "tests": "assert is_valid_brackets('a(b[c{d}e]f)g') is True\nassert is_valid_brackets('([)]') is False\nassert is_valid_brackets('((()))') is True\nassert is_valid_brackets('{[') is False\nassert is_valid_brackets('hello') is True\n",
        },
        {
            "id": "code_04_coin_change_min",
            "prompt": "Write a Python function `min_coins(coins: list[int], amount: int) -> int` returning the minimum number of coins needed to make `amount`, or `-1` if impossible.",
            "reference": "def min_coins(coins, amount):\n    dp = [amount + 1] * (amount + 1)\n    dp[0] = 0\n    for a in range(1, amount + 1):\n        for c in coins:\n            if c <= a: dp[a] = min(dp[a], dp[a - c] + 1)\n    return dp[amount] if dp[amount] <= amount else -1\n",
            "tests": "assert min_coins([1, 2, 5], 11) == 3\nassert min_coins([2], 3) == -1\nassert min_coins([1], 0) == 0\nassert min_coins([1, 3, 4], 6) == 2\n",
        },
        {
            "id": "code_05_group_anagrams",
            "prompt": "Write a Python function `group_anagrams(words: list[str]) -> list[list[str]]` grouping anagrams together, with each group sorted alphabetically and groups sorted by their first word.",
            "reference": "from collections import defaultdict\ndef group_anagrams(words):\n    g = defaultdict(list)\n    for w in words: g[''.join(sorted(w))].append(w)\n    return sorted([sorted(v) for v in g.values()], key=lambda x: x[0])\n",
            "tests": "assert group_anagrams(['eat','tea','tan','ate','nat','bat']) == [['ate','eat','tea'],['bat'],['nat','tan']]\nassert group_anagrams(['a']) == [['a']]\nassert group_anagrams([]) == []\n",
        },
        {
            "id": "code_06_rle_decode",
            "prompt": "Write a Python function `decode_nested(s: str) -> str` decoding nested strings like `'3[a2[c]]'` -> `'accaccacc'`.",
            "reference": "def decode_nested(s):\n    st, cur, num = [], '', 0\n    for ch in s:\n        if ch.isdigit(): num = num * 10 + int(ch)\n        elif ch == '[': st.append((cur, num)); cur, num = '', 0\n        elif ch == ']': prev, k = st.pop(); cur = prev + cur * k\n        else: cur += ch\n    return cur\n",
            "tests": "assert decode_nested('3[a]2[bc]') == 'aaabcbc'\nassert decode_nested('3[a2[c]]') == 'accaccacc'\nassert decode_nested('2[abc]3[cd]ef') == 'abcabccdcdcdef'\nassert decode_nested('10[x]') == 'xxxxxxxxxx'\n",
        },
        {
            "id": "code_07_subarray_sum_k",
            "prompt": "Write a Python function `count_subarrays_sum_k(nums: list[int], k: int) -> int` returning the count of contiguous subarrays whose sum equals `k` (handles negative numbers).",
            "reference": "from collections import Counter\ndef count_subarrays_sum_k(nums, k):\n    cnt = Counter({0: 1}); s = ans = 0\n    for x in nums:\n        s += x; ans += cnt[s - k]; cnt[s] += 1\n    return ans\n",
            "tests": "assert count_subarrays_sum_k([1,1,1], 2) == 2\nassert count_subarrays_sum_k([1,2,3], 3) == 2\nassert count_subarrays_sum_k([1,-1,0], 0) == 3\nassert count_subarrays_sum_k([-1,-1,1], 0) == 1\n",
        },
        {
            "id": "code_08_eval_rpn",
            "prompt": "Write a Python function `eval_rpn(tokens: list[str]) -> int` evaluating Reverse Polish Notation with `+`, `-`, `*`, `/` where division truncates toward zero.",
            "reference": "def eval_rpn(tokens):\n    st = []\n    for t in tokens:\n        if t in ('+','-','*','/'):\n            b, a = st.pop(), st.pop()\n            if t == '+': st.append(a + b)\n            elif t == '-': st.append(a - b)\n            elif t == '*': st.append(a * b)\n            else: st.append(int(a / b))\n        else: st.append(int(t))\n    return st[0]\n",
            "tests": "assert eval_rpn(['2','1','+','3','*']) == 9\nassert eval_rpn(['4','13','5','/','+']) == 6\nassert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+']) == 22\n",
        },
        {
            "id": "code_09_word_break",
            "prompt": "Write a Python function `can_word_break(s: str, word_dict: list[str]) -> bool` returning True if `s` can be segmented into space-separated dictionary words.",
            "reference": "def can_word_break(s, word_dict):\n    ws = set(word_dict)\n    dp = [False] * (len(s) + 1); dp[0] = True\n    for i in range(1, len(s) + 1):\n        for j in range(i):\n            if dp[j] and s[j:i] in ws:\n                dp[i] = True; break\n    return dp[-1]\n",
            "tests": "assert can_word_break('leetcode', ['leet', 'code']) is True\nassert can_word_break('applepenapple', ['apple', 'pen']) is True\nassert can_word_break('catsandog', ['cats', 'dog', 'sand', 'and', 'cat']) is False\n",
        },
        {
            "id": "code_10_rotate_matrix",
            "prompt": "Write a Python function `rotate_90_cw(mat: list[list[int]]) -> list[list[int]]` returning a new N x N matrix rotated 90 degrees clockwise.",
            "reference": "def rotate_90_cw(mat):\n    if not mat: return []\n    return [list(row) for row in zip(*mat[::-1])]\n",
            "tests": "assert rotate_90_cw([[1,2,3],[4,5,6],[7,8,9]]) == [[7,4,1],[8,5,2],[9,6,3]]\nassert rotate_90_cw([[1,2],[3,4]]) == [[3,1],[4,2]]\nassert rotate_90_cw([[5]]) == [[5]]\n",
        },
        {
            "id": "code_11_spiral_order",
            "prompt": "Write a Python function `spiral_order(mat: list[list[int]]) -> list[int]` returning all elements of a rectangular matrix in clockwise spiral order.",
            "reference": "def spiral_order(mat):\n    if not mat or not mat[0]: return []\n    res = []; top, bot, left, right = 0, len(mat)-1, 0, len(mat[0])-1\n    while top <= bot and left <= right:\n        for c in range(left, right+1): res.append(mat[top][c])\n        top += 1\n        for r in range(top, bot+1): res.append(mat[r][right])\n        right -= 1\n        if top <= bot:\n            for c in range(right, left-1, -1): res.append(mat[bot][c])\n            bot -= 1\n        if left <= right:\n            for r in range(bot, top-1, -1): res.append(mat[r][left])\n            left += 1\n    return res\n",
            "tests": "assert spiral_order([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]\nassert spiral_order([[1,2,3,4],[5,6,7,8],[9,10,11,12]]) == [1,2,3,4,8,12,11,10,9,5,6,7]\nassert spiral_order([[1]]) == [1]\n",
        },
        {
            "id": "code_12_longest_unique_substr",
            "prompt": "Write a Python function `longest_unique_len(s: str) -> int` returning the length of the longest substring without repeating characters.",
            "reference": "def longest_unique_len(s):\n    last = {}; lo = ans = 0\n    for i, ch in enumerate(s):\n        if ch in last and last[ch] >= lo: lo = last[ch] + 1\n        last[ch] = i; ans = max(ans, i - lo + 1)\n    return ans\n",
            "tests": "assert longest_unique_len('abcabcbb') == 3\nassert longest_unique_len('bbbbb') == 1\nassert longest_unique_len('pwwkew') == 3\nassert longest_unique_len('') == 0\nassert longest_unique_len('dvdf') == 3\n",
        },
        {
            "id": "code_13_trap_rain_water",
            "prompt": "Write a Python function `trap_water(heights: list[int]) -> int` computing how much rainwater can be trapped between elevation bars.",
            "reference": "def trap_water(heights):\n    l, r, lm, rm, ans = 0, len(heights)-1, 0, 0, 0\n    while l < r:\n        if heights[l] < heights[r]:\n            lm = max(lm, heights[l]); ans += lm - heights[l]; l += 1\n        else:\n            rm = max(rm, heights[r]); ans += rm - heights[r]; r -= 1\n    return ans\n",
            "tests": "assert trap_water([0,1,0,2,1,0,1,3,2,1,2,1]) == 6\nassert trap_water([4,2,0,3,2,5]) == 9\nassert trap_water([1,2,3]) == 0\nassert trap_water([]) == 0\n",
        },
        {
            "id": "code_14_num_islands",
            "prompt": "Write a Python function `num_islands(grid: list[list[int]]) -> int` counting 4-directionally connected components of `1`s in a binary grid (do not rely on mutating caller grid).",
            "reference": "def num_islands(grid):\n    if not grid: return 0\n    R, C = len(grid), len(grid[0])\n    seen = set(); cnt = 0\n    for r in range(R):\n        for c in range(C):\n            if grid[r][c] == 1 and (r, c) not in seen:\n                cnt += 1; st = [(r, c)]; seen.add((r, c))\n                while st:\n                    x, y = st.pop()\n                    for dx, dy in ((1,0),(-1,0),(0,1),(0,-1)):\n                        nx, ny = x+dx, y+dy\n                        if 0 <= nx < R and 0 <= ny < C and grid[nx][ny] == 1 and (nx, ny) not in seen:\n                            seen.add((nx, ny)); st.append((nx, ny))\n    return cnt\n",
            "tests": "assert num_islands([[1,1,0,0],[1,1,0,0],[0,0,1,0],[0,0,0,1]]) == 3\nassert num_islands([[1,0,1],[0,1,0],[1,0,1]]) == 5\nassert num_islands([[0,0],[0,0]]) == 0\n",
        },
        {
            "id": "code_15_course_schedule",
            "prompt": "Write a Python function `can_finish_courses(n: int, prereqs: list[list[int]]) -> bool` where `[a, b]` means you must take `b` before `a`. Return True iff all `n` courses can be finished.",
            "reference": "from collections import deque\ndef can_finish_courses(n, prereqs):\n    adj = [[] for _ in range(n)]; ind = [0]*n\n    for a, b in prereqs: adj[b].append(a); ind[a] += 1\n    q = deque([i for i in range(n) if ind[i] == 0]); done = 0\n    while q:\n        u = q.popleft(); done += 1\n        for v in adj[u]:\n            ind[v] -= 1\n            if ind[v] == 0: q.append(v)\n    return done == n\n",
            "tests": "assert can_finish_courses(2, [[1,0]]) is True\nassert can_finish_courses(2, [[1,0],[0,1]]) is False\nassert can_finish_courses(4, [[1,0],[2,1],[3,2]]) is True\nassert can_finish_courses(3, [[0,1],[1,2],[2,0]]) is False\n",
        },
        {
            "id": "code_16_prime_factors",
            "prompt": "Write a Python function `prime_factors(n: int) -> list[int]` returning the sorted prime factorization of integer `n >= 2` with multiplicity.",
            "reference": "def prime_factors(n):\n    out = []; d = 2\n    while d * d <= n:\n        while n % d == 0: out.append(d); n //= d\n        d += 1 if d == 2 else 2\n    if n > 1: out.append(n)\n    return out\n",
            "tests": "assert prime_factors(12) == [2,2,3]\nassert prime_factors(97) == [97]\nassert prime_factors(360) == [2,2,2,3,3,5]\nassert prime_factors(2) == [2]\n",
        },
        {
            "id": "code_17_roman_to_int",
            "prompt": "Write a Python function `roman_to_int(s: str) -> int` converting a valid Roman numeral string (1 to 3999) into an integer.",
            "reference": "def roman_to_int(s):\n    val = {'I':1,'V':5,'X':10,'L':50,'C':100,'D':500,'M':1000}\n    tot = 0\n    for i, ch in enumerate(s):\n        if i + 1 < len(s) and val[ch] < val[s[i+1]]: tot -= val[ch]\n        else: tot += val[ch]\n    return tot\n",
            "tests": "assert roman_to_int('III') == 3\nassert roman_to_int('LVIII') == 58\nassert roman_to_int('MCMXCIV') == 1994\nassert roman_to_int('CDXLIV') == 444\n",
        },
        {
            "id": "code_18_kth_largest",
            "prompt": "Write a Python function `kth_largest(nums: list[int], k: int) -> int` returning the `k`-th largest element (1-indexed) in `nums`.",
            "reference": "import heapq\ndef kth_largest(nums, k):\n    return heapq.nlargest(k, nums)[-1]\n",
            "tests": "assert kth_largest([3,2,1,5,6,4], 2) == 5\nassert kth_largest([3,2,3,1,2,4,5,5,6], 4) == 4\nassert kth_largest([-1,-5,-2], 1) == -1\n",
        },
        {
            "id": "code_19_longest_palindrome",
            "prompt": "Write a Python function `longest_palindrome_len(s: str) -> int` returning the length of the longest palindromic contiguous substring in `s`.",
            "reference": "def longest_palindrome_len(s):\n    best = 0\n    for i in range(len(s)):\n        for l, r in ((i, i), (i, i+1)):\n            while l >= 0 and r < len(s) and s[l] == s[r]:\n                best = max(best, r - l + 1); l -= 1; r += 1\n    return best\n",
            "tests": "assert longest_palindrome_len('babad') == 3\nassert longest_palindrome_len('cbbd') == 2\nassert longest_palindrome_len('racecarxyz') == 7\nassert longest_palindrome_len('') == 0\n",
        },
        {
            "id": "code_20_min_window_sub",
            "prompt": "Write a Python function `min_window_len(s: str, t: str) -> int` returning the length of the shortest substring of `s` containing all characters of `t` (with multiplicity), or `0` if none exists.",
            "reference": "from collections import Counter\ndef min_window_len(s, t):\n    if not t: return 0\n    need = Counter(t); missing = len(t); lo = 0; best = 10**9\n    for hi, ch in enumerate(s):\n        if need[ch] > 0: missing -= 1\n        need[ch] -= 1\n        while missing == 0:\n            best = min(best, hi - lo + 1)\n            need[s[lo]] += 1\n            if need[s[lo]] > 0: missing += 1\n            lo += 1\n    return 0 if best == 10**9 else best\n",
            "tests": "assert min_window_len('ADOBECODEBANC', 'ABC') == 4\nassert min_window_len('a', 'a') == 1\nassert min_window_len('a', 'aa') == 0\nassert min_window_len('aaflslflsldkalskaaa', 'aaa') == 3\n",
        },
        {
            "id": "code_21_basic_calc",
            "prompt": "Write a Python function `eval_expr(s: str) -> int` evaluating an integer arithmetic expression containing non-negative integers, `+`, `-`, `*`, `/` (truncate toward zero), and spaces (no parentheses).",
            "reference": "def eval_expr(s):\n    st, num, op = [], 0, '+'\n    for i, ch in enumerate(s + '+'):\n        if ch.isdigit(): num = num * 10 + int(ch)\n        elif ch in '+-*/':\n            if op == '+': st.append(num)\n            elif op == '-': st.append(-num)\n            elif op == '*': st.append(st.pop() * num)\n            else: st.append(int(st.pop() / num))\n            op, num = ch, 0\n    return sum(st)\n",
            "tests": "assert eval_expr('3+2*2') == 7\nassert eval_expr(' 3/2 ') == 1\nassert eval_expr(' 3+5 / 2 ') == 5\nassert eval_expr('14-3/2') == 13\nassert eval_expr('100 - 20 * 3 + 7 / 2') == 43\n",
        },
        {
            "id": "code_22_flatten_json_keys",
            "prompt": "Write a Python function `flatten_dict(d: dict, sep: str = '.') -> dict` that recursively flattens nested dicts into dot-separated keys (non-dict values stay unchanged).",
            "reference": "def flatten_dict(d, sep='.'):\n    out = {}\n    def rec(cur, pref):\n        for k, v in cur.items():\n            nk = f'{pref}{sep}{k}' if pref else str(k)\n            if isinstance(v, dict) and v: rec(v, nk)\n            else: out[nk] = v\n    rec(d, '')\n    return out\n",
            "tests": "assert flatten_dict({'a': 1, 'b': {'c': 2, 'd': {'e': 3}}}) == {'a': 1, 'b.c': 2, 'b.d.e': 3}\nassert flatten_dict({'x': {'y': [1, 2]}}, sep='/') == {'x/y': [1, 2]}\nassert flatten_dict({}) == {}\n",
        },
        {
            "id": "code_23_lcs_length",
            "prompt": "Write a Python function `lcs_length(a: str, b: str) -> int` returning the length of the Longest Common Subsequence of `a` and `b`.",
            "reference": "def lcs_length(a, b):\n    dp = [0] * (len(b) + 1)\n    for ca in a:\n        prev = 0\n        for j, cb in enumerate(b, 1):\n            tmp = dp[j]\n            dp[j] = prev + 1 if ca == cb else max(dp[j], dp[j - 1])\n            prev = tmp\n    return dp[-1]\n",
            "tests": "assert lcs_length('abcde', 'ace') == 3\nassert lcs_length('abc', 'abc') == 3\nassert lcs_length('abc', 'def') == 0\nassert lcs_length('aggtab', 'gxtxayb') == 4\n",
        },
        {
            "id": "code_24_max_product_subarray",
            "prompt": "Write a Python function `max_product_subarray(nums: list[int]) -> int` returning the largest product of any non-empty contiguous subarray.",
            "reference": "def max_product_subarray(nums):\n    cur_max = cur_min = best = nums[0]\n    for x in nums[1:]:\n        cands = (x, cur_max * x, cur_min * x)\n        cur_max, cur_min = max(cands), min(cands)\n        best = max(best, cur_max)\n    return best\n",
            "tests": "assert max_product_subarray([2,3,-2,4]) == 6\nassert max_product_subarray([-2,0,-1]) == 0\nassert max_product_subarray([-2,3,-4]) == 24\nassert max_product_subarray([-5]) == -5\n",
        },
        {
            "id": "code_25_daily_temps",
            "prompt": "Write a Python function `days_until_warmer(temps: list[int]) -> list[int]` returning for each day how many days until a strictly warmer temperature (0 if none).",
            "reference": "def days_until_warmer(temps):\n    ans = [0] * len(temps); st = []\n    for i, t in enumerate(temps):\n        while st and temps[st[-1]] < t:\n            j = st.pop(); ans[j] = i - j\n        st.append(i)\n    return ans\n",
            "tests": "assert days_until_warmer([73,74,75,71,69,72,76,73]) == [1,1,4,2,1,1,0,0]\nassert days_until_warmer([30,40,50,60]) == [1,1,1,0]\nassert days_until_warmer([60,50,40]) == [0,0,0]\n",
        },
    ]


def extract_python_code(text: str) -> str:
    """Extract Python code block from markdown response (or raw text fallback)."""
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m[-1].strip()
    return text.strip()


def verify_python_solution(generated_text: str, test_code: str, timeout_sec: float = 2.0) -> bool:
    """Execute generated Python code against hidden unit tests in an isolated subprocess."""
    code = extract_python_code(generated_text)
    if not code:
        return False
    full_script = code + "\n\n" + test_code + "\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", full_script],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        return proc.returncode == 0
    except Exception:
        return False


# =============================================================================
# 3. Strict JSON Tool-Calling Eval Suite (20 Schema-Verified Problems!)
# =============================================================================


TOOL_CATALOG_SYSTEM = """You are a strict function-calling assistant.
Available tools:
1. `search_flights(origin: str, destination: str, date: str, max_stops: int)`
2. `create_invoice(customer_id: str, amount_usd: float, currency: str, due_days: int)`
3. `restart_cluster(cluster: str, region: str, force: bool)`
4. `query_metrics(metric: str, window_min: int, aggregation: str)`
5. `update_ticket(ticket_id: int, status: str, assignee: str)`

Respond ONLY with a single valid JSON object of the exact shape:
{"tool": "<tool_name>", "arguments": { ... }}
Do not include any explanation or markdown outside the JSON object."""


def build_tool_use_bench() -> list[dict[str, Any]]:
    """20 strict JSON tool-calling test items verifying exact tool selection & typed argument extraction."""
    return [
        {"prompt": "Find direct flights (0 stops) from SFO to NRT on 2026-05-12.", "tool": "search_flights", "args": {"origin": "SFO", "destination": "NRT", "date": "2026-05-12", "max_stops": 0}},
        {"prompt": "Look up flights from JFK to LHR on 2026-08-01 allowing up to 1 stop.", "tool": "search_flights", "args": {"origin": "JFK", "destination": "LHR", "date": "2026-08-01", "max_stops": 1}},
        {"prompt": "Search flights from BOS to SEA for 2026-11-20 with at most 2 stops.", "tool": "search_flights", "args": {"origin": "BOS", "destination": "SEA", "date": "2026-11-20", "max_stops": 2}},
        {"prompt": "Find nonstop flights from ORD to MIA on 2026-07-04.", "tool": "search_flights", "args": {"origin": "ORD", "destination": "MIA", "date": "2026-07-04", "max_stops": 0}},
        {"prompt": "Bill customer cust_901 for 1250.50 in USD with payment due in 30 days.", "tool": "create_invoice", "args": {"customer_id": "cust_901", "amount_usd": 1250.5, "currency": "USD", "due_days": 30}},
        {"prompt": "Generate an invoice for cust_442 for 499.0 USD due in 14 days.", "tool": "create_invoice", "args": {"customer_id": "cust_442", "amount_usd": 499.0, "currency": "USD", "due_days": 14}},
        {"prompt": "Create a net-60 invoice for customer cust_778 totaling 8400.25 EUR.", "tool": "create_invoice", "args": {"customer_id": "cust_778", "amount_usd": 8400.25, "currency": "EUR", "due_days": 60}},
        {"prompt": "Invoice cust_105 for 75.0 USD due in 7 days.", "tool": "create_invoice", "args": {"customer_id": "cust_105", "amount_usd": 75.0, "currency": "USD", "due_days": 7}},
        {"prompt": "Gracefully restart cluster inference-a in us-west-2 (do not force).", "tool": "restart_cluster", "args": {"cluster": "inference-a", "region": "us-west-2", "force": False}},
        {"prompt": "Force-restart cluster gpu-pool-4 in eu-central-1 immediately.", "tool": "restart_cluster", "args": {"cluster": "gpu-pool-4", "region": "eu-central-1", "force": True}},
        {"prompt": "Restart cluster cache-02 in ap-northeast-1 without forcing.", "tool": "restart_cluster", "args": {"cluster": "cache-02", "region": "ap-northeast-1", "force": False}},
        {"prompt": "Force restart cluster db-primary in us-east-1.", "tool": "restart_cluster", "args": {"cluster": "db-primary", "region": "us-east-1", "force": True}},
        {"prompt": "Fetch the p99 aggregation of metric latency_ms over the last 15 minutes.", "tool": "query_metrics", "args": {"metric": "latency_ms", "window_min": 15, "aggregation": "p99"}},
        {"prompt": "Get the avg aggregation of cpu_util for the past 60 minutes.", "tool": "query_metrics", "args": {"metric": "cpu_util", "window_min": 60, "aggregation": "avg"}},
        {"prompt": "Query max memory_gb over a 5 minute window.", "tool": "query_metrics", "args": {"metric": "memory_gb", "window_min": 5, "aggregation": "max"}},
        {"prompt": "Compute sum of error_count across the last 120 minutes.", "tool": "query_metrics", "args": {"metric": "error_count", "window_min": 120, "aggregation": "sum"}},
        {"prompt": "Mark ticket 4821 as resolved and assign it to alice.", "tool": "update_ticket", "args": {"ticket_id": 4821, "status": "resolved", "assignee": "alice"}},
        {"prompt": "Set ticket 993 to in_progress assigned to marcus.", "tool": "update_ticket", "args": {"ticket_id": 993, "status": "in_progress", "assignee": "marcus"}},
        {"prompt": "Close ticket 1204 (status closed) and assign to priya.", "tool": "update_ticket", "args": {"ticket_id": 1204, "status": "closed", "assignee": "priya"}},
        {"prompt": "Reopen ticket 7710 with status open assigned to devon.", "tool": "update_ticket", "args": {"ticket_id": 7710, "status": "open", "assignee": "devon"}},
    ]


def verify_tool_call_response(generated_text: str, expected_tool: str, expected_args: dict[str, Any]) -> bool:
    """Parse JSON tool call and verify exact tool name, keys, and typed argument values."""
    txt = generated_text.strip()
    # Strip optional fenced json block
    m = re.findall(r"```(?:json)?\s*\n(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    if m:
        txt = m[-1].strip()
    # Extract outermost JSON object if extra text exists
    l_idx = txt.find("{")
    r_idx = txt.rfind("}")
    if l_idx == -1 or r_idx == -1 or r_idx <= l_idx:
        return False
    try:
        obj = json.loads(txt[l_idx : r_idx + 1])
    except Exception:
        return False
    if not isinstance(obj, dict) or obj.get("tool") != expected_tool:
        return False
    args = obj.get("arguments")
    if not isinstance(args, dict):
        return False
    for k, exp_v in expected_args.items():
        if k not in args:
            return False
        got_v = args[k]
        if isinstance(exp_v, bool):
            if got_v is not exp_v:
                return False
        elif isinstance(exp_v, float):
            try:
                if abs(float(got_v) - exp_v) > 1e-3:
                    return False
            except Exception:
                return False
        elif isinstance(exp_v, int):
            if isinstance(got_v, bool) or int(got_v) != exp_v:
                return False
        else:
            if str(got_v).strip().lower() != str(exp_v).strip().lower():
                return False
    return True
