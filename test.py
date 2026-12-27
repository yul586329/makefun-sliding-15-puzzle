#!/usr/bin/env python3
"""Tests for main.py: BFS cross-check on shallow boards, the given
sample, and deep-scramble performance.  Run: python3 test.py"""
import random
import subprocess
import sys
import time
from collections import deque

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from main import solve_board, NEIGHBORS, heuristic

GOAL = tuple(list(range(1, 16)) + [0])


def bfs_distances(max_depth):
    dist = {GOAL: 0}
    dq = deque([GOAL])
    while dq:
        state = dq.popleft()
        d = dist[state]
        if d == max_depth:
            continue
        blank = state.index(0)
        lst = list(state)
        for nb in NEIGHBORS[blank]:
            lst[blank], lst[nb] = lst[nb], lst[blank]
            ns = tuple(lst)
            if ns not in dist:
                dist[ns] = d + 1
                dq.append(ns)
            lst[blank], lst[nb] = lst[nb], lst[blank]
    return dist


def scramble(steps, seed):
    r = random.Random(seed)
    b = list(GOAL)
    blank, prev = 15, -1
    for _ in range(steps):
        nb = r.choice([n for n in NEIGHBORS[blank] if n != prev])
        b[blank], b[nb] = b[nb], b[blank]
        prev, blank = blank, nb
    return b


def main():
    # solved / sample / unsolvable
    assert solve_board(list(GOAL)) == 0
    sample = [2, 3, 7, 4, 1, 5, 0, 8, 9, 6, 10, 12, 13, 14, 11, 15]
    assert solve_board(sample) == 9, solve_board(sample)
    assert solve_board([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
                        13, 15, 14, 0]) == -1
    assert solve_board([1, 2, 3]) == -1
    print("solved/sample(=9)/unsolvable ok")

    # stdin format
    here = __file__.rsplit("/", 1)[0]
    r = subprocess.run([sys.executable, here + "/main.py"],
                       input="2 3 7 4\n1 5 0 8\n9 6 10 12\n13 14 11 15\n",
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and r.stdout.strip() == "9", (r.stdout, r.stderr)
    print("stdin format ok")

    # BFS cross-check: every board within depth 10, plus heuristic
    # admissibility (h <= true distance) on all of them.
    dist = bfs_distances(10)
    for state, d in dist.items():
        assert heuristic(list(state)) <= d, (state, d)
    rng = random.Random(42)
    states = list(dist.items())
    rng.shuffle(states)
    for state, d in states[:400]:
        got = solve_board(list(state))
        assert got == d, (state, got, d)
    print(f"BFS cross-check ok ({len(dist)} boards depth<=10, "
          f"400 solved exactly, heuristic admissible on all)")

    # random shallow scrambles vs BFS depth-14 map (sampled)
    dist14 = bfs_distances(14)
    checked = 0
    for seed in range(300):
        b = scramble(rng.randint(4, 14), seed * 31 + 7)
        if tuple(b) in dist14:
            assert solve_board(b) == dist14[tuple(b)], b
            checked += 1
    print(f"random shallow vs BFS ok ({checked} boards)")

    # deep scrambles: performance + sanity (opt <= scramble steps,
    # opt >= heuristic, same parity as scramble length)
    for steps in (40, 50, 60, 80):
        times, opts = [], []
        for seed in range(10):
            b = scramble(steps, seed * 17 + steps)
            t0 = time.perf_counter()
            ans = solve_board(b)
            times.append(time.perf_counter() - t0)
            opts.append(ans)
            assert heuristic(b) <= ans <= steps
            assert (steps - ans) % 2 == 0
        print(f"scramble {steps:3d} steps: opt {min(opts)}..{max(opts)}  "
              f"avg {sum(times)/len(times):.2f}s  max {max(times):.2f}s")
    print("ALL OK")


if __name__ == "__main__":
    main()
