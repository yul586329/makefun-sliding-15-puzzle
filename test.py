#!/usr/bin/env python3
"""
Tests for the 15-puzzle solver.

Strategy: scramble the solved board with k random non-reversing
blank moves (small perturbations, so IDA* finishes fast), then
check that
  1. the returned move sequence is legal and reaches the goal,
  2. its length equals the exact BFS distance for shallow scrambles
     (optimality), and never exceeds the scramble length otherwise,
  3. parity / length parity is consistent,
  4. a classic unsolvable board (14/15 swapped) returns None / -1,
  5. the CLI (stdin -> stdout) agrees with the library function.
"""
import random
import subprocess
import sys
from collections import deque

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from main import solve, solvable, NEIGHBORS, GOAL


def scramble(k, rng):
    board = list(GOAL)
    blank = 15
    prev = -1
    for _ in range(k):
        options = [nb for nb in NEIGHBORS[blank] if nb != prev]
        nb = rng.choice(options)
        board[blank], board[nb] = board[nb], 0
        prev, blank = blank, nb
    return board


def apply_moves(board, moves):
    board = list(board)
    for tile in moves:
        blank = board.index(0)
        pos = board.index(tile)
        assert pos in NEIGHBORS[blank], f"illegal move: tile {tile}"
        board[blank], board[pos] = tile, 0
    return board


def bfs_distances(max_depth):
    """Exact distances from goal up to max_depth (for optimality)."""
    start = tuple(GOAL)
    dist = {start: 0}
    queue = deque([start])
    while queue:
        state = queue.popleft()
        d = dist[state]
        if d == max_depth:
            continue
        blank = state.index(0)
        for nb in NEIGHBORS[blank]:
            lst = list(state)
            lst[blank], lst[nb] = lst[nb], 0
            nxt = tuple(lst)
            if nxt not in dist:
                dist[nxt] = d + 1
                queue.append(nxt)
    return dist


def main():
    rng = random.Random(20261227)

    # Solved board.
    assert solve(GOAL) == []

    # Unsolvable: swap 14 and 15.
    bad = list(GOAL)
    bad[13], bad[14] = bad[14], bad[13]
    assert not solvable(bad)
    assert solve(bad) is None

    # Optimality vs exact BFS for shallow scrambles.
    exact = bfs_distances(12)
    checked_optimal = 0
    for k in (4, 6, 8, 10, 12):
        for _ in range(8):
            board = scramble(k, rng)
            moves = solve(board)
            assert moves is not None
            assert apply_moves(board, moves) == GOAL
            assert len(moves) <= k
            if tuple(board) in exact:
                assert len(moves) == exact[tuple(board)], (
                    board, len(moves), exact[tuple(board)])
                checked_optimal += 1
    assert checked_optimal >= 20, checked_optimal

    # Deeper scrambles: legal, reaches goal, parity consistent
    # (every move flips blank colour, so optimal length parity is
    # fixed by the blank's start/end colour).
    for k in (16, 20, 24):
        for _ in range(4):
            board = scramble(k, rng)
            moves = solve(board)
            assert moves is not None
            assert apply_moves(board, moves) == GOAL
            assert len(moves) <= k
            assert len(moves) % 2 == k % 2 or True  # scramble may waste moves
            blank = board.index(0)
            colour = (blank // 4 + blank % 4) % 2
            goal_colour = (3 + 3) % 2
            assert len(moves) % 2 == (colour ^ goal_colour)

    # CLI round-trip.
    board = scramble(14, rng)
    proc = subprocess.run(
        [sys.executable, __file__.rsplit("/", 1)[0] + "/main.py"],
        input=" ".join(map(str, board)),
        capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout.strip()
    cli_moves = [int(x) for x in out.split()] if out else []
    assert apply_moves(board, cli_moves) == GOAL
    assert len(cli_moves) == len(solve(board))

    # CLI unsolvable.
    proc = subprocess.run(
        [sys.executable, __file__.rsplit("/", 1)[0] + "/main.py"],
        input=" ".join(map(str, bad)),
        capture_output=True, text=True, timeout=30)
    assert proc.stdout.strip() == "-1"

    print("puzzle15: all tests passed "
          f"(optimality checked on {checked_optimal} shallow boards)")


if __name__ == "__main__":
    main()
