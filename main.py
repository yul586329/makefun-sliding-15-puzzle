#!/usr/bin/env python3
"""
15-puzzle optimal solver.

Input (stdin): 16 integers, row-major, 0 = blank.
    Example (solved): 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 0
Output (stdout): only the optimal number of moves, as a single
    integer (0 if already solved, -1 if unsolvable).

Algorithm: IDA* (iterative-deepening A*) with the admissible
heuristic  h = Manhattan distance + 2 * linear conflicts.
IDA* keeps memory O(depth) while still guaranteeing an optimal
(shortest) solution because h never overestimates.

Final-version notes:
  * Linear conflicts are counted per row/column as
    (tiles in line) - (longest already-ordered subsequence):
    that many tiles must leave the line and come back, costing
    >= 2 extra moves each. Counting conflicting *pairs* instead
    can overestimate when one tile conflicts with several others,
    which would break optimality, so the LIS form is used.
  * Manhattan distance is updated incrementally per move (only
    the moved tile changes), and children are tried in order of
    increasing h, which finds good bounds earlier and prunes hard.
"""
import sys

GOAL = list(range(1, 16)) + [0]

# MANHATTAN[tile][pos] = grid distance from pos to tile's goal cell.
MANHATTAN = [[0] * 16 for _ in range(16)]
for _tile in range(1, 16):
    _gr, _gc = divmod(_tile - 1, 4)
    for _pos in range(16):
        _r, _c = divmod(_pos, 4)
        MANHATTAN[_tile][_pos] = abs(_r - _gr) + abs(_c - _gc)

# Neighbour cells for every blank position.
NEIGHBORS = []
for _pos in range(16):
    _r, _c = divmod(_pos, 4)
    _ns = []
    if _r > 0:
        _ns.append(_pos - 4)
    if _r < 3:
        _ns.append(_pos + 4)
    if _c > 0:
        _ns.append(_pos - 1)
    if _c < 3:
        _ns.append(_pos + 1)
    NEIGHBORS.append(_ns)


def solvable(board):
    """Parity test: inversions + blank row from bottom must be odd."""
    tiles = [t for t in board if t != 0]
    inv = 0
    for i in range(len(tiles)):
        ti = tiles[i]
        for j in range(i + 1, len(tiles)):
            if tiles[j] < ti:
                inv += 1
    blank_row_from_bottom = 4 - (board.index(0) // 4)
    return (inv + blank_row_from_bottom) % 2 == 1


def _lis_length(seq):
    """Length of the longest strictly increasing subsequence (n <= 4)."""
    best = 0
    tails = []
    for x in seq:
        lo, hi = 0, len(tails)
        while lo < hi:
            mid = (lo + hi) // 2
            if tails[mid] < x:
                lo = mid + 1
            else:
                hi = mid
        if lo == len(tails):
            tails.append(x)
        else:
            tails[lo] = x
        if lo + 1 > best:
            best = lo + 1
    return best


def linear_conflicts(board):
    """2 * (tiles that must leave their goal row/column and return)."""
    extra = 0
    for r in range(4):
        seq = []
        base = r * 4
        for c in range(4):
            t = board[base + c]
            if t and (t - 1) // 4 == r:
                seq.append((t - 1) % 4)
        if len(seq) > 1:
            extra += 2 * (len(seq) - _lis_length(seq))
    for c in range(4):
        seq = []
        for r in range(4):
            t = board[r * 4 + c]
            if t and (t - 1) % 4 == c:
                seq.append((t - 1) // 4)
        if len(seq) > 1:
            extra += 2 * (len(seq) - _lis_length(seq))
    return extra


def manhattan(board):
    return sum(MANHATTAN[t][pos] for pos, t in enumerate(board) if t)


def heuristic(board):
    return manhattan(board) + linear_conflicts(board)


def solve(board):
    """Return optimal list of moved tiles, or None if unsolvable."""
    board = list(board)
    if board == GOAL:
        return []
    if not solvable(board):
        return None
    blank = board.index(0)
    path = []          # tiles moved so far
    start_manhattan = manhattan(board)
    start_h = start_manhattan + linear_conflicts(board)
    bound = start_h

    sys.setrecursionlimit(10000)

    def dfs(g, bound, blank, prev_blank, manh, h):
        f = g + h
        if f > bound:
            return f
        if h == 0:
            return -1  # found
        # Generate children with their exact h, best first.
        children = []
        for nb in NEIGHBORS[blank]:
            if nb == prev_blank:
                continue
            tile = board[nb]
            child_manh = manh + MANHATTAN[tile][blank] - MANHATTAN[tile][nb]
            board[blank], board[nb] = tile, 0
            child_h = child_manh + linear_conflicts(board)
            board[blank], board[nb] = 0, tile
            children.append((child_h, nb, tile, child_manh))
        children.sort()
        next_bound = None
        for child_h, nb, tile, child_manh in children:
            board[blank], board[nb] = tile, 0
            path.append(tile)
            t = dfs(g + 1, bound, nb, blank, child_manh, child_h)
            if t == -1:
                return -1
            if next_bound is None or t < next_bound:
                next_bound = t
            path.pop()
            board[blank], board[nb] = 0, tile
        return next_bound if next_bound is not None else bound + 2

    while True:
        t = dfs(0, bound, blank, -1, start_manhattan, start_h)
        if t == -1:
            return list(path)
        bound = t


def solve_board(board):
    """Optimal number of moves for a flat row-major board list.

    Returns 0 for the solved board, -1 for an unsolvable board
    and -1 for anything illegal (not a list/tuple of the 16
    integers 0..15, each exactly once). NEIGHBORS and
    heuristic(board) above are the other exported helpers.
    """
    if isinstance(board, (str, bytes)) or not isinstance(board, (list, tuple)):
        return -1
    board = list(board)
    if len(board) != 16:
        return -1
    # type(...) is int also rejects bool (a subclass of int).
    if any(type(tile) is not int for tile in board):
        return -1
    if sorted(board) != list(range(16)):
        return -1
    result = solve(board)
    return -1 if result is None else len(result)


def main():
    data = sys.stdin.read().strip().split()
    if len(data) < 16:
        return
    board = [int(x) for x in data[:16]]
    result = solve(board)
    print(-1 if result is None else len(result))


if __name__ == "__main__":
    main()
