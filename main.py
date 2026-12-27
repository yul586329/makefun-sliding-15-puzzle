#!/usr/bin/env python3
"""Optimal 15-puzzle solver.

Input (stdin): 16 whitespace-separated integers, row-major 4x4 board,
0 = blank, goal is 1 2 ... 15 0.
Output: minimum number of tile slides, or -1 if unsolvable.

Method: IDA* (iterative-deepening A*, O(depth) memory) with the
Manhattan-distance + linear-conflict heuristic (admissible, so the
first solution found is optimal).  Both heuristic parts are maintained
incrementally: a move only changes the moved tile's Manhattan term and
the linear conflicts of the (at most) two rows / two columns it touches,
so each node costs O(1) small line scans instead of a full board scan.
A transposition table per iteration prunes states revisited at a
greater-or-equal depth.  For deep boards (h >= 26) an additive disjoint
pattern database over the four goal quadrants {1,2,5,6} {3,4,7,8}
{9,10,13,14} {11,12,15} is built by BFS (each table = exact minimum
moves of that group's tiles, other tiles free; groups are disjoint so
the values add admissibly) and the heuristic becomes
max(Manhattan + linear conflict, PDB sum).  The PDB sum is maintained
incrementally: a move changes exactly one group's table index.
"""

import sys

# Neighbours of each cell (cells a tile can slide from into the blank).
NEIGHBORS = []
for _i in range(16):
    _r, _c = divmod(_i, 4)
    _ns = []
    if _r > 0:
        _ns.append(_i - 4)
    if _r < 3:
        _ns.append(_i + 4)
    if _c > 0:
        _ns.append(_i - 1)
    if _c < 3:
        _ns.append(_i + 1)
    NEIGHBORS.append(tuple(_ns))

# MD[tile][cell] = Manhattan distance of tile (1..15) at cell from home.
MD = [[0] * 16 for _ in range(16)]
for _t in range(1, 16):
    _gr, _gc = divmod(_t - 1, 4)
    for _i in range(16):
        _r, _c = divmod(_i, 4)
        MD[_t][_i] = abs(_r - _gr) + abs(_c - _gc)

# Goal row / column of each tile.
GOAL_ROW = [0] + [(t - 1) // 4 for t in range(1, 16)]
GOAL_COL = [0] + [(t - 1) % 4 for t in range(1, 16)]


def _row_conflicts(board, r):
    """Linear conflicts in row r: pairs of tiles in their goal row whose
    goal columns are inverted.  Each conflict forces >= 2 extra moves."""
    base = r * 4
    cols = []
    for c in range(4):
        t = board[base + c]
        if t and GOAL_ROW[t] == r:
            cols.append(GOAL_COL[t])
    conf = 0
    for i in range(len(cols)):
        ci = cols[i]
        for j in range(i + 1, len(cols)):
            if ci > cols[j]:
                conf += 1
    return conf


def _col_conflicts(board, c):
    rows = []
    for r in range(4):
        t = board[r * 4 + c]
        if t and GOAL_COL[t] == c:
            rows.append(GOAL_ROW[t])
    conf = 0
    for i in range(len(rows)):
        ri = rows[i]
        for j in range(i + 1, len(rows)):
            if ri > rows[j]:
                conf += 1
    return conf


def heuristic(board):
    """Manhattan + 2 * linear conflicts (full computation)."""
    md = 0
    for i, t in enumerate(board):
        if t:
            md += MD[t][i]
    conf = 0
    for r in range(4):
        conf += _row_conflicts(board, r)
    for c in range(4):
        conf += _col_conflicts(board, c)
    return md + 2 * conf


def solvable(board):
    inv = 0
    tiles = [t for t in board if t]
    for i in range(len(tiles)):
        ti = tiles[i]
        for j in range(i + 1, len(tiles)):
            if ti > tiles[j]:
                inv += 1
    blank_row_from_bottom = 4 - (board.index(0) // 4)
    return (inv + blank_row_from_bottom) % 2 == 1


PDB_GROUPS = ((1, 2, 5, 6), (3, 4, 7, 8), (9, 10, 13, 14), (11, 12, 15))
_TILE_GROUP = [0] * 16      # tile -> group index
_TILE_WEIGHT = [0] * 16     # tile -> place value in its group index
for _gi, _g in enumerate(PDB_GROUPS):
    for _j, _t in enumerate(_g):
        _TILE_GROUP[_t] = _gi
        _TILE_WEIGHT[_t] = 16 ** (len(_g) - 1 - _j)


def _build_pdb(group):
    """BFS table: index = base-16 positions of the group's tiles,
    value = min moves of those tiles to reach home (others free)."""
    from collections import deque
    k = len(group)
    table = bytearray(b"\xff" * (16 ** k))
    goal = tuple(t - 1 for t in group)
    idx = 0
    for pos in goal:
        idx = idx * 16 + pos
    table[idx] = 0
    dq = deque([(idx, goal)])
    weights = [16 ** (k - 1 - j) for j in range(k)]
    while dq:
        idx, pos = dq.popleft()
        d = table[idx] + 1
        occ = set(pos)
        for j, cell in enumerate(pos):
            w = weights[j]
            for nb in NEIGHBORS[cell]:
                if nb in occ:
                    continue
                nidx = idx + (nb - cell) * w
                if table[nidx] == 255:
                    table[nidx] = d
                    npos = list(pos)
                    npos[j] = nb
                    dq.append((nidx, tuple(npos)))
    return table


def solve_board(board):
    """Return optimal number of slides, or -1 if unsolvable."""
    board = list(board)
    if len(board) != 16 or sorted(board) != list(range(16)):
        return -1
    if not solvable(board):
        return -1
    blank = board.index(0)
    md = sum(MD[t][i] for i, t in enumerate(board) if t)
    row_conf = [_row_conflicts(board, r) for r in range(4)]
    col_conf = [_col_conflicts(board, c) for c in range(4)]
    h0 = md + 2 * (sum(row_conf) + sum(col_conf))
    if h0 == 0:
        return 0
    # Additive PDB for deep boards only (build cost ~0.35 s).
    pdb_tables = None
    pdb_idx = [0, 0, 0, 0]
    pdb_sum0 = 0
    if h0 >= 26:
        pdb_tables = [_build_pdb(g) for g in PDB_GROUPS]
        pos_of = [0] * 16
        for i, t in enumerate(board):
            pos_of[t] = i
        for gi, g in enumerate(PDB_GROUPS):
            idx = 0
            for t in g:
                idx = idx * 16 + pos_of[t]
            pdb_idx[gi] = idx
            pdb_sum0 += pdb_tables[gi][idx]
        if pdb_sum0 > h0:
            h0 = pdb_sum0

    # Encode board in 64 bits for the transposition table, maintained
    # incrementally (swap blank nibble with tile nibble).
    code = 0
    for i, t in enumerate(board):
        code |= t << (4 * i)

    bound = h0
    INF = float("inf")
    found = [-1]  # depth at which goal was reached (h is admissible
    # but not consistent, so the found depth -- not the bound -- is
    # the optimum)

    # Recursive DFS; state mutated in place and restored on backtrack.
    # Returns -1 when the goal is found within bound, else the smallest
    # f that exceeded the bound (next iteration's bound).
    def dfs(blank, prev_blank, g, md, conf, code, tt, pdb_sum):
        h = md + 2 * conf
        if pdb_sum > h:
            h = pdb_sum
        f = g + h
        if f > bound:
            return f
        if h == 0:
            found[0] = g
            return -1
        seen = tt.get(code)
        if seen is not None and seen <= g:
            return INF
        tt[code] = g
        best = INF
        br, bc = divmod(blank, 4)
        for nb in NEIGHBORS[blank]:
            if nb == prev_blank:
                continue
            tile = board[nb]
            nr, nc = divmod(nb, 4)
            # --- apply move: tile nb -> blank -------------------------
            # Affected lines: rows br,nr and cols bc,nc (some coincide).
            old_conf_lines = row_conf[br] + col_conf[bc]
            if nr != br:
                old_conf_lines += row_conf[nr]
            if nc != bc:
                old_conf_lines += col_conf[nc]
            board[blank] = tile
            board[nb] = 0
            saved = (row_conf[br], row_conf[nr], col_conf[bc], col_conf[nc])
            row_conf[br] = _row_conflicts(board, br)
            col_conf[bc] = _col_conflicts(board, bc)
            if nr != br:
                row_conf[nr] = _row_conflicts(board, nr)
            if nc != bc:
                col_conf[nc] = _col_conflicts(board, nc)
            new_conf_lines = row_conf[br] + col_conf[bc]
            if nr != br:
                new_conf_lines += row_conf[nr]
            if nc != bc:
                new_conf_lines += col_conf[nc]
            new_md = md + MD[tile][blank] - MD[tile][nb]
            new_conf = conf + (new_conf_lines - old_conf_lines)
            new_code = code ^ (tile << (4 * blank)) ^ (tile << (4 * nb))
            if pdb_tables is not None:
                gi = _TILE_GROUP[tile]
                old_idx = pdb_idx[gi]
                new_idx = old_idx + (blank - nb) * _TILE_WEIGHT[tile]
                pdb_idx[gi] = new_idx
                new_pdb = pdb_sum + pdb_tables[gi][new_idx] \
                    - pdb_tables[gi][old_idx]
            else:
                gi = -1
                old_idx = 0
                new_pdb = 0
            t = dfs(nb, blank, g + 1, new_md, new_conf, new_code, tt,
                    new_pdb)
            if gi >= 0:
                pdb_idx[gi] = old_idx
            # --- undo --------------------------------------------------
            board[blank] = 0
            board[nb] = tile
            row_conf[br], row_conf[nr], col_conf[bc], col_conf[nc] = saved
            if t == -1:
                return -1
            if t < best:
                best = t
        return best

    while True:
        tt = {}
        t = dfs(blank, -1, 0, md, sum(row_conf) + sum(col_conf), code, tt,
                pdb_sum0)
        if t == -1:
            return found[0]
        if t == INF:
            return -1
        bound = t


def solve() -> None:
    data = list(map(int, sys.stdin.buffer.read().split()))
    if len(data) < 16:
        return
    print(solve_board(data[:16]))


if __name__ == "__main__":
    solve()
