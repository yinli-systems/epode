# EpodeCode very hard 076-100 (2026-12-05). Original problems (classic ideas or real-world tasks with their own specification);
# format: see build_codegen.py. Prompts and solutions are raw strings (backslashes kept as written).
P = []

P.append(dict(id="vhard_076", entry="nonogram_solve", prompt=r'''from typing import List


def nonogram_solve(rows: List[List[int]], cols: List[List[int]]) -> List[str]:
    """Solve a nonogram of at most 10 x 10 cells with exactly one solution. rows[i] lists, left to right, the lengths of
    the runs of filled cells in row i (separated by at least one empty cell); cols[j] does the same for column j, top to
    bottom; an empty list means the line has no filled cell. Return the grid as strings of '#' (filled) and '.'.
    >>> nonogram_solve([[1], [3], [1]], [[1], [3], [1]])
    ['.#.', '###', '.#.']
    """
''', solution=r'''    def patterns(clue, n):
        res = []
        def place(i, cur):
            if i == len(clue):
                res.append(tuple(cur + [0] * (n - len(cur))))
                return
            rest = sum(clue[i + 1:]) + len(clue) - i - 1
            for start in range(len(cur), n - rest - clue[i] + 1):
                nxt = cur + [0] * (start - len(cur)) + [1] * clue[i]
                if i < len(clue) - 1:
                    nxt = nxt + [0]
                place(i + 1, nxt)
        place(0, [])
        return res
    R, C = len(rows), len(cols)
    RP = [patterns(rows[r], C) for r in range(R)]; CP = [patterns(cols[c], R) for c in range(C)]
    sol = []
    def bt(r, cps):
        if r == R:
            return True
        for p in RP[r]:
            new = []
            for c in range(C):
                f = [q for q in cps[c] if q[r] == p[c]]
                if not f:
                    break
                new.append(f)
            else:
                sol.append(p)
                if bt(r + 1, new):
                    return True
                sol.pop()
        return False
    bt(0, CP)
    return ["".join("#" if x else "." for x in p) for p in sol]
''', tests=["([[1], [3], [1]], [[1], [3], [1]])", "([[1]], [[1]])", "([[]], [[]])", "([[2], [1]], [[2], [1]])", "([[1, 1], [], [1, 1]], [[1, 1], [], [1, 1]])",
            "([[2, 2], [7], [7], [5], [3], [1]], [[2], [4], [5], [5], [5], [4], [2]])", "([[1], [3], [5], [7], [3], [3], [3]], [[1], [2], [6], [7], [6], [2], [1], []])",
            "([[1], [3], [5], [7], [9], [1, 1], [1, 3, 1], [1, 1, 1, 1], [3, 3]], [[1], [6], [3, 1], [4, 3], [5, 1], [4, 3], [3, 1], [6], [1]])",
            "([[4], [1, 1], [1, 1, 1, 1], [1, 1], [1, 1, 1, 1], [1, 2, 1], [1, 1], [4]], [[4], [1, 1], [1, 1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1, 1], [1, 1], [4]])",
            "([[1], [2], [3], [4], [5], [1], [10], [8], [6], [4]], [[1], [2], [3], [4], [10], [4, 4], [3, 4], [2, 3], [1, 2], [1]])"],
time_mult=3,
mutants=[("                if i < len(clue) - 1:\n                    nxt = nxt + [0]\n", ""), ("f = [q for q in cps[c] if q[r] == p[c]]", "f = [q for q in cps[c] if q[r] == p[c] or r > 0]"),
         ("for start in range(len(cur), n - rest - clue[i] + 1):", "for start in range(len(cur), n - rest - clue[i]):")]))

P.append(dict(id="vhard_077", entry="chess_status", prompt=r'''from typing import List


def chess_status(board: List[str], side: str) -> str:
    """board is 8 strings for ranks 8 down to 1, each 8 characters for files a to h: White pieces K Q R B N, Black pieces
    k q r b n, '.' empty (no pawns; each side has one king; no castling). side ('w' or 'b') is to move. Pieces move as in
    chess: the king one square in any direction, the knight in an L, rooks along ranks and files, bishops along
    diagonals and the queen both, sliding pieces stopping at the first occupied square (capturing it if it is an
    enemy). A move is legal if afterwards the mover's king is not attacked. Return "checkmate" if the side to move is in
    check with no legal move, "stalemate" if it is not in check and has no legal move, "check" if it is in check but has
    a legal move, and "normal" otherwise.
    >>> chess_status(["R......k", "........", "......K.", "........", "........", "........", "........", "........"], "b")
    'checkmate'
    >>> chess_status(["k.......", "..Q.....", "........", "........", "........", "........", "........", "..K....."], "b")
    'stalemate'
    """
''', solution=r'''    g = [list(row) for row in board]
    KN = [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)]
    KG = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]
    ORTH = [(1, 0), (-1, 0), (0, 1), (0, -1)]; DIAG = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    def own(p, s):
        return p != "." and (p.isupper() if s == "w" else p.islower())
    def attacked(r, c, by):
        for dr, dc in KN:
            rr, cc = r + dr, c + dc
            if 0 <= rr < 8 and 0 <= cc < 8 and own(g[rr][cc], by) and g[rr][cc].lower() == "n":
                return True
        for dr, dc in KG:
            rr, cc = r + dr, c + dc
            if 0 <= rr < 8 and 0 <= cc < 8 and own(g[rr][cc], by) and g[rr][cc].lower() == "k":
                return True
        for dirs, kinds in ((ORTH, "rq"), (DIAG, "bq")):
            for dr, dc in dirs:
                rr, cc = r + dr, c + dc
                while 0 <= rr < 8 and 0 <= cc < 8:
                    p = g[rr][cc]
                    if p != ".":
                        if own(p, by) and p.lower() in kinds:
                            return True
                        break
                    rr += dr; cc += dc
        return False
    enemy = "b" if side == "w" else "w"
    def king_pos():
        for r in range(8):
            for c in range(8):
                if own(g[r][c], side) and g[r][c].lower() == "k":
                    return r, c
    def moves():
        for r in range(8):
            for c in range(8):
                p = g[r][c]
                if not own(p, side):
                    continue
                k = p.lower()
                if k in "kn":
                    for dr, dc in (KG if k == "k" else KN):
                        rr, cc = r + dr, c + dc
                        if 0 <= rr < 8 and 0 <= cc < 8 and not own(g[rr][cc], side):
                            yield r, c, rr, cc
                else:
                    dirs = ORTH if k == "r" else DIAG if k == "b" else ORTH + DIAG
                    for dr, dc in dirs:
                        rr, cc = r + dr, c + dc
                        while 0 <= rr < 8 and 0 <= cc < 8:
                            if own(g[rr][cc], side):
                                break
                            yield r, c, rr, cc
                            if g[rr][cc] != ".":
                                break
                            rr += dr; cc += dc
    in_check = attacked(*king_pos(), enemy)
    has_move = False
    for r, c, rr, cc in list(moves()):
        saved = g[rr][cc]; g[rr][cc] = g[r][c]; g[r][c] = "."
        ok = not attacked(*king_pos(), enemy)
        g[r][c] = g[rr][cc]; g[rr][cc] = saved
        if ok:
            has_move = True
            break
    if in_check:
        return "check" if has_move else "checkmate"
    return "normal" if has_move else "stalemate"
''', tests=["(['R......k', '........', '......K.', '........', '........', '........', '........', '........'], 'b')",
            "(['k.......', '..Q.....', '........', '........', '........', '........', '........', '..K.....'], 'b')",
            "(['k.......', '........', '........', '........', '........', '........', '........', '.......K'], 'w')",
            "(['R......k', '........', '......K.', '........', '........', '........', '........', '.r......'], 'b')",
            "(['R......k', '......n.', '......K.', '........', '........', '........', '........', '........'], 'b')",
            "(['.......k', '......Q.', '......K.', '........', '........', '........', '........', '........'], 'b')",
            "(['.......k', '......Q.', '........', '........', '........', '........', '........', 'K.......'], 'b')",
            "(['....k...', '........', '....K...', '........', '........', '........', '........', 'R......R'], 'b')",
            "(['....r...', '........', '........', '........', '........', '........', '...q....', '....K..k'], 'w')",
            "(['k.......', 'B.......', 'KN......', '........', '........', '........', '........', '........'], 'b')",
            "(['k.......', '..N.....', '.K......', '........', '........', '........', '........', '........'], 'b')",
            "(['.k......', '........', '.K......', '........', '........', '........', '........', '.......Q'], 'w')",
            "(['k.......', '.R......', '.K......', '........', '........', '........', '........', '........'], 'b')",
            "(['K.......', '..q.....', '.k......', '........', '........', '........', '........', '........'], 'w')", "(['R......k', '........', '......K.', '........', 'N.......', '........', '........', 'r.......'], 'b')"],
mutants=[("            if 0 <= rr < 8 and 0 <= cc < 8 and own(g[rr][cc], by) and g[rr][cc].lower() == \"k\":\n                return True\n", "            pass\n"),
         ("                            yield r, c, rr, cc\n                            if g[rr][cc] != \".\":\n                                break", "                            yield r, c, rr, cc"),
         ("    if in_check:\n        return \"check\" if has_move else \"checkmate\"", "    if in_check:\n        return \"checkmate\""),
         ("KN = [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)]", "KN = [(1, 2), (2, 1), (-1, 2), (-2, 1)]")]))

P.append(dict(id="vhard_078", entry="earliest_arrival", prompt=r'''from typing import List, Tuple


def earliest_arrival(connections: List[Tuple[str, str, int, int, str]], start: str, target: str, t0: int, transfer: int) -> int:
    """Timetable connections are (from_stop, to_stop, dep_time, arr_time, trip) with arr_time > dep_time; the connections
    of one trip form a chain made by one vehicle (each departs from the stop where the previous one arrived, no earlier). You are at start at time t0 and may board any connection
    leaving start at or after t0. Staying on the same trip needs no extra time; boarding a connection of a different
    trip at a stop you reached by vehicle requires arriving at least `transfer` minutes before its departure. Return
    the earliest time you can be at target (t0 if start == target), or -1.
    >>> conns = [("A", "B", 10, 20, "t1"), ("B", "C", 20, 30, "t1"), ("B", "C", 22, 25, "t2"), ("A", "C", 5, 40, "t3")]
    >>> earliest_arrival(conns, "A", "C", 0, 2)
    25
    >>> earliest_arrival(conns, "A", "C", 0, 5)
    30
    """
''', solution=r'''    if start == target:
        return t0
    INF = float("inf"); ready = {start: t0}; arrival = {}; on_trip = set()
    for u, v, dep, arr, trip in sorted(connections, key=lambda c: (c[2], c[3])):
        if trip in on_trip or ready.get(u, INF) <= dep:
            on_trip.add(trip)
            if arr < arrival.get(v, INF):
                arrival[v] = arr
            if arr + transfer < ready.get(v, INF):
                ready[v] = arr + transfer
    return arrival.get(target, -1)
''', tests=["([('A', 'B', 10, 20, 't1'), ('B', 'C', 20, 30, 't1'), ('B', 'C', 22, 25, 't2'), ('A', 'C', 5, 40, 't3')], 'A', 'C', 0, 3)",
            "([('A', 'B', 10, 20, 't1'), ('B', 'C', 20, 30, 't1'), ('B', 'C', 22, 25, 't2'), ('A', 'C', 5, 40, 't3')], 'A', 'C', 0, 5)",
            "([('A', 'B', 10, 20, 't1'), ('B', 'C', 20, 30, 't1'), ('B', 'C', 22, 25, 't2'), ('A', 'C', 5, 40, 't3')], 'A', 'C', 6, 5)",
            "([('A', 'B', 10, 20, 't1'), ('B', 'C', 20, 30, 't1'), ('B', 'C', 22, 25, 't2'), ('A', 'C', 5, 40, 't3')], 'A', 'C', 11, 0)",
            "([], 'X', 'X', 7, 2)", "([('A', 'B', 1, 2, 'x')], 'B', 'A', 0, 0)", "([('A', 'B', 1, 5, 'x'), ('B', 'C', 5, 9, 'y'), ('B', 'C', 6, 12, 'z')], 'A', 'C', 0, 0)",
            "([('A', 'B', 1, 5, 'x'), ('B', 'C', 5, 9, 'y'), ('B', 'C', 6, 12, 'z')], 'A', 'C', 0, 1)",
            "([('S', 'M', 0, 10, 'a'), ('M', 'N', 10, 20, 'a'), ('N', 'T', 20, 30, 'a'), ('M', 'T', 12, 25, 'b'), ('S', 'N', 2, 15, 'c'), ('N', 'T', 16, 28, 'd')], 'S', 'T', 0, 2)",
            "([('S', 'M', 0, 10, 'a'), ('M', 'N', 10, 20, 'a'), ('N', 'T', 20, 30, 'a'), ('M', 'T', 12, 25, 'b'), ('S', 'N', 2, 15, 'c'), ('N', 'T', 16, 28, 'd')], 'S', 'T', 1, 2)"],
mutants=[("if trip in on_trip or ready.get(u, INF) <= dep:", "if ready.get(u, INF) <= dep:"), ("if arr + transfer < ready.get(v, INF):\n                ready[v] = arr + transfer", "if arr < ready.get(v, INF):\n                ready[v] = arr"),
         ("for u, v, dep, arr, trip in sorted(connections, key=lambda c: (c[2], c[3])):", "for u, v, dep, arr, trip in connections:")]))

P.append(dict(id="vhard_079", entry="earliest_meeting_slot", prompt=r'''from typing import List, Optional


def earliest_meeting_slot(calendars: List[List[List[str]]], bounds: List[List[str]], duration: int) -> Optional[str]:
    """Each person has busy intervals [start, end] ("HH:MM", possibly unsorted and overlapping) and working hours
    bounds[i] = [from, to]. Find the earliest start time of a meeting lasting `duration` minutes (> 0) that lies within
    everybody's working hours and overlaps nobody's busy interval (touching an interval's end points is fine). Return it
    as "HH:MM", or None.
    >>> earliest_meeting_slot([[["09:00", "10:30"], ["12:00", "13:00"]], [["10:00", "11:30"]]], [["09:00", "18:00"], ["10:00", "17:00"]], 30)
    '11:30'
    """
''', solution=r'''    def mins(s):
        h, m = s.split(":")
        return int(h) * 60 + int(m)
    lo = max(mins(b[0]) for b in bounds); hi = min(mins(b[1]) for b in bounds)
    busy = sorted((mins(a), mins(b)) for cal in calendars for a, b in cal)
    t = lo
    for a, b in busy:
        if b <= t:
            continue
        if a >= t + duration:
            break
        t = max(t, b)
    if t + duration <= hi:
        return "%02d:%02d" % divmod(t, 60)
    return None
''', tests=["([[['09:00', '10:30'], ['12:00', '13:00']], [['10:00', '11:30']]], [['09:00', '18:00'], ['10:00', '17:00']], 30)", "([[]], [['08:00', '09:00']], 60)",
            "([[]], [['08:00', '09:00']], 61)", "([[['09:00', '09:30']], [['09:45', '10:00']]], [['09:00', '12:00'], ['09:00', '12:00']], 15)",
            "([[['09:00', '09:30']], [['09:44', '10:00']]], [['09:00', '12:00'], ['09:00', '12:00']], 15)", "([[['13:00', '14:00'], ['09:00', '12:30']], [['12:00', '13:30']]], [['09:00', '17:00'], ['08:00', '14:30']], 60)",
            "([[['09:00', '17:00']]], [['09:00', '17:00']], 1)", "([[['10:00', '11:00'], ['10:30', '12:00'], ['11:59', '12:01']], [['08:00', '09:58']]], [['08:00', '18:00'], ['07:00', '19:00']], 2)",
            "([[['11:00', '11:30']], [], [['11:20', '12:00'], ['12:30', '12:50']]], [['10:50', '13:00'], ['11:00', '14:00'], ['09:00', '13:00']], 30)"],
mutants=[("if a >= t + duration:", "if a > t + duration:"), ("lo = max(mins(b[0]) for b in bounds)", "lo = min(mins(b[0]) for b in bounds)"), ("if t + duration <= hi:", "if t + duration < hi:")]))

P.append(dict(id="vhard_080", entry="sized_lru_trace", prompt=r'''from typing import List


def sized_lru_trace(capacity: int, ops: List[tuple]) -> List[bool]:
    """A cache stores items with sizes; the total size may not exceed capacity. ("put", key, size) stores or replaces the
    item (making it most recently used), then evicts least recently used items (never the item just stored) until the
    total fits; an item larger than capacity is not stored, and any older copy of its key is removed. ("get", key)
    reports whether the key is cached and, if so, makes it most recently used. Return the get results in order.
    >>> sized_lru_trace(10, [("put", "a", 4), ("put", "b", 4), ("get", "a"), ("put", "c", 4), ("get", "b"), ("get", "a"), ("put", "a", 11), ("get", "a"), ("get", "c")])
    [True, False, True, False, True]
    """
''', solution=r'''    from collections import OrderedDict
    cache = OrderedDict(); total = 0; out = []
    for op in ops:
        if op[0] == "get":
            k = op[1]
            if k in cache:
                cache.move_to_end(k); out.append(True)
            else:
                out.append(False)
            continue
        _, k, size = op
        if k in cache:
            total -= cache.pop(k)
        if size > capacity:
            continue
        cache[k] = size; total += size
        while total > capacity:
            old, s = cache.popitem(last=False); total -= s
    return out
''', tests=["(10, [('put', 'a', 4), ('put', 'b', 4), ('get', 'a'), ('put', 'c', 4), ('get', 'b'), ('get', 'a'), ('put', 'a', 11), ('get', 'a'), ('get', 'c')])", "(5, [])",
            "(5, [('get', 'x')])", "(5, [('put', 'x', 5), ('get', 'x'), ('put', 'y', 1), ('get', 'x'), ('get', 'y')])", "(6, [('put', 1, 2), ('put', 2, 2), ('put', 3, 2), ('put', 1, 4), ('get', 2), ('get', 3), ('get', 1)])",
            "(10, [('put', 'a', 3), ('put', 'b', 3), ('put', 'c', 3), ('get', 'a'), ('put', 'd', 5), ('get', 'b'), ('get', 'c'), ('get', 'a'), ('get', 'd')])",
            "(0, [('put', 'z', 0), ('get', 'z'), ('put', 'w', 1), ('get', 'w')])"],
mutants=[("        if k in cache:\n            total -= cache.pop(k)\n        if size > capacity:\n            continue", "        if size > capacity:\n            continue\n        if k in cache:\n            total -= cache.pop(k)"),
         ("cache.move_to_end(k); out.append(True)", "out.append(True)"), ("old, s = cache.popitem(last=False); total -= s", "old, s = cache.popitem(last=True); total -= s")]))

P.append(dict(id="vhard_081", entry="consistent_hash_assign", prompt=r'''from typing import Dict, List


def consistent_hash_assign(nodes: List[str], keys: List[str], replicas: int) -> Dict[str, str]:
    """Consistent hashing. h(s) is the integer value of the first 8 hex digits of the MD5 hex digest of s (UTF-8). Every
    node n places replicas points h(f"{n}#{i}") for i = 0..replicas-1 on a ring. A key belongs to the node of the first
    point whose position is >= h(key), wrapping around to the smallest position; points are ordered by (position, node,
    i). Return {key: node}. nodes and replicas are non-empty/positive.
    >>> consistent_hash_assign(["alpha", "beta"], ["k1", "k2", "k3"], 3)["k1"] in ("alpha", "beta")
    True
    """
''', solution=r'''    import bisect, hashlib
    def h(s):
        return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16)
    ring = sorted((h(f"{n}#{i}"), n, i) for n in nodes for i in range(replicas))
    pos = [p for p, _, _ in ring]
    return {k: ring[bisect.bisect_left(pos, h(k)) % len(ring)][1] for k in keys}
''', tests=["(['alpha', 'beta'], ['k1', 'k2', 'k3'], 3)", "(['solo'], ['a', 'b'], 1)", "(['n1', 'n2', 'n3'], [f'user:{i}' for i in range(40)], 5)",
            "(['cache-a', 'cache-b', 'cache-c', 'cache-d'], ['img/' + str(i * 7) for i in range(60)], 1)", "(['x', 'y'], [], 4)", "(['ü', 'é'], ['ключ', '键', 'key'], 2)"],
mutants=[("ring[bisect.bisect_left(pos, h(k)) % len(ring)][1]", "ring[min(bisect.bisect_left(pos, h(k)), len(ring) - 1)][1]"),
         ("return int(hashlib.md5(s.encode(\"utf-8\")).hexdigest()[:8], 16)", "return int(hashlib.md5(s.encode(\"utf-8\")).hexdigest()[-8:], 16)"),
         ("ring = sorted((h(f\"{n}#{i}\"), n, i) for n in nodes for i in range(replicas))", "ring = sorted((h(f\"{n}-{i}\"), n, i) for n in nodes for i in range(replicas))")]))

P.append(dict(id="vhard_082", entry="semver_satisfies", prompt=r'''def semver_satisfies(version: str, rng: str) -> bool:
    """Does version "X.Y.Z" satisfy the npm-style range rng? (No pre-release tags anywhere.) A range is one or more sets
    joined by "||" (satisfying any set is enough). A set is either a hyphen range "A - B" or comparators separated by
    spaces that must all hold; an empty set, "*", "x" or "X" means any version. A partial version has 1-3 numeric parts
    and may end with x, X or * parts; missing or wildcard parts are "free". Comparator meanings (p = given parts, the
    others free):
      "1.2.3" or "=1.2.3": exactly; a partial like "1.2" / "1.2.x" / "=1" means >=1.2.0 <1.3.0 / >=1.2.0 <1.3.0 / >=1.0.0 <2.0.0.
      ">=P": >= P with free parts 0. "<P": < P with free parts 0.
      ">P": greater than every version matching P (">1.2" means >=1.3.0; ">1.2.3" means >1.2.3).
      "<=P": at most every version matching P ("<=1.2" means <1.3.0; "<=1.2.3" means <=1.2.3).
      "~P": >=P (free parts 0) and below the next minor if a minor is given, else below the next major.
      "^P": >=P (free parts 0) and below the version obtained by incrementing the left-most given non-zero part (if all
          given parts are zero, increment the last given part, e.g. ^0.0.3 -> <0.0.4, ^0.0 -> <0.1.0, ^0 -> <1.0.0).
      "A - B": >=A (free parts 0) and <=B in the "<=" sense above.
    Spaces may follow an operator. Versions may carry a leading "v".
    >>> semver_satisfies("1.2.7", "^1.2.3")
    True
    >>> semver_satisfies("0.3.0", "^0.2.3 || >=1.0.0 <1.1")
    False
    """
''', solution=r'''    import re
    def parse(s):
        s = s.strip()
        if s.startswith("v"):
            s = s[1:]
        out = []
        if s in ("", "*", "x", "X"):
            return out
        for p in s.split("."):
            if p in ("x", "X", "*"):
                break
            out.append(int(p))
        return out
    def full(t):
        return tuple(t + [0] * (3 - len(t)))
    def bump(t):
        if not t:
            return None
        u = t[:]; u[-1] += 1
        return full(u)
    x = full(parse(version))
    def upto(t):
        if len(t) == 3:
            return x <= full(t)
        b = bump(t)
        return True if b is None else x < b
    def comparator(op, t):
        if op in ("", "="):
            if len(t) == 3:
                return x == full(t)
            b = bump(t)
            return x >= full(t) and (b is None or x < b)
        if op == ">=":
            return x >= full(t)
        if op == "<":
            return x < full(t)
        if op == ">":
            if len(t) == 3:
                return x > full(t)
            b = bump(t)
            return False if b is None else x >= b
        if op == "<=":
            return upto(t)
        if op == "~":
            if not t:
                return True
            return x >= full(t) and x < bump(t[:2] if len(t) >= 2 else t[:1])
        if op == "^":
            if not t:
                return True
            k = next((i for i, v in enumerate(t) if v != 0), len(t) - 1)
            return x >= full(t) and x < bump(t[:k + 1])
    def one_set(s):
        m = re.fullmatch(r"\s*(\S+)\s+-\s+(\S+)\s*", s)
        if m:
            return x >= full(parse(m.group(1))) and upto(parse(m.group(2)))
        comps = re.findall(r"(<=|>=|<|>|=|\^|~)?\s*(v?[0-9xX*][0-9xX*.]*)", s)
        return all(comparator(op, parse(v)) for op, v in comps)
    return any(one_set(s) for s in rng.split("||"))
''', tests=["('1.2.7', '^1.2.3')", "('0.3.0', '^0.2.3 || >=1.0.0 <1.1')", "('1.0.5', '^0.2.3 || >=1.0.0 <1.1')", "('2.0.0', '^1.2.3')", "('1.2.2', '^1.2.3')", "('0.2.9', '^0.2.3')",
            "('0.0.3', '^0.0.3')", "('0.0.4', '^0.0.3')", "('0.0.9', '^0.0')", "('0.1.0', '^0.0')", "('0.9.9', '^0')", "('1.0.0', '^0.x')", "('1.9.0', '^1.x')", "('1.2.9', '~1.2.3')", "('1.3.0', '~1.2.3')",
            "('1.9.9', '~1')", "('1.2.0', '~1.2')", "('3.4.5', '*')", "('3.4.5', '')", "('1.2.9', '1.2.x')", "('1.3.0', '1.2')", "('1.2.3', '=1.2.3')", "('1.2.4', '1.2.3')", "('1.3.0', '>1.2')",
            "('1.2.9', '>1.2')", "('1.2.4', '>1.2.3')", "('1.2.9', '<=1.2')", "('1.3.0', '<=1.2')", "('1.1.9', '<1.2')", "('1.2.0', '<1.2')", "('2.3.9', '1.2.3 - 2.3')", "('2.4.0', '1.2.3 - 2.3')",
            "('1.2.2', '1.2.3 - 2.3.4')", "('2.3.4', '1.2.3 - 2.3.4')", "('v1.5.0', '>= 1.2.0 < 2.0.0')", "('0.0.0', '<0.0.1 || >9')", "('10.0.0', '>9')", "('9.9.9', '>9')", "('1.0.0', '>*')"],
mutants=[("k = next((i for i, v in enumerate(t) if v != 0), len(t) - 1)", "k = 0"), ("return x >= full(t) and x < bump(t[:2] if len(t) >= 2 else t[:1])", "return x >= full(t) and x < bump(t[:1])"),
         ("            if len(t) == 3:\n                return x > full(t)\n            b = bump(t)\n            return False if b is None else x >= b", "            return x > full(t)"),
         ("        if len(t) == 3:\n            return x <= full(t)\n        b = bump(t)", "        if True:\n            return x <= full(t)\n        b = bump(t)")]))

P.append(dict(id="vhard_083", entry="is_mst_unique", prompt=r'''from typing import List, Tuple


def is_mst_unique(n: int, edges: List[Tuple[int, int, int]]) -> bool:
    """The undirected graph on nodes 0..n-1 with weighted edges (u, v, w) is connected; parallel edges are different edges
    and self-loops never matter. Return True if it has exactly one minimum spanning tree (as a set of edges).
    >>> is_mst_unique(3, [(0, 1, 1), (1, 2, 1), (0, 2, 2)])
    True
    >>> is_mst_unique(3, [(0, 1, 1), (1, 2, 1), (0, 2, 1)])
    False
    """
''', solution=r'''    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    order = sorted(range(len(edges)), key=lambda i: edges[i][2]); i = 0
    while i < len(order):
        j = i
        while j < len(order) and edges[order[j]][2] == edges[order[i]][2]:
            j += 1
        cand = [e for e in order[i:j] if find(edges[e][0]) != find(edges[e][1])]
        used = 0
        for e in cand:
            a, b = find(edges[e][0]), find(edges[e][1])
            if a != b:
                parent[a] = b; used += 1
        if len(cand) > used:
            return False
        i = j
    return True
''', tests=["(3, [(0, 1, 1), (1, 2, 1), (0, 2, 2)])", "(3, [(0, 1, 1), (1, 2, 1), (0, 2, 1)])", "(1, [])", "(2, [(0, 1, 5)])", "(2, [(0, 1, 5), (0, 1, 5)])", "(2, [(0, 1, 5), (0, 1, 6), (1, 1, 0)])",
            "(4, [(0, 1, 1), (1, 2, 2), (2, 3, 1), (3, 0, 2)])", "(4, [(0, 1, 1), (1, 2, 2), (2, 3, 1), (3, 0, 3)])", "(5, [(0, 1, 1), (0, 2, 1), (1, 2, 2), (2, 3, 2), (3, 4, 3), (1, 4, 3), (0, 4, 5)])",
            "(6, [(i, j, (i * j) % 4 + 1) for i in range(6) for j in range(i + 1, 6)])", "(6, [(i, j, i * 10 + j) for i in range(6) for j in range(i + 1, 6)])"],
mutants=[("cand = [e for e in order[i:j] if find(edges[e][0]) != find(edges[e][1])]", "cand = [e for e in order[i:j] if edges[e][0] != edges[e][1]]"), ("if len(cand) > used:", "if len(cand) > used + 1:")]))

P.append(dict(id="vhard_084", entry="critical_edges", prompt=r'''from typing import List, Tuple


def critical_edges(n: int, edges: List[Tuple[int, int, int]]) -> List[List[int]]:
    """For the connected undirected weighted graph on nodes 0..n-1 (edge i is edges[i]), an edge is critical if every
    minimum spanning tree uses it (removing it raises the MST weight or disconnects the graph), and pseudo-critical if
    some but not all minimum spanning trees use it. Return [sorted critical indices, sorted pseudo-critical indices].
    >>> critical_edges(5, [(0, 1, 1), (1, 2, 1), (2, 3, 2), (0, 3, 2), (0, 4, 3), (3, 4, 3), (1, 4, 6)])
    [[0, 1], [2, 3, 4, 5]]
    """
''', solution=r'''    order = sorted(range(len(edges)), key=lambda i: edges[i][2])
    def mst(skip=-1, force=-1):
        parent = list(range(n)); total = 0; cnt = 0
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        if force >= 0:
            u, v, w = edges[force]; parent[find(u)] = find(v); total += w; cnt += 1
        for i in order:
            if i == skip:
                continue
            u, v, w = edges[i]; a, b = find(u), find(v)
            if a != b:
                parent[a] = b; total += w; cnt += 1
        return total if cnt == n - 1 else float("inf")
    base = mst(); crit = []; pseudo = []
    for i in range(len(edges)):
        if edges[i][0] == edges[i][1]:
            continue
        if mst(skip=i) > base:
            crit.append(i)
        elif mst(force=i) == base:
            pseudo.append(i)
    return [crit, pseudo]
''', tests=["(5, [(0, 1, 1), (1, 2, 1), (2, 3, 2), (0, 3, 2), (0, 4, 3), (3, 4, 3), (1, 4, 6)])", "(4, [(0, 1, 1), (1, 2, 1), (2, 3, 1), (0, 3, 1)])", "(2, [(0, 1, 3)])",
            "(2, [(0, 1, 3), (0, 1, 3), (0, 1, 4)])", "(3, [(0, 1, 1), (1, 2, 2), (0, 2, 3), (2, 2, 0)])", "(6, [(0, 1, 1), (1, 2, 1), (0, 2, 1), (2, 3, 4), (3, 4, 2), (3, 5, 2), (4, 5, 2), (1, 4, 4)])",
            "(7, [(i, j, (i + j) % 3 + 1) for i in range(7) for j in range(i + 1, 7) if (i * j) % 5 != 2])", "(3, [(0, 1, 1), (1, 2, 2), (0, 2, 3), (2, 2, 2)])"],
mutants=[("elif mst(force=i) == base:", "elif mst(force=i) <= base + 1:"), ("if mst(skip=i) > base:", "if mst(skip=i) >= base:"), ("return total if cnt == n - 1 else float(\"inf\")", "return total")]))

P.append(dict(id="vhard_085", entry="tree_reconstruction_ways", prompt=r'''from typing import List, Tuple


def tree_reconstruction_ways(pairs: List[Tuple[int, int]]) -> int:
    """pairs are distinct (x, y) with x < y. Consider rooted trees whose nodes are exactly the numbers appearing in pairs,
    such that (x, y) is in pairs if and only if one of x, y is an ancestor of the other. Return 0 if no such tree
    exists, 1 if exactly one exists, and 2 if more than one exists.
    >>> tree_reconstruction_ways([(1, 2), (2, 3)])
    1
    >>> tree_reconstruction_ways([(1, 2), (2, 3), (1, 3)])
    2
    >>> tree_reconstruction_ways([(1, 2), (2, 3), (2, 4), (1, 5)])
    0
    """
''', solution=r'''    from collections import defaultdict
    adj = defaultdict(set)
    for a, b in pairs:
        adj[a].add(b); adj[b].add(a)
    nodes = list(adj); n = len(nodes)
    roots = [v for v in nodes if len(adj[v]) == n - 1]
    if not roots:
        return 0
    res = 1
    for v in nodes:
        if v == roots[0]:
            continue
        parent = None; pd = float("inf")
        for u in adj[v]:
            if len(adj[v]) <= len(adj[u]) < pd:
                parent = u; pd = len(adj[u])
        if parent is None:
            return 0
        if any(u != parent and u not in adj[parent] for u in adj[v]):
            return 0
        if pd == len(adj[v]):
            res = 2
    return res
''', tests=["([(1, 2), (2, 3)],)", "([(1, 2), (2, 3), (1, 3)],)", "([(1, 2), (2, 3), (2, 4), (1, 5)],)", "([(3, 4)],)", "([(1, 2), (1, 3), (1, 4)],)", "([(1, 2), (1, 3)],)",
            "([(1, 2), (3, 4)],)", "([(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)],)", "([(1, 5), (2, 5), (3, 5), (4, 5), (1, 2), (3, 4)],)", "([(1, 5), (2, 5), (3, 5), (4, 5), (1, 2), (3, 4), (1, 3)],)",
            "([(5, 7), (1, 7), (1, 5), (2, 7), (2, 5), (3, 7), (6, 7)],)"],
mutants=[("if len(adj[v]) <= len(adj[u]) < pd:", "if len(adj[v]) < len(adj[u]) < pd:"), ("        if any(u != parent and u not in adj[parent] for u in adj[v]):\n            return 0\n", ""),
         ("        if pd == len(adj[v]):\n            res = 2", "        if pd == len(adj[v]):\n            res = 1")]))

P.append(dict(id="vhard_086", entry="good_paths_count", prompt=r'''from typing import List, Tuple


def good_paths_count(vals: List[int], edges: List[Tuple[int, int]]) -> int:
    """The tree on nodes 0..n-1 (n up to 30_000) has value vals[i] at node i. A good path is a path whose two end nodes
    have equal values and whose every node has a value no larger than that; a single node is a good path, and a path and
    its reverse count once. Return the number of good paths. Checking every pair of nodes is too slow.
    >>> good_paths_count([1, 3, 2, 1, 3], [(0, 1), (0, 2), (2, 3), (2, 4)])
    6
    >>> good_paths_count([1, 1, 2, 2, 3], [(0, 1), (1, 2), (2, 3), (2, 4)])
    7
    """
''', solution=r'''    from collections import Counter, defaultdict
    n = len(vals); adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[a].append(b); adj[b].append(a)
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    by_val = defaultdict(list)
    for i, v in enumerate(vals):
        by_val[v].append(i)
    res = 0
    for v in sorted(by_val):
        for a in by_val[v]:
            for b in adj[a]:
                if vals[b] <= v:
                    parent[find(a)] = find(b)
        cnt = Counter(find(a) for a in by_val[v])
        res += sum(c * (c + 1) // 2 for c in cnt.values())
    return res
''', tests=["([1, 3, 2, 1, 3], [(0, 1), (0, 2), (2, 3), (2, 4)])", "([1, 1, 2, 2, 3], [(0, 1), (1, 2), (2, 3), (2, 4)])", "([1], [])", "([2, 2], [(0, 1)])", "([2, 1, 2], [(0, 1), (1, 2)])",
            "([1, 2, 1], [(0, 1), (1, 2)])", "([5, 5, 5, 5], [(0, 1), (0, 2), (0, 3)])", "import random\nrandom.seed(221)\nn = 30000\nargs = ([random.randint(1, 50) for _ in range(n)], [(i, random.randrange(i)) for i in range(1, n)])"],
time_mult=2,
mutants=[("if vals[b] <= v:", "if vals[b] < v:"), ("res += sum(c * (c + 1) // 2 for c in cnt.values())", "res += sum(c * (c - 1) // 2 for c in cnt.values())"), ("for v in sorted(by_val):", "for v in by_val:")]))

P.append(dict(id="vhard_087", entry="longest_cycle_length", prompt=r'''from typing import List


def longest_cycle_length(edges: List[int]) -> int:
    """A directed graph on nodes 0..n-1 (n up to 100_000) has at most one outgoing edge per node: edges[i] is its target,
    or -1 if none. Return the length of the longest cycle, or -1 if there is no cycle.
    >>> longest_cycle_length([3, 3, 4, 2, 3])
    3
    >>> longest_cycle_length([2, -1, 3, 1])
    -1
    """
''', solution=r'''    n = len(edges); state = [0] * n; stamp = [0] * n; t = 0; best = -1
    for s in range(n):
        if state[s]:
            continue
        cur = s; begin = t
        while cur != -1 and state[cur] == 0:
            state[cur] = 1; stamp[cur] = t; t += 1; cur = edges[cur]
        if cur != -1 and state[cur] == 1 and stamp[cur] >= begin:
            best = max(best, t - stamp[cur])
        cur = s
        while cur != -1 and state[cur] == 1:
            state[cur] = 2; cur = edges[cur]
    return best
''', tests=["([3, 3, 4, 2, 3],)", "([2, -1, 3, 1],)", "([0],)", "([-1],)", "([1, 0],)", "([1, 2, 0, 4, 5, 6, 3, 3],)", "([1, 2, 3, 4, 5, 2, 0, 6],)",
            "args = ([(i + 1) % 100000 for i in range(100000)],)", "import random\nrandom.seed(231)\nargs = ([random.randrange(-1, 100000) for _ in range(100000)],)"],
time_mult=2,
mutants=[("if cur != -1 and state[cur] == 1 and stamp[cur] >= begin:", "if cur != -1 and state[cur] >= 1:"), ("best = max(best, t - stamp[cur])", "best = max(best, t - stamp[cur] + 1)")]))

P.append(dict(id="vhard_088", entry="max_path_quality", prompt=r'''from typing import List, Tuple


def max_path_quality(values: List[int], edges: List[Tuple[int, int, int]], max_time: int) -> int:
    """Undirected roads (u, v, minutes) join nodes 0..n-1; every road takes at least 10 minutes, max_time <= 100 and each
    node has at most four roads. A trip starts and ends at node 0, may reuse nodes and roads, and takes at most max_time
    minutes. Its quality is the sum of values of the distinct nodes visited (node 0 included). Return the best quality.
    >>> max_path_quality([0, 32, 10, 43], [(0, 1, 10), (1, 2, 15), (0, 3, 10)], 49)
    75
    >>> max_path_quality([1, 2, 3, 4], [(0, 1, 10), (1, 2, 11), (2, 3, 12), (1, 3, 13)], 50)
    7
    """
''', solution=r'''    adj = [[] for _ in values]
    for u, v, t in edges:
        adj[u].append((v, t)); adj[v].append((u, t))
    best = 0; visits = [0] * len(values)
    def dfs(u, used, q):
        nonlocal best
        if u == 0 and q > best:
            best = q
        for v, t in adj[u]:
            if used + t <= max_time:
                add = values[v] if visits[v] == 0 else 0
                visits[v] += 1; dfs(v, used + t, q + add); visits[v] -= 1
    visits[0] = 1; dfs(0, 0, values[0])
    return best
''', tests=["([0, 32, 10, 43], [(0, 1, 10), (1, 2, 15), (0, 3, 10)], 49)", "([5, 10, 15, 20], [(0, 1, 10), (1, 2, 10), (0, 3, 10)], 30)", "([1, 2, 3, 4], [(0, 1, 10), (1, 2, 11), (2, 3, 12), (1, 3, 13)], 50)",
            "([7], [], 10)", "([0, 1, 2], [(1, 2, 10)], 100)", "([0, 5], [(0, 1, 50)], 99)", "([0, 5], [(0, 1, 50)], 100)",
            "([i * 3 % 17 for i in range(10)], [(i, (i * 3 + 1) % 10, 10 + i % 4) for i in range(10)] + [(i, (i + 5) % 10, 12) for i in range(5)], 100)"],
time_mult=3,
mutants=[("add = values[v] if visits[v] == 0 else 0", "add = values[v]"), ("if u == 0 and q > best:", "if q > best:"), ("if used + t <= max_time:", "if used + t < max_time:")]))

P.append(dict(id="vhard_089", entry="min_cost_in_time", prompt=r'''from typing import List, Tuple


def min_cost_in_time(max_time: int, edges: List[Tuple[int, int, int]], fees: List[int]) -> int:
    """Cities 0..n-1 are joined by undirected roads (u, v, minutes), possibly several between the same pair. Every time
    you are in a city (including the start 0 and the destination n-1, and again on revisits) you pay its fee. Travel
    from 0 to n-1 within max_time minutes (<= 1000) as cheaply as possible; return the cost, or -1.
    >>> min_cost_in_time(30, [(0, 1, 10), (1, 2, 10), (2, 5, 10), (0, 3, 1), (3, 4, 10), (4, 5, 15)], [5, 1, 2, 20, 20, 3])
    11
    >>> min_cost_in_time(29, [(0, 1, 10), (1, 2, 10), (2, 5, 10), (0, 3, 1), (3, 4, 10), (4, 5, 15)], [5, 1, 2, 20, 20, 3])
    48
    """
''', solution=r'''    n = len(fees); INF = float("inf")
    dp = [[INF] * n for _ in range(max_time + 1)]; dp[0][0] = fees[0]
    for t in range(1, max_time + 1):
        row = dp[t]
        for u, v, w in edges:
            if w <= t:
                prev = dp[t - w]
                if prev[u] + fees[v] < row[v]:
                    row[v] = prev[u] + fees[v]
                if prev[v] + fees[u] < row[u]:
                    row[u] = prev[v] + fees[u]
    ans = min(dp[t][n - 1] for t in range(max_time + 1))
    return -1 if ans == INF else ans
''', tests=["(30, [(0, 1, 10), (1, 2, 10), (2, 5, 10), (0, 3, 1), (3, 4, 10), (4, 5, 15)], [5, 1, 2, 20, 20, 3])", "(29, [(0, 1, 10), (1, 2, 10), (2, 5, 10), (0, 3, 1), (3, 4, 10), (4, 5, 15)], [5, 1, 2, 20, 20, 3])",
            "(25, [(0, 1, 10), (1, 2, 10), (2, 5, 10), (0, 3, 1), (3, 4, 10), (4, 5, 15)], [5, 1, 2, 20, 20, 3])", "(5, [(0, 1, 5), (0, 1, 3)], [4, 6])", "(2, [(0, 1, 5)], [4, 6])",
            "(100, [(0, 1, 1), (1, 2, 1), (0, 2, 50), (2, 3, 60), (1, 3, 99)], [1, 100, 1, 1])", "(1000, [(i, (i * 7 + 3) % 40, (i * 13) % 50 + 1) for i in range(40)] + [(i, i + 1, 30) for i in range(39)], [(i * 31) % 97 + 1 for i in range(40)])"],
time_mult=3,
mutants=[("dp[0][0] = fees[0]", "dp[0][0] = 0"), ("                if prev[v] + fees[u] < row[u]:\n                    row[u] = prev[v] + fees[u]", "                pass"), ("ans = min(dp[t][n - 1] for t in range(max_time + 1))", "ans = dp[max_time][n - 1]")]))

P.append(dict(id="vhard_090", entry="min_days_disconnect", prompt=r'''from typing import List


def min_days_disconnect(grid: List[List[int]]) -> int:
    """grid (at most 30 x 30) has 1 for land and 0 for water; land cells sharing an edge belong to the same island. Each
    day you may turn one land cell into water. Return the fewest days after which the grid does not consist of exactly
    one island (0 if it already does not).
    >>> min_days_disconnect([[0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]])
    2
    >>> min_days_disconnect([[1, 1]])
    2
    >>> min_days_disconnect([[1, 0, 1]])
    0
    """
''', solution=r'''    R, C = len(grid), len(grid[0]); g = [row[:] for row in grid]
    def islands():
        seen = set(); k = 0
        for r in range(R):
            for c in range(C):
                if g[r][c] and (r, c) not in seen:
                    k += 1; seen.add((r, c)); stack = [(r, c)]
                    while stack:
                        a, b = stack.pop()
                        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            x, y = a + dr, b + dc
                            if 0 <= x < R and 0 <= y < C and g[x][y] and (x, y) not in seen:
                                seen.add((x, y)); stack.append((x, y))
        return k
    if islands() != 1:
        return 0
    for r in range(R):
        for c in range(C):
            if g[r][c]:
                g[r][c] = 0
                k = islands()
                g[r][c] = 1
                if k != 1:
                    return 1
    return 2
''', tests=["([[0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]],)", "([[1, 1]],)", "([[1, 0, 1]],)", "([[1]],)", "([[0]],)", "([[1, 1, 1]],)", "([[1, 1, 0, 1, 1], [1, 1, 1, 1, 1], [1, 1, 0, 1, 1], [1, 1, 0, 1, 1]],)",
            "([[1, 1, 0, 1, 1], [1, 1, 1, 1, 1], [1, 1, 0, 1, 1], [1, 1, 1, 1, 1]],)", "([[1] * 20 for _ in range(20)],)", "([[1 if (r + c) % 7 else 0 for c in range(12)] for r in range(12)],)"],
time_mult=3,
mutants=[("                if k != 1:\n                    return 1", "                if k > 1:\n                    return 1"), ("    if islands() != 1:\n        return 0", "    if islands() > 1:\n        return 0"),
         ("for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):", "for dr, dc in ((1, 0), (0, 1)):")]))

P.append(dict(id="vhard_091", entry="ways_shortest_paths", prompt=r'''from typing import List, Tuple


def ways_shortest_paths(n: int, roads: List[Tuple[int, int, int]]) -> int:
    """Count the shortest paths from node 0 to node n-1 of the connected undirected graph with positive road times
    (u, v, t), modulo 1_000_000_007 (n up to 200, distances can exceed 10**9).
    >>> ways_shortest_paths(7, [(0, 6, 7), (0, 1, 2), (1, 2, 3), (1, 3, 3), (6, 3, 3), (3, 5, 1), (6, 5, 1), (2, 5, 1), (0, 4, 5), (4, 6, 2)])
    4
    """
''', solution=r'''    import heapq
    MOD = 10 ** 9 + 7; adj = [[] for _ in range(n)]
    for u, v, t in roads:
        adj[u].append((v, t)); adj[v].append((u, t))
    INF = float("inf"); dist = [INF] * n; ways = [0] * n; dist[0] = 0; ways[0] = 1; pq = [(0, 0)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, t in adj[u]:
            nd = d + t
            if nd < dist[v]:
                dist[v] = nd; ways[v] = ways[u]; heapq.heappush(pq, (nd, v))
            elif nd == dist[v]:
                ways[v] = (ways[v] + ways[u]) % MOD
    return ways[n - 1]
''', tests=["(7, [(0, 6, 7), (0, 1, 2), (1, 2, 3), (1, 3, 3), (6, 3, 3), (3, 5, 1), (6, 5, 1), (2, 5, 1), (0, 4, 5), (4, 6, 2)])", "(1, [])", "(2, [(1, 0, 10)])", "(2, [(0, 1, 3), (0, 1, 3), (0, 1, 4)])",
            "(4, [(0, 1, 10 ** 9), (1, 3, 10 ** 9), (0, 2, 10 ** 9), (2, 3, 10 ** 9)])", "(61, [(2 * k, 2 * k + 1, 1) for k in range(30)] + [(2 * k + 1, 2 * k + 2, 1) for k in range(30)] + [(2 * k, 2 * k + 2, 2) for k in range(30)])",
            "(6, [(0, 1, 1), (1, 2, 1), (0, 2, 2), (2, 3, 1), (3, 5, 1), (2, 4, 1), (4, 5, 1), (0, 5, 4)])", "(3, [(0, 1, 1), (1, 2, 1), (0, 2, 5)])"],
mutants=[("ways[v] = (ways[v] + ways[u]) % MOD", "ways[v] = (ways[v] + 1) % MOD"), ("dist[v] = nd; ways[v] = ways[u]; heapq.heappush(pq, (nd, v))", "dist[v] = nd; ways[v] += ways[u]; heapq.heappush(pq, (nd, v))"),
         ("ways[v] = (ways[v] + ways[u]) % MOD", "ways[v] = ways[v] + ways[u]")]))

P.append(dict(id="vhard_092", entry="min_cost_connect_groups", prompt=r'''from typing import List


def min_cost_connect_groups(cost: List[List[int]]) -> int:
    """Group 1 has m points and group 2 has n points (1 <= n <= m <= 12); cost[i][j] is the cost of linking point i of
    group 1 with point j of group 2. Choose links so that every point of both groups has at least one link; return the
    minimum total cost.
    >>> min_cost_connect_groups([[15, 96], [36, 2]])
    17
    >>> min_cost_connect_groups([[1, 3, 5], [4, 1, 1], [1, 5, 3]])
    4
    """
''', solution=r'''    m, n = len(cost), len(cost[0]); FULL = 1 << n; INF = float("inf")
    min2 = [min(cost[i][j] for i in range(m)) for j in range(n)]
    dp = [0] + [INF] * (FULL - 1)
    for i in range(m):
        nd = [INF] * FULL
        for mask in range(FULL):
            if dp[mask] == INF:
                continue
            for j in range(n):
                nm = mask | (1 << j); v = dp[mask] + cost[i][j]
                if v < nd[nm]:
                    nd[nm] = v
        dp = nd
    return min(dp[mask] + sum(min2[j] for j in range(n) if not mask >> j & 1) for mask in range(FULL) if dp[mask] < INF)
''', tests=["([[15, 96], [36, 2]],)", "([[1, 3, 5], [4, 1, 1], [1, 5, 3]],)", "([[2, 5, 1], [3, 4, 7], [8, 1, 2], [6, 2, 4], [3, 8, 8]],)", "([[7]],)", "([[1, 9], [9, 9], [9, 1]],)",
            "([[(i * 7 + j * 3) % 11 + 1 for j in range(8)] for i in range(10)],)", "([[(i * j * 5 + 3) % 17 for j in range(12)] for i in range(12)],)"],
time_mult=4,
mutants=[("return min(dp[mask] + sum(min2[j] for j in range(n) if not mask >> j & 1) for mask in range(FULL) if dp[mask] < INF)", "return dp[FULL - 1]"),
         ("min2 = [min(cost[i][j] for i in range(m)) for j in range(n)]", "min2 = [cost[0][j] for j in range(n)]")]))

P.append(dict(id="vhard_093", entry="min_xor_sum", prompt=r'''from typing import List


def min_xor_sum(a: List[int], b: List[int]) -> int:
    """a and b have the same length n <= 14. Rearrange b to minimise the sum of a[i] XOR b[i] over all i and return that
    minimum. Trying all n! arrangements is too slow.
    >>> min_xor_sum([1, 2], [2, 3])
    2
    >>> min_xor_sum([1, 0, 3], [5, 3, 4])
    8
    """
''', solution=r'''    n = len(a); INF = float("inf"); dp = [INF] * (1 << n); dp[0] = 0
    for mask in range(1 << n):
        i = bin(mask).count("1")
        if i >= n or dp[mask] == INF:
            continue
        for j in range(n):
            if not mask >> j & 1:
                nm = mask | (1 << j); v = dp[mask] + (a[i] ^ b[j])
                if v < dp[nm]:
                    dp[nm] = v
    return dp[-1]
''', tests=["([1, 2], [2, 3])", "([1, 0, 3], [5, 3, 4])", "([], [])", "([7], [7])", "([4, 8, 15, 16, 23, 42], [42, 23, 16, 15, 8, 4])",
            "([(i * 7919) % 10 ** 7 for i in range(14)], [(i * 104729) % 10 ** 7 for i in range(14)])", "([1 << i for i in range(13)], [(1 << i) + 1 for i in range(13)])"],
time_mult=3,
mutants=[("i = bin(mask).count(\"1\")", "i = mask.bit_length() - 1 if mask else 0"), ("v = dp[mask] + (a[i] ^ b[j])", "v = dp[mask] + (a[i] | b[j])")]))

P.append(dict(id="vhard_094", entry="can_first_player_win", prompt=r'''def can_first_player_win(max_choosable: int, desired_total: int) -> bool:
    """Two players take turns choosing an unused integer from 1..max_choosable (<= 20), adding it to a running total that
    starts at 0. The player whose choice makes the total reach or exceed desired_total wins (if desired_total <= 0 the
    first player wins at once); if all numbers are used without reaching it, nobody wins (which is not a win for the
    first player). Return True if the first player can force a win.
    >>> can_first_player_win(10, 11)
    False
    >>> can_first_player_win(10, 0)
    True
    >>> can_first_player_win(10, 1)
    True
    """
''', solution=r'''    from functools import lru_cache
    if desired_total <= 0:
        return True
    if max_choosable * (max_choosable + 1) // 2 < desired_total:
        return False
    @lru_cache(maxsize=None)
    def win(used, remaining):
        for i in range(max_choosable, 0, -1):
            if not used >> i & 1:
                if i >= remaining or not win(used | (1 << i), remaining - i):
                    return True
        return False
    return win(0, desired_total)
''', tests=["(10, 11)", "(10, 0)", "(10, 1)", "(5, 50)", "(10, 40)", "(4, 6)", "(18, 79)", "(15, 120)", "(20, 210)", "(20, 211)", "(15, 100)", "(12, 49)", "(16, 100)"],
time_mult=5,
mutants=[("if i >= remaining or not win(used | (1 << i), remaining - i):", "if i >= remaining:"), ("    if max_choosable * (max_choosable + 1) // 2 < desired_total:\n        return False\n", ""),
         ("if i >= remaining or not win(used | (1 << i), remaining - i):", "if i > remaining or not win(used | (1 << i), remaining - i):")]))

P.append(dict(id="vhard_095", entry="freedom_trail", prompt=r'''def freedom_trail(ring: str, key: str) -> int:
    """A dial shows the characters of ring in a circle with ring[0] at the top. One step rotates the dial by one
    position in either direction; pressing the button (one step) spells the character currently at the top. Return the
    fewest steps to spell key (every key character occurs in ring).
    >>> freedom_trail("godding", "gd")
    4
    >>> freedom_trail("godding", "godding")
    13
    """
''', solution=r'''    from collections import defaultdict
    n = len(ring); pos = defaultdict(list)
    for i, ch in enumerate(ring):
        pos[ch].append(i)
    dp = {0: 0}
    for ch in key:
        dp = {j: min(c + min(abs(j - i), n - abs(j - i)) for i, c in dp.items()) for j in pos[ch]}
    return min(dp.values()) + len(key)
''', tests=["('godding', 'gd')", "('godding', 'godding')", "('a', 'aaa')", "('abc', '')", "('abcde', 'ea')", "('caotmcaataijjxi', 'oatjiioicitatajtijciocjcaaxaaatmctxamacaamjjx')",
            "('abcdefghijklmnopqrstuvwxyz' * 3, 'zebra')"],
mutants=[("min(abs(j - i), n - abs(j - i))", "abs(j - i)"), ("return min(dp.values()) + len(key)", "return min(dp.values())")]))

P.append(dict(id="vhard_096", entry="palindrome_removal", prompt=r'''from typing import List


def palindrome_removal(arr: List[int]) -> int:
    """In one move remove a contiguous palindromic part of arr (the remaining parts close up). Return the fewest moves
    that remove everything (len(arr) <= 100).
    >>> palindrome_removal([1, 2])
    2
    >>> palindrome_removal([1, 3, 4, 1, 5])
    3
    """
''', solution=r'''    n = len(arr)
    if n == 0:
        return 0
    dp = [[0] * n for _ in range(n)]
    for i in range(n - 1, -1, -1):
        dp[i][i] = 1
        for j in range(i + 1, n):
            best = 1 + dp[i + 1][j]
            if arr[i] == arr[i + 1]:
                best = min(best, 1 + (dp[i + 2][j] if i + 2 <= j else 0))
            for k in range(i + 2, j + 1):
                if arr[i] == arr[k]:
                    best = min(best, dp[i + 1][k - 1] + (dp[k + 1][j] if k + 1 <= j else 0))
            dp[i][j] = best
    return dp[0][n - 1]
''', tests=["([1, 2],)", "([1, 3, 4, 1, 5],)", "([],)", "([7],)", "([1, 2, 1],)", "([1, 2, 2, 1],)", "([1, 2, 3, 2, 1, 4, 5, 4],)", "([1, 4, 1, 1, 2, 3, 2, 1],)",
            "([(i * 7) % 5 for i in range(60)],)", "([2, 1, 2, 1, 2, 1, 1, 2, 2, 1, 2, 2, 1, 1, 2, 1, 2, 1, 2, 2],)"],
time_mult=3,
mutants=[("            if arr[i] == arr[i + 1]:\n                best = min(best, 1 + (dp[i + 2][j] if i + 2 <= j else 0))\n", ""),
         ("best = min(best, dp[i + 1][k - 1] + (dp[k + 1][j] if k + 1 <= j else 0))", "best = min(best, 1 + dp[i + 1][k - 1] + (dp[k + 1][j] if k + 1 <= j else 0))")]))

P.append(dict(id="vhard_097", entry="parse_bool_expr", prompt=r'''def parse_bool_expr(expr: str) -> bool:
    """Evaluate an expression that is "t", "f", "!(e)", "&(e1,e2,...)" or "|(e1,e2,...)" (one or more operands, no spaces).
    >>> parse_bool_expr("&(|(f))")
    False
    >>> parse_bool_expr("!(&(f,t))")
    True
    """
''', solution=r'''    pos = 0
    def ev():
        nonlocal pos
        c = expr[pos]; pos += 1
        if c == "t":
            return True
        if c == "f":
            return False
        pos += 1
        vals = [ev()]
        while expr[pos] == ",":
            pos += 1; vals.append(ev())
        pos += 1
        if c == "!":
            return not vals[0]
        return all(vals) if c == "&" else any(vals)
    return ev()
''', tests=["('&(|(f))',)", "('!(&(f,t))',)", "('t',)", "('f',)", "('|(f,f,f,t)',)", "('&(t,t,t,f)',)", "('!(!(!(t)))',)", "('|(&(t,f,t),!(t),&(t,|(f,t)))',)", "('&(|(f,t),|(t),!(f),&(t))',)"],
mutants=[("return all(vals) if c == \"&\" else any(vals)", "return any(vals) if c == \"&\" else all(vals)"), ("        while expr[pos] == \",\":\n            pos += 1; vals.append(ev())", "        while expr[pos] == \",\":\n            pos += 1; ev()")]))

P.append(dict(id="vhard_098", entry="snake_min_moves", prompt=r'''from typing import List


def snake_min_moves(grid: List[List[int]]) -> int:
    """An n x n grid (n >= 2) has 0 for empty and 1 for blocked cells. A snake of length two starts horizontal on (0, 0) and
    (0, 1) and must end horizontal on (n-1, n-2) and (n-1, n-1). One move is: shift right or shift down by one cell
    (both new cells empty, keeping its orientation); or, when horizontal with the two cells below it empty, rotate
    clockwise to stand vertically on its left cell and the cell below; or, when vertical with the two cells to its right
    empty, rotate counter-clockwise to lie horizontally on its top cell and the cell to its right. Return the fewest
    moves, or -1.
    >>> snake_min_moves([[0, 0, 0, 0, 0, 1], [1, 1, 0, 0, 1, 0], [0, 0, 0, 0, 1, 1], [0, 0, 1, 0, 1, 0], [0, 1, 1, 0, 0, 0], [0, 1, 1, 0, 0, 0]])
    11
    """
''', solution=r'''    from collections import deque
    n = len(grid)
    def free(r, c):
        return 0 <= r < n and 0 <= c < n and grid[r][c] == 0
    start = (0, 0, 0); goal = (n - 1, n - 2, 0)
    seen = {start}; q = deque([(start, 0)])
    while q:
        (r, c, o), d = q.popleft()
        if (r, c, o) == goal:
            return d
        nxt = []
        if o == 0:
            if free(r, c + 2):
                nxt.append((r, c + 1, 0))
            if free(r + 1, c) and free(r + 1, c + 1):
                nxt.append((r + 1, c, 0)); nxt.append((r, c, 1))
        else:
            if free(r + 2, c):
                nxt.append((r + 1, c, 1))
            if free(r, c + 1) and free(r + 1, c + 1):
                nxt.append((r, c + 1, 1)); nxt.append((r, c, 0))
        for s in nxt:
            if s not in seen:
                seen.add(s); q.append((s, d + 1))
    return -1
''', tests=["([[0, 0, 0, 0, 0, 1], [1, 1, 0, 0, 1, 0], [0, 0, 0, 0, 1, 1], [0, 0, 1, 0, 1, 0], [0, 1, 1, 0, 0, 0], [0, 1, 1, 0, 0, 0]],)",
            "([[0, 0, 1, 1, 1, 1], [0, 0, 0, 0, 1, 1], [1, 1, 0, 0, 0, 1], [1, 1, 1, 0, 0, 1], [1, 1, 1, 0, 0, 1], [1, 1, 1, 0, 0, 0]],)", "([[0, 0], [0, 0]],)", "([[0, 0], [1, 0]],)",
            "([[0, 0, 0], [1, 1, 0], [0, 0, 0]],)", "([[0, 0, 0], [0, 1, 0], [0, 0, 0]],)", "([[0, 0, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 0]],)",
            "([[0] * 8 for _ in range(8)],)", "([[0, 0, 0, 0, 0, 0, 0], [0, 1, 1, 1, 1, 1, 0], [0, 1, 0, 0, 0, 1, 0], [0, 0, 0, 1, 0, 0, 0], [1, 1, 0, 1, 1, 1, 0], [0, 0, 0, 0, 0, 0, 0], [0, 1, 1, 1, 1, 0, 0]],)"],
mutants=[("            if free(r + 1, c) and free(r + 1, c + 1):\n                nxt.append((r + 1, c, 0)); nxt.append((r, c, 1))", "            if free(r + 1, c):\n                nxt.append((r + 1, c, 0)); nxt.append((r, c, 1))"),
         ("            if free(r, c + 1) and free(r + 1, c + 1):\n                nxt.append((r, c + 1, 1)); nxt.append((r, c, 0))", "            if free(r, c + 1) and free(r + 1, c + 1):\n                nxt.append((r, c + 1, 1))")]))

P.append(dict(id="vhard_099", entry="kth_in_mult_table", prompt=r'''def kth_in_mult_table(m: int, n: int, k: int) -> int:
    """The m x n multiplication table holds i * j for 1 <= i <= m, 1 <= j <= n (m, n up to 30_000). Return its k-th
    smallest entry (1 <= k <= m * n), counting repeated values separately. Building the table is too slow.
    >>> kth_in_mult_table(3, 3, 5)
    3
    >>> kth_in_mult_table(2, 3, 6)
    6
    """
''', solution=r'''    lo, hi = 1, m * n
    while lo < hi:
        mid = (lo + hi) // 2
        if sum(min(n, mid // i) for i in range(1, m + 1)) >= k:
            hi = mid
        else:
            lo = mid + 1
    return lo
''', tests=["(3, 3, 5)", "(2, 3, 6)", "(1, 1, 1)", "(1, 10, 7)", "(10, 1, 7)", "(9, 9, 81)", "(30000, 30000, 1)", "(30000, 30000, 900000000)", "(30000, 29999, 123456789)", "(45, 12, 471)"],
time_mult=3,
mutants=[("if sum(min(n, mid // i) for i in range(1, m + 1)) >= k:", "if sum(min(n, mid // i) for i in range(1, m + 1)) > k:"), ("min(n, mid // i)", "mid // i")]))

P.append(dict(id="vhard_100", entry="max_score_paths", prompt=r'''from typing import List


def max_score_paths(board: List[str]) -> List[int]:
    """board is a square of characters: 'E' at the top-left, 'S' at the bottom-right, digits 1-9 elsewhere or 'X' for an
    obstacle. Starting at S, move up, left or diagonally up-left onto non-obstacle cells until reaching E, collecting the
    digits passed. Return [largest collectable sum, number of paths achieving it modulo 1_000_000_007], or [0, 0] if E
    cannot be reached.
    >>> max_score_paths(["E23", "2X2", "12S"])
    [7, 1]
    >>> max_score_paths(["E12", "1X1", "21S"])
    [4, 2]
    """
''', solution=r'''    n = len(board); MOD = 10 ** 9 + 7
    score = [[-1] * n for _ in range(n)]; ways = [[0] * n for _ in range(n)]
    score[n - 1][n - 1] = 0; ways[n - 1][n - 1] = 1
    for r in range(n - 1, -1, -1):
        for c in range(n - 1, -1, -1):
            if (r, c) == (n - 1, n - 1) or board[r][c] == "X":
                continue
            best = -1; cnt = 0
            for dr, dc in ((1, 0), (0, 1), (1, 1)):
                rr, cc = r + dr, c + dc
                if rr < n and cc < n and score[rr][cc] >= 0:
                    if score[rr][cc] > best:
                        best, cnt = score[rr][cc], ways[rr][cc]
                    elif score[rr][cc] == best:
                        cnt = (cnt + ways[rr][cc]) % MOD
            if best >= 0:
                score[r][c] = best + (0 if board[r][c] in "ES" else int(board[r][c])); ways[r][c] = cnt
    return [score[0][0], ways[0][0]] if score[0][0] >= 0 else [0, 0]
''', tests=["(['E23', '2X2', '12S'],)", "(['E12', '1X1', '21S'],)", "(['E11', 'XXX', '11S'],)", "(['ES', 'XX'],)", "(['EX', 'XS'],)", "(['E1', '1S'],)",
            "(['E' + '1' * 39] + ['1' * 40] * 38 + ['1' * 39 + 'S'],)", "(['E' + ''.join(str((r * 3 + c) % 9 + 1) if (r * c) % 7 != 3 else 'X' for c in range(1, 12)) if r == 0 else ''.join(str((r * 3 + c) % 9 + 1) if (r * c) % 7 != 3 else 'X' for c in range(12)) if r < 11 else ''.join(str((r * 3 + c) % 9 + 1) for c in range(11)) + 'S' for r in range(12)],)"],
mutants=[("cnt = (cnt + ways[rr][cc]) % MOD", "cnt = cnt + 1"), ("best, cnt = score[rr][cc], ways[rr][cc]", "best, cnt = score[rr][cc], 1"), ("for dr, dc in ((1, 0), (0, 1), (1, 1)):", "for dr, dc in ((1, 0), (0, 1)):")]))
