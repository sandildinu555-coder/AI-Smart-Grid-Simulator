"""Power lines as a graph.

Nodes are buildings and junctions (points where lines meet).
Edges are power lines. The graph is undirected: power can flow either way.

Stored as a plain adjacency dict, {node_id: set of neighbour ids}, so the
whole structure is visible and there is no library to learn.

Engine side: never imports Pygame.
"""

from collections import deque


class PowerNetwork:
    def __init__(self):
        self._neighbours = {}   # node_id -> set of node_ids
        self._lines = []        # (a, b) in the order they were added
        self.positions = {}     # node_id -> (col, row) in tiles, for drawing

    # ------------------------------------------------------------------
    # Building the graph
    # ------------------------------------------------------------------

    def add_node(self, node_id, position):
        if node_id in self._neighbours:
            raise ValueError(f"Duplicate network node: {node_id!r}")

        self._neighbours[node_id] = set()
        self.positions[node_id] = (float(position[0]), float(position[1]))

    def add_line(self, a, b):
        for node in (a, b):
            if node not in self._neighbours:
                raise ValueError(f"Power line uses unknown node: {node!r}")

        if a == b:
            raise ValueError(f"Power line from {a!r} to itself")

        if b in self._neighbours[a]:
            raise ValueError(f"Duplicate power line: {a!r} - {b!r}")

        self._neighbours[a].add(b)
        self._neighbours[b].add(a)
        self._lines.append((a, b))

    # ------------------------------------------------------------------
    # Reading the graph
    # ------------------------------------------------------------------

    @property
    def nodes(self):
        return list(self._neighbours)

    @property
    def lines(self):
        return list(self._lines)

    def neighbours(self, node_id):
        return frozenset(self._neighbours[node_id])

    def reachable_from(self, start, open_lines=()):
        """Return every node connected to `start`.

        open_lines: lines that are switched off (e.g. isolated after a fault),
        given as (a, b) pairs in either order. Power cannot cross them.

        This answers "which buildings still have power if line X is cut?"
        Breadth-first search: visit the start, then its neighbours, then theirs.
        """
        if start not in self._neighbours:
            raise ValueError(f"Unknown node: {start!r}")

        cut = {frozenset(line) for line in open_lines}

        seen = {start}
        queue = deque([start])

        while queue:
            node = queue.popleft()

            for neighbour in self._neighbours[node]:
                if frozenset((node, neighbour)) in cut:
                    continue

                if neighbour not in seen:
                    seen.add(neighbour)
                    queue.append(neighbour)

        return seen

    def is_radial(self, root):
        """True if the network is a tree: one path from `root` to every node.

        A connected graph with N nodes is a tree exactly when it has N - 1 lines.
        """
        everything_connected = len(self.reachable_from(root)) == len(self._neighbours)
        return everything_connected and len(self._lines) == len(self._neighbours) - 1
