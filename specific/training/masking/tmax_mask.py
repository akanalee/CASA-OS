"""Maximum waiting-time mask."""


class TmaxMaskBuilder:

    def __init__(self, constraints, depth=2, time_budget_ms=10):
        self.constraints = self._build_constraint_graph(constraints)
        self.depth = depth
        self.time_budget = time_budget_ms / 1000
        self.cache = {}

    def _build_constraint_graph(self, constraints):
        graph = {}
        for A, B, Tmax in constraints:
            if A not in graph:
                graph[A] = []
            graph[A].append((B, Tmax))
        return graph
