from collections import deque

class PathlessTreeSearch:
    """
    Implements a pathless tree search that supports BFS and DFS exploration.

    Attributes:
        order (str): Search order strategy ("bfs" or "dfs").
        best (Any): Best known solution found during the search.
        active (bool): True if the search can continue, False otherwise.
    """

    def __init__(self, n0, succ, goal, better=None, order="bfs"):
        """
        Initializes the search instance.

        Args:
            n0 (Any): Initial node in the search.
            succ (Callable): Function that returns successors of a node.
            goal (Callable): Function that returns True if a node is a goal.
            better (Callable, optional): Comparator that returns True if first arg is better.
            order (str): Exploration strategy ("bfs" or "dfs").
        """
        self.n0 = n0
        self.succ = succ
        self.goal = goal
        self.better = better
        self.order = order
        
        # Initialize search state
        self.reset()

    def reset(self):
        """
        Resets the search to its initial configuration.
        Useful for re-running the search from scratch.
        """
        if self.order == "bfs":
            self.open_nodes = deque([self.n0])
        else:  # dfs
            self.open_nodes = [self.n0]
        
        self._best = None
        
        # Check if initial node is a goal
        if self.goal(self.n0):
            self._best = self.n0

    def step(self):
        """
        Executes a single step in the tree search.

        Returns:
            bool: True if a new best solution is found; False otherwise.
        """
        if not self.active:
            return False
        
        # Get next node from open list
        if self.order == "bfs":
            current = self.open_nodes.popleft()
        else:  # dfs
            current = self.open_nodes.pop()
        
        found_better = False
        
        # Check if current node is a goal and potentially better
        if self.goal(current):
            if self._best is None:
                self._best = current
                found_better = True
            elif self.better is not None and self.better(current, self._best):
                self._best = current
                found_better = True
        
        # Generate and add successors
        successors = self.succ(current)
        if self.order == "bfs":
            self.open_nodes.extend(successors)
        else:  # dfs
            # For DFS, add in reverse order to maintain left-to-right exploration
            self.open_nodes.extend(reversed(successors))
        
        return found_better

    @property
    def active(self):
        """
        Indicates whether the search is still ongoing.

        Returns:
            bool: True if there are nodes left to explore.
        """
        return len(self.open_nodes) > 0

    @property
    def best(self):
        """
        Returns the current best solution.

        Returns:
            Any: The best node found so far.
        """
        return self._best


def encode_problem(domains, constraints, better=None):
    """
    Encodes a fixed-variable search problem as a tree search.

    Args:
        domains (dict): Mapping of variable names to domain lists.
        constraints (Callable): Function that returns True if partial assignment is valid.
        better (Callable, optional): Function that compares two full assignments.

    Returns:
        PathlessTreeSearch: Configured search object.
    """
    variables = list(domains.keys())
    
    def succ(assignment):
        """Generate successors by extending the assignment with one more variable"""
        if len(assignment) == len(variables):
            return []  # Full assignment, no successors
        
        next_var = variables[len(assignment)]
        successors = []
        
        for value in domains[next_var]:
            new_assignment = assignment.copy()
            new_assignment[next_var] = value
            
            # Check if this partial assignment satisfies constraints
            if constraints(new_assignment):
                successors.append(new_assignment)
        
        return successors
    
    def goal(assignment):
        """A goal is reached when all variables are assigned"""
        return len(assignment) == len(variables)
    
    # Initial node is empty assignment
    n0 = {}
    
    return PathlessTreeSearch(n0, succ, goal, better, "bfs")