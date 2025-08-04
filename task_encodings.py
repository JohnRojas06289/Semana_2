from pathless_tree_search import PathlessTreeSearch, encode_problem
import numpy as np


def get_tree_search_for_sudoku(sudoku):
    """
    Prepares a tree search to solve a Sudoku puzzle.

    Args:
        sudoku (np.ndarray): 9x9 numpy array representing the Sudoku board.

    Returns:
        tuple: (PathlessTreeSearch, decoder)
            - search: Search object for solving the Sudoku.
            - decoder: Function to decode final node to 9x9 board.
    """
    # Find empty cells (zeros)
    empty_cells = []
    for i in range(9):
        for j in range(9):
            if sudoku[i, j] == 0:
                empty_cells.append((i, j))
    
    # Create domains - each empty cell can have values 1-9
    domains = {cell: list(range(1, 10)) for cell in empty_cells}
    
    def constraints(assignment):
        """Check if partial assignment satisfies Sudoku rules"""
        # Create a copy of the original board
        board = sudoku.copy()
        
        # Fill in the assigned values
        for (row, col), value in assignment.items():
            board[row, col] = value
        
        # Check row, column, and 3x3 box constraints for assigned cells
        for (row, col), value in assignment.items():
            # Check row
            row_values = [board[row, c] for c in range(9) if board[row, c] != 0]
            if len(row_values) != len(set(row_values)):
                return False
            
            # Check column
            col_values = [board[r, col] for r in range(9) if board[r, col] != 0]
            if len(col_values) != len(set(col_values)):
                return False
            
            # Check 3x3 box
            box_row, box_col = 3 * (row // 3), 3 * (col // 3)
            box_values = []
            for r in range(box_row, box_row + 3):
                for c in range(box_col, box_col + 3):
                    if board[r, c] != 0:
                        box_values.append(board[r, c])
            if len(box_values) != len(set(box_values)):
                return False
        
        return True
    
    search = encode_problem(domains, constraints)
    
    def decoder(node):
        """Convert final assignment to 9x9 board"""
        result = sudoku.copy()
        for (row, col), value in node.items():
            result[row, col] = value
        return result
    
    return search, decoder


def get_tree_search_for_jobshop(jobshop):
    """
    Encodes a Job Shop Scheduling problem as a tree search.

    Args:
        jobshop (tuple): A tuple (m, d) where:
            - m (int): Number of machines.
            - d (list): List of job durations.

    Returns:
        tuple: (PathlessTreeSearch, decoder)
            - search: Search object for solving the job shop.
            - decoder: Function to decode final node into job-machine assignments.
    """
    m, d = jobshop
    num_jobs = len(d)
    
    # Each job can be assigned to any machine (0 to m-1)
    domains = {i: list(range(m)) for i in range(num_jobs)}
    
    def constraints(assignment):
        """All partial assignments are valid for job shop"""
        return True
    
    def better(assignment1, assignment2):
        """Compare two full assignments - prefer lower makespan"""
        makespan1 = calculate_makespan(assignment1, d, m)
        makespan2 = calculate_makespan(assignment2, d, m)
        return makespan1 < makespan2
    
    search = encode_problem(domains, constraints, better)
    
    def decoder(node):
        """Convert assignment dict to list of machine assignments"""
        return [node[i] for i in range(num_jobs)]
    
    return search, decoder


def calculate_makespan(assignment, durations, num_machines):
    """Calculate the makespan (total time) for a job assignment"""
    machine_times = [0] * num_machines
    
    for job, machine in assignment.items():
        machine_times[machine] += durations[job]
    
    return max(machine_times)


def get_tree_search_for_connect_4(opponent):
    """
    Creates a tree search object to find a winning strategy for Connect-4.

    Args:
        opponent (Callable): Function mapping state to opponent's move.

    Returns:
        tuple: (PathlessTreeSearch, decoder)
            - search: Search object to solve the game.
            - decoder: Function to extract yellow player's move sequence.
    """
    try:
        from connect4.connect_state import ConnectState
    except ImportError:
        # Fallback implementation
        class ConnectState:
            def __init__(self):
                self.board = [[0 for _ in range(7)] for _ in range(6)]
                self.turn = 1  # 1 for yellow, -1 for red
                self.moves = []
            
            def copy(self):
                new_state = ConnectState()
                new_state.board = [row[:] for row in self.board]
                new_state.turn = self.turn
                new_state.moves = self.moves[:]
                return new_state
            
            def is_valid_move(self, col):
                return 0 <= col < 7 and self.board[0][col] == 0
            
            def make_move(self, col):
                for row in range(5, -1, -1):
                    if self.board[row][col] == 0:
                        self.board[row][col] = self.turn
                        self.moves.append(col)
                        self.turn *= -1
                        break
            
            def is_winner(self, player):
                # Check horizontal, vertical, and diagonal wins
                directions = [(0,1), (1,0), (1,1), (1,-1)]
                for row in range(6):
                    for col in range(7):
                        if self.board[row][col] == player:
                            for dr, dc in directions:
                                count = 1
                                r, c = row + dr, col + dc
                                while 0 <= r < 6 and 0 <= c < 7 and self.board[r][c] == player:
                                    count += 1
                                    r, c = r + dr, c + dc
                                if count >= 4:
                                    return True
                return False
            
            def is_terminal(self):
                return self.is_winner(1) or self.is_winner(-1) or all(self.board[0][c] != 0 for c in range(7))
    
    def succ(state):
        """Generate successor states"""
        if state.is_terminal():
            return []
        
        successors = []
        
        if state.turn == 1:  # Yellow player's turn
            for col in range(7):
                if state.is_valid_move(col):
                    new_state = state.copy()
                    new_state.make_move(col)
                    
                    # If game is not terminal, let opponent play
                    if not new_state.is_terminal():
                        opp_move = opponent(new_state)
                        if new_state.is_valid_move(opp_move):
                            new_state.make_move(opp_move)
                    
                    successors.append(new_state)
        
        return successors
    
    def goal(state):
        """Yellow player wins"""
        return state.is_winner(1)
    
    initial_state = ConnectState()
    
    # If opponent starts, make their first move
    if hasattr(opponent, '__call__'):
        first_move = opponent(initial_state)
        if initial_state.is_valid_move(first_move):
            initial_state.make_move(first_move)
    
    search = PathlessTreeSearch(initial_state, succ, goal, order="dfs")
    
    def decoder(node):
        """Extract yellow player's moves (every other move starting from appropriate position)"""
        yellow_moves = []
        start_idx = 1 if node.moves and len(node.moves) > 0 else 0
        for i in range(start_idx, len(node.moves), 2):
            yellow_moves.append(node.moves[i])
        return yellow_moves
    
    return search, decoder


def get_tree_search_for_tour_planning(distances, from_index, to_index):
    """
    Encodes a tour planning problem as a tree search.

    Args:
        distances (np.ndarray): Adjacency matrix of distances between cities.
        from_index (int): Starting city index.
        to_index (int): Target city index.

    Returns:
        tuple: (PathlessTreeSearch, decoder)
            - search: Search object to solve the tour planning problem.
            - decoder: Function that returns the full path of the tour.
    """
    n_cities = len(distances)
    
    def succ(state):
        """Generate successor states"""
        current_city, visited, total_distance, path = state
        
        # If we've reached the destination, no more successors
        if current_city == to_index:
            return []
        
        successors = []
        for next_city in range(n_cities):
            if (next_city not in visited and 
                distances[current_city][next_city] > 0):  # 0 means no route
                
                new_visited = visited | {next_city}
                new_distance = total_distance + distances[current_city][next_city]
                new_path = path + [next_city]
                
                successors.append((next_city, new_visited, new_distance, new_path))
        
        return successors
    
    def goal(state):
        """Goal is reaching the destination"""
        current_city, visited, total_distance, path = state
        return current_city == to_index
    
    def better(state1, state2):
        """Prefer shorter total distance"""
        return state1[2] < state2[2]  # Compare total distances
    
    # Initial state: (current_city, visited_set, total_distance, path)
    initial_state = (from_index, {from_index}, 0, [from_index])
    
    search = PathlessTreeSearch(initial_state, succ, goal, better, "dfs")
    
    def decoder(node):
        """Extract the path from the final state"""
        current_city, visited, total_distance, path = node
        return path
    
    return search, decoder