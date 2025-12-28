"""
Tic Tac Toe helper functions using minimax to pick the best move.
"""

import math
import copy

X = "X"
O = "O"
EMPTY = None


def initial_state():
    """
    Return starting board with all cells empty.
    """
    
    return [[EMPTY] * 3 for _ in range(3)]


def player(board):
    """
    Return which player moves next based on counts.
    """
    x_moves = sum(row.count(X) for row in board)
    o_moves = sum(row.count(O) for row in board)
    return X if x_moves == o_moves else O


def actions(board):
    """
    Return set of all empty positions (i, j) on the board.
    """
    available = set()
    for i in range(3):
        for j in range(3):
            if board[i][j] == EMPTY:
                available.add((i, j))
    return available


def result(board, move):
    """
    Return a new board after applying move (i, j); raise error if occupied.
    """
    i, j = move
    if board[i][j] != EMPTY:
        raise ValueError("Invalid move: cell is not empty.")
    
    new_board = copy.deepcopy(board)
    new_board[i][j] = player(board)
    return new_board


def winner(board):
    """
    Return winning player's symbol if three in a row exist, else None.
    """
    for i in range(3):
        # rows and columns
        if board[i][0] == board[i][1] == board[i][2] != EMPTY:
            return board[i][0]
        if board[0][i] == board[1][i] == board[2][i] != EMPTY:
            return board[0][i]

    # diagonals
    if board[0][0] == board[1][1] == board[2][2] != EMPTY:
        return board[0][0]
    if board[0][2] == board[1][1] == board[2][0] != EMPTY:
        return board[0][2]
    return None


def terminal(board):
    """
    Return True when someone has won or no empty cells remain.
    """
    if winner(board) is not None:
        return True
    for row in board:
        if EMPTY in row:
            return False
    return True


def utility(board):
    """
    Return 1 for X win, -1 for O win, or 0 for draw/no win.
    """
    win = winner(board)
    if win == X:
        return 1
    elif win == O:
        return -1
    return 0


def minimax(board):
    """
    Return the optimal action for the current player using minimax search.
    """
    if terminal(board):
        return None

    turn = player(board)

    def max_value(state):
        if terminal(state):
            return utility(state), None

        best_score = -math.inf
        best_move = None

        for move in actions(state):
            score, _ = min_value(result(state, move))
            if score > best_score:
                best_score = score
                best_move = move

        return best_score, best_move

    def min_value(state):
        if terminal(state):
            return utility(state), None

        best_score = math.inf
        best_move = None

        for move in actions(state):
            score, _ = max_value(result(state, move))
            if score < best_score:
                best_score = score
                best_move = move

        return best_score, best_move

    return max_value(board)[1] if turn == X else min_value(board)[1]
