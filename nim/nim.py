"""
Play Nim and train a simple Q-learning agent to pick moves.
"""

import math
import random
import time


class Nim():

    def __init__(self, initial=[1, 3, 5, 7]):
        """
        Initialize piles, current player, and winner flag.
        """
        self.piles = initial.copy()
        self.player = 0
        self.winner = None

    @classmethod
    def available_actions(cls, piles):
        """
        Return all actions (i, j) that remove j items from pile i.
        """
        actions = set()
        for i, pile in enumerate(piles):
            for j in range(1, pile + 1):
                actions.add((i, j))
        return actions

    @classmethod
    def other_player(cls, player):
        """
        Return the opposing player id (0 or 1).
        """
        return 0 if player == 1 else 1

    def switch_player(self):
        """
        Toggle `self.player` to the other side.
        """
        self.player = Nim.other_player(self.player)

    def move(self, action):
        """
        Apply move `(i, j)` for the current player.
        """
        pile, count = action

        # Check for errors
        if self.winner is not None:
            raise Exception("Game already won")
        elif pile < 0 or pile >= len(self.piles):
            raise Exception("Invalid pile")
        elif count < 1 or count > self.piles[pile]:
            raise Exception("Invalid number of objects")

        # Update pile
        self.piles[pile] -= count
        self.switch_player()

        # Check for a winner
        if all(pile == 0 for pile in self.piles):
            self.winner = self.player


class NimAI():

    def __init__(self, alpha=0.5, epsilon=0.1):
        """
        Initialize Q-learning store and parameters.
        """
        self.q = dict()
        self.alpha = alpha
        self.epsilon = epsilon

    def update(self, old_state, action, new_state, reward):
        """
        Update Q-value after moving from old_state to new_state with reward.
        """
        old = self.get_q_value(old_state, action)
        best_future = self.best_future_reward(new_state)
        self.update_q_value(old_state, action, old, reward, best_future)

    def get_q_value(self, state, action):
        """
        Return stored Q-value for (state, action) or 0 if unseen.
        """
        key = (tuple(state), action)
        if key in self.q:
            return self.q[key]
        return 0

    def update_q_value(self, state, action, old_q, reward, future_rewards):
        """
        Apply Q-learning update rule for a single (state, action).
        """
        new_estimate = reward + future_rewards
        updated = old_q + self.alpha * (new_estimate - old_q)
        self.q[(tuple(state), action)] = updated

    def best_future_reward(self, state):
        """
        Return the highest Q-value over available actions from `state`.
        """
        actions = Nim.available_actions(state)
        if not actions:
            return 0
        
        best = None
        for action in actions:
            q = self.get_q_value(state, action)
            if best is None or q > best:
                best = q

        return best if best is not None else 0

    def choose_action(self, state, epsilon=True):
        """
        Choose an action using greedy or epsilon-greedy strategy.
        """
        actions = list(Nim.available_actions(state))
        if not actions:
            return None

        best_action = None
        best_q = None

        for action in actions:
            q = self.get_q_value(state, action)
            if best_q is None or q > best_q:
                best_q = q
                best_action = action

        if not epsilon:
            return best_action

        if random.random() < self.epsilon:
            return random.choice(actions)

        return best_action


def train(n):
    """
    Train the AI by self-play for n games.
    """

    player = NimAI()

    # Play n games
    for i in range(n):
        print(f"Playing training game {i + 1}")
        game = Nim()

        # Keep track of last move made by either player
        last = {
            0: {"state": None, "action": None},
            1: {"state": None, "action": None}
        }

        # Game loop
        while True:

            # Keep track of current state and action
            state = game.piles.copy()
            action = player.choose_action(game.piles)

            # Keep track of last state and action
            last[game.player]["state"] = state
            last[game.player]["action"] = action

            # Make move
            game.move(action)
            new_state = game.piles.copy()

            # When game is over, update Q values with rewards
            if game.winner is not None:
                player.update(state, action, new_state, -1)
                player.update(
                    last[game.player]["state"],
                    last[game.player]["action"],
                    new_state,
                    1
                )
                break

            # If game is continuing, no rewards yet
            elif last[game.player]["state"] is not None:
                player.update(
                    last[game.player]["state"],
                    last[game.player]["action"],
                    new_state,
                    0
                )

    print("Done training")

    # Return the trained AI
    return player


def play(ai, human_player=None):
    """
    Play a human game against the AI. Optionally set who moves first.
    """

    # If no player order set, choose human's order randomly
    if human_player is None:
        human_player = random.randint(0, 1)

    # Create new game
    game = Nim()

    # Game loop
    while True:

        # Print contents of piles
        print()
        print("Piles:")
        for i, pile in enumerate(game.piles):
            print(f"Pile {i}: {pile}")
        print()

        # Compute available actions
        available_actions = Nim.available_actions(game.piles)
        time.sleep(1)

        # Let human make a move
        if game.player == human_player:
            print("Your Turn")
            while True:
                pile = int(input("Choose Pile: "))
                count = int(input("Choose Count: "))
                if (pile, count) in available_actions:
                    break
                print("Invalid move, try again.")

        # Have AI make a move
        else:
            print("AI's Turn")
            pile, count = ai.choose_action(game.piles, epsilon=False)
            print(f"AI chose to take {count} from pile {pile}.")

        # Make move
        game.move((pile, count))

        # Check for winner
        if game.winner is not None:
            print()
            print("GAME OVER")
            winner = "Human" if game.winner == human_player else "AI"
            print(f"Winner is {winner}")
            return
