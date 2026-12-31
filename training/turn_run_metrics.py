"""Telemetry for consecutive rotations of player turns, not a reward."""

from dataclasses import dataclass


@dataclass
class TurnRunMetrics:
    """Count only fully observed turns that actually hand off to the next seat.

    A claimless turn may still be valuable setup. All-Move means at least two
    paid actions and every paid action was a normal Move; free responses and
    marker interactions do not become paid Moves.
    """

    eligible: bool
    paid: int = 0
    moves: int = 0
    claims: int = 0
    observed: int = 0
    claimless: int = 0
    all_move: int = 0
    longest_claimless: int = 0
    longest_all_move: int = 0

    def record(self, *, move=False, claim=False):
        self.paid += 1
        self.moves += int(move)
        self.claims += int(claim)

    def handoff(self):
        if self.eligible:
            self.observed += 1
            self.claimless = self.claimless + 1 if not self.claims else 0
            self.all_move = self.all_move + 1 if self.paid >= 2 and self.moves == self.paid else 0
            self.longest_claimless = max(self.longest_claimless, self.claimless)
            self.longest_all_move = max(self.longest_all_move, self.all_move)
        else:
            self.claimless = self.all_move = 0
        self.eligible = True
        self.paid = self.moves = self.claims = 0

    def summary(self):
        return self.observed, self.longest_claimless, self.longest_all_move
