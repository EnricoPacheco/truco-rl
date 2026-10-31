"""
Baselines that need no trained model and no torch.

Before claiming an RL agent learned anything, the floor has to be known: how
often does the heuristic beat a random player, and how often does a random
player beat another random player? Those two numbers are what a reported agent
win rate has to be read against. The project had no such reference.

    python baseline.py --episodes 500
"""

import argparse
import math

from opponents import HeuristicOpponent, RandomOpponent
from truco_engine import TrucoMatch


def win_rate_ci(wins, n, z=1.96):
    """Wilson score interval. A point estimate alone is not reportable at this sample size."""
    if n == 0:
        return 0.0, 0.0, 0.0
    p = wins / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def play_match(policy_a, policy_b, seed, first=0, max_steps=4000):
    """One match to 12 points. policy_a is player 0. `first` starts the first hand."""
    match = TrucoMatch(seed=seed)
    match.dealer_first = first
    match.leader = first
    match.turn = first
    policies = {0: policy_a, 1: policy_b}

    for _ in range(max_steps):
        if match.match_over:
            return match.winner
        actor = match.current_actor()
        if actor is None:
            match.advance()
            continue
        match.step(actor, policies[actor].act(match, actor))
    raise RuntimeError("match did not terminate")


def head_to_head(build_a, build_b, episodes, label):
    wins = 0
    for ep in range(episodes):
        # Alternate who starts, so the result measures the policies and not the
        # advantage of leading the first hand.
        if play_match(build_a(ep), build_b(ep), seed=20_000 + ep, first=ep % 2) == 0:
            wins += 1
    rate, lo, hi = win_rate_ci(wins, episodes)
    print(f"{label:34s} {rate:6.1%}   95% CI {lo:5.1%} – {hi:5.1%}   (n={episodes})")
    return rate, lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=500)
    args = ap.parse_args()

    print(f"Matches to 12 points, starting seat alternated, seeded.\n")
    print(f"{'matchup':34s} {'win rate':>8s}")
    print("-" * 72)
    head_to_head(lambda e: HeuristicOpponent(seed=e), lambda e: RandomOpponent(seed=1000 + e),
                 args.episodes, "heuristic vs random")
    head_to_head(lambda e: RandomOpponent(seed=e), lambda e: RandomOpponent(seed=1000 + e),
                 args.episodes, "random vs random (sanity check)")
    head_to_head(lambda e: HeuristicOpponent(seed=e), lambda e: HeuristicOpponent(seed=1000 + e),
                 args.episodes, "heuristic vs heuristic (sanity check)")
    print("-" * 72)
    print("The two sanity checks should straddle 50%. A trained agent is only")
    print("interesting above the heuristic's interval against random.")


if __name__ == "__main__":
    main()
