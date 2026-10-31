"""
Treino do bot de truco via self-play com MaskablePPO (sb3-contrib).

Fase 1 (aquecimento): treina contra o bot heurístico, pra sair do zero mais rápido
  (contra oponente puramente aleatório ou contra si mesmo do zero, o sinal de
  recompensa é fraco demais no início e o treino patina).

Fase 2 (self-play): a cada ciclo, salva um snapshot do modelo atual numa pool e
  passa a treinar contra oponentes sorteados dessa pool (mistura de recentes e
  antigos, mais uma fatia do heurístico) pra não ficar preso numa estratégia só.

Uso:
  python3 train_selfplay.py --warmup-steps 20000 --cycles 10 --steps-per-cycle 20000

Rode com valores bem maiores (centenas de milhares a milhões de steps) pra sair
um bot competente de verdade. Os defaults aqui são só pra um teste rápido.
"""

import argparse
import math
import os
import random

from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.monitor import Monitor

from truco_env import TrucoSelfPlayEnv
from opponents import HeuristicOpponent, RandomOpponent, RLOpponent


def mask_fn(env):
    return env.action_masks()


def make_env(opponent_policy, log_dir=None):
    env = TrucoSelfPlayEnv(opponent_policy=opponent_policy)
    env = ActionMasker(env, mask_fn)
    if log_dir:
        env = Monitor(env, log_dir)
    return env


def win_rate_ci(wins, n, z=1.96):
    """
    Wilson score interval for a win rate. A point estimate on its own is not
    reportable here: over 200 matches the 95% interval is about +-7 points, so a
    55% result is not distinguishable from a coin flip and saying "55%" invites
    a conclusion the sample does not support.
    """
    if n == 0:
        return 0.0, 0.0, 0.0
    p = wins / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def evaluate(model, opponent_factory, n_episodes=200, seed_base=10_000):
    """
    Win rate against a fresh opponent, with the starting seat alternated.

    Two things were wrong before. The agent always started the first hand, so
    the number mixed skill with the advantage of going first; and the heuristic
    drew from the global RNG, so the same match seeds gave different results on
    every run. opponent_factory builds a seeded opponent per episode, and half
    the episodes start with the opponent instead.

    Returns (win_rate, ci_low, ci_high).
    """
    wins = 0
    for ep in range(n_episodes):
        first = ep % 2  # half the matches are started by the opponent
        env = TrucoSelfPlayEnv(opponent_policy=opponent_factory(ep), first_player=first)
        obs, info = env.reset(seed=seed_base + ep)
        done = False
        while not done:
            action, _ = model.predict(
                obs, action_masks=info["action_mask"], deterministic=True
            )
            obs, _, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated
        if env.match.winner == 0:
            wins += 1
    return win_rate_ci(wins, n_episodes)


class PoolOpponent:
    """Sorteia, a cada reset de episódio, um oponente entre a pool de snapshots + heurístico."""

    def __init__(self, pool_models, heuristic_weight=0.15):
        self.pool_models = pool_models
        self.heuristic = HeuristicOpponent()
        self.heuristic_weight = heuristic_weight
        self._current = self.heuristic

    def act(self, match, player):
        return self._current.act(match, player)

    def on_episode_start(self):
        if self.pool_models and random.random() > self.heuristic_weight:
            model = random.choice(self.pool_models)
            self._current = RLOpponent(model)
        else:
            self._current = self.heuristic


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup-steps", type=int, default=20_000)
    parser.add_argument("--cycles", type=int, default=5)
    parser.add_argument("--steps-per-cycle", type=int, default=20_000)
    parser.add_argument("--pool-size", type=int, default=6)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--out-dir", type=str, default="checkpoints")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("== Fase 1: aquecimento contra bot heurístico ==")
    heuristic = HeuristicOpponent()
    env = make_env(heuristic)
    model = MaskablePPO("MlpPolicy", env, verbose=1, seed=args.seed)
    model.learn(total_timesteps=args.warmup_steps)

    rate, lo, hi = evaluate(
        model, lambda ep: HeuristicOpponent(seed=ep), n_episodes=args.eval_episodes
    )
    print(f"[aquecimento] vitórias vs heurístico: {rate:.1%} (95% CI {lo:.1%}–{hi:.1%})")

    ckpt_path = os.path.join(args.out_dir, "gen_0.zip")
    model.save(ckpt_path)
    pool = [MaskablePPO.load(ckpt_path)]

    print("== Fase 2: self-play ==")
    for cycle in range(1, args.cycles + 1):
        pool_opp = PoolOpponent(pool)
        env = TrucoSelfPlayEnv(opponent_policy=pool_opp)
        env = ActionMasker(env, mask_fn)

        model.set_env(env)
        model.learn(total_timesteps=args.steps_per_cycle, reset_num_timesteps=False)

        rate, lo, hi = evaluate(
            model, lambda ep: HeuristicOpponent(seed=ep), n_episodes=args.eval_episodes
        )
        print(f"[self-play ciclo {cycle}] vitórias vs heurístico: "
              f"{rate:.1%} (95% CI {lo:.1%}–{hi:.1%})")

        ckpt_path = os.path.join(args.out_dir, f"gen_{cycle}.zip")
        model.save(ckpt_path)
        pool.append(MaskablePPO.load(ckpt_path))
        if len(pool) > args.pool_size:
            pool.pop(0)

    final_path = os.path.join(args.out_dir, "final.zip")
    model.save(final_path)
    print(f"Modelo final salvo em {final_path}")


if __name__ == "__main__":
    main()