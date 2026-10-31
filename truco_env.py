import numpy as np
import gymnasium as gym
from gymnasium import spaces

from truco_engine import TrucoMatch
from encoding import encode_obs, encode_action_mask, OBS_DIM


class TrucoSelfPlayEnv(gym.Env):
    """
    O agente treinado é sempre o jogador 0. O jogador 1 (adversário) é decidido
    por opponent_policy.act(match, player) -> int, trocável entre episódios
    (heurístico no aquecimento, depois snapshots do próprio modelo no self-play).

    Um episódio = uma partida inteira (até 12 pontos), não só uma mao.
    Recompensa = diferença de pontos ganhos a cada troca (shaping) + bônus final de +-1.
    """

    metadata = {"render_modes": []}

    def __init__(self, opponent_policy, first_player=0):
        super().__init__()
        self.opponent_policy = opponent_policy
        # Quem comeca a primeira mao. Avaliar sempre com first_player=0 mede
        # habilidade mais a vantagem de comecar; alternar remove esse vies.
        self.first_player = first_player
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(6)
        self.match = None

    def set_opponent(self, opponent_policy):
        self.opponent_policy = opponent_policy

    def action_masks(self):
        return encode_action_mask(self.match, 0)

    def _advance_if_needed(self):
        if self.match.hand_done and not self.match.match_over:
            self.match.advance()

    def _run_opponent_until_agent_or_end(self):
        while (not self.match.match_over) and self.match.current_actor() == 1:
            a1 = self.opponent_policy.act(self.match, 1)
            self.match.step(1, a1)
            self._advance_if_needed()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if hasattr(self.opponent_policy, "on_episode_start"):
            self.opponent_policy.on_episode_start()
        self.match = TrucoMatch(seed=seed)
        if self.first_player:
            self.match.dealer_first = self.first_player
            self.match.leader = self.first_player
            self.match.turn = self.first_player
        self._run_opponent_until_agent_or_end()
        obs = encode_obs(self.match, 0)
        info = {"action_mask": encode_action_mask(self.match, 0)}
        return obs, info

    def step(self, action):
        prev_scores = list(self.match.scores)

        self.match.step(0, int(action))
        self._advance_if_needed()
        if not self.match.match_over:
            self._run_opponent_until_agent_or_end()

        d0 = self.match.scores[0] - prev_scores[0]
        d1 = self.match.scores[1] - prev_scores[1]
        reward = (d0 - d1) / 12.0

        terminated = self.match.match_over
        if terminated:
            reward += 1.0 if self.match.winner == 0 else -1.0

        obs = encode_obs(self.match, 0)
        mask = encode_action_mask(self.match, 0)
        info = {"action_mask": mask}
        return obs, reward, terminated, False, info