"""
Políticas de oponente com interface comum: act(match, player) -> int (ação válida).
Usadas tanto pra popular o ambiente de treino quanto pra avaliar o modelo treinado.
"""

import random

from truco_engine import strength, avg_strength


class RandomOpponent:
    """Joga qualquer ação válida ao acaso. Bom só pra sanity check, é fraco demais pra treinar contra."""

    def __init__(self, seed=None):
        self._rng = random.Random(seed)

    def act(self, match, player):
        return self._rng.choice(sorted(match.valid_actions(player)))


class HeuristicOpponent:
    """
    Mesma lógica do bot da interface web:
    - ao liderar, joga carta de força mediana
    - ao responder, joga a carta mais fraca que ainda vence, ou sacrifica a mais fraca se não dá pra vencer
    - pede truco só com mao forte, aceita/aumenta/corre conforme força média da mão
    Serve de piso pra avaliar se o modelo treinado está realmente aprendendo alguma coisa.
    """

    def __init__(self, seed=None):
        # Own RNG instead of the global one: with the global `random`, two runs
        # of evaluate() with identical match seeds still diverged, so win rates
        # were not reproducible.
        self._rng = random.Random(seed)

    def act(self, match, player):
        valid = match.valid_actions(player)

        if match.truco_state == "awaiting" and match.awaiting_player == player:
            avg = avg_strength(match.hands[player], match.manilha_rank)
            roll = self._rng.random()
            if avg >= 8 and 3 in valid and roll < 0.3:
                return 3
            if avg >= 4.5 or roll < 0.55:
                return 4
            return 5

        if match.mesa[0] is None and match.mesa[1] is None:
            if 3 in valid and match.stake == 1:
                avg = avg_strength(match.hands[player], match.manilha_rank)
                if avg >= 7 and self._rng.random() < 0.4:
                    return 3
            hand = match.hands[player]
            order = sorted(range(len(hand)), key=lambda i: strength(hand[i], match.manilha_rank))
            return order[len(order) // 2]

        opp = 1 - player
        opp_card = match.mesa[opp]
        opp_s = strength(opp_card, match.manilha_rank)
        hand = match.hands[player]
        winners = [i for i in range(len(hand)) if strength(hand[i], match.manilha_rank) > opp_s]
        if winners:
            winners.sort(key=lambda i: strength(hand[i], match.manilha_rank))
            return winners[0]
        order = sorted(range(len(hand)), key=lambda i: strength(hand[i], match.manilha_rank))
        return order[0]


class RLOpponent:
    """Envolve um modelo MaskablePPO (treinado ou snapshot antigo) pra atuar como adversário no self-play."""

    def __init__(self, model):
        self.model = model

    def act(self, match, player):
        from encoding import encode_obs, encode_action_mask

        obs = encode_obs(match, player)
        mask = encode_action_mask(match, player)
        action, _ = self.model.predict(obs, action_masks=mask, deterministic=False)
        return int(action)