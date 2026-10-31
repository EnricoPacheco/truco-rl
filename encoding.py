"""
Transforma o estado do TrucoMatch num vetor fixo (165 floats) pra rede neural,
e numa máscara booleana de 6 posições indicando quais ações são válidas agora.
Tudo é sempre codificado da perspectiva de "me" (o jogador que vai decidir),
então o mesmo código serve pro agente e pro adversário no self-play.
"""

import numpy as np

from truco_engine import RANKS, SUITS, strength

CARD_DIM = 16
OBS_DIM = 3 * CARD_DIM + 2 * CARD_DIM + 4 * CARD_DIM + len(RANKS) + 11
# mao(3) + mesa(2) + historico(2 vazas x 2 cartas) + manilha_onehot + escalares


def encode_card(card, manilha_rank):
    v = np.zeros(CARD_DIM, dtype=np.float32)
    if card is None:
        return v
    v[0] = strength(card, manilha_rank) / 13.0
    v[1] = 1.0 if card.rank == manilha_rank else 0.0
    v[2 + RANKS.index(card.rank)] = 1.0
    v[12 + SUITS.index(card.suit)] = 1.0
    return v


def encode_obs(match, me):
    opp = 1 - me
    parts = []

    hand = match.hands[me]
    for i in range(3):
        parts.append(encode_card(hand[i], match.manilha_rank) if i < len(hand) else np.zeros(CARD_DIM, dtype=np.float32))

    parts.append(encode_card(match.mesa[me], match.manilha_rank))
    parts.append(encode_card(match.mesa[opp], match.manilha_rank))

    prev = match.vazas[-2:]
    pad = 2 - len(prev)
    for _ in range(pad):
        parts.append(np.zeros(CARD_DIM, dtype=np.float32))
        parts.append(np.zeros(CARD_DIM, dtype=np.float32))
    for v in prev:
        parts.append(encode_card(v[me], match.manilha_rank))
        parts.append(encode_card(v[opp], match.manilha_rank))

    manilha_onehot = np.zeros(len(RANKS), dtype=np.float32)
    manilha_onehot[RANKS.index(match.manilha_rank)] = 1.0
    parts.append(manilha_onehot)

    truco_onehot = np.zeros(3, dtype=np.float32)
    if match.truco_state is None:
        truco_onehot[0] = 1.0
    elif match.awaiting_player == me:
        truco_onehot[1] = 1.0
    else:
        truco_onehot[2] = 1.0

    wins_me = sum(1 for v in match.vazas if v["winner"] == me) / 2.0
    wins_opp = sum(1 for v in match.vazas if v["winner"] == opp) / 2.0

    scalars = np.array(
        [
            match.stake / 12.0,
            match.scores[me] / 12.0,
            match.scores[opp] / 12.0,
            (match.pending_stake or 0) / 12.0,
            truco_onehot[0],
            truco_onehot[1],
            truco_onehot[2],
            1.0 if match.leader == me else 0.0,
            wins_me,
            wins_opp,
            len(match.vazas) / 3.0,
        ],
        dtype=np.float32,
    )
    parts.append(scalars)

    return np.concatenate(parts)


def encode_action_mask(match, me):
    mask = np.zeros(6, dtype=bool)
    for a in match.valid_actions(me):
        mask[a] = True
    return mask