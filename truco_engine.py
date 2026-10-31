"""
Motor de truco (2 jogadores, 1 baralho de 40 cartas). Regras implementadas:
- manilha = carta seguinte a vira, ordem de naipe ouros < espadas < copas < paus
- mao vencida por quem fizer 2 de 3 vazas (empate na 1a vaza: quem vencer a 2a leva a mao)
- truco: pedir (1->3), aumentar (3->6->9->12), aceitar, correr
  (quem corre da 3a proposta em diante, cede os pontos que já estavam valendo antes do pedido)
- pedido de truco só é permitido no início de uma vaza (mesa vazia) e não pode ser
  repetido pelo mesmo jogador antes de uma carta ser jogada
- as tres vazas empatadas: a mao vai para quem foi mao (liderou a 1a vaza).
  E uma regra de casa, nao universal; esta em TIED_HAND_GOES_TO para ser trocada.
- quem comeca a mao alterna estritamente a cada mao, independente de quem ganhou vazas
- partida vai até 12 pontos

Jogadores são os índices 0 e 1. Cada ação é um inteiro:
  0, 1, 2 -> jogar a carta desse índice na mão
  3       -> pedir truco / aumentar a aposta pendente
  4       -> aceitar o truco pendente
  5       -> correr do truco pendente
"""

import random
from collections import namedtuple

Card = namedtuple("Card", ["rank", "suit"])

RANKS = ["4", "5", "6", "7", "Q", "J", "K", "A", "2", "3"]
SUITS = ["ouros", "espadas", "copas", "paus"]  # ordem de força crescente para manilha


def make_deck():
    return [Card(r, s) for s in SUITS for r in RANKS]


def strength(card, manilha_rank):
    if card.rank == manilha_rank:
        return 10 + SUITS.index(card.suit)
    return RANKS.index(card.rank)


def avg_strength(cards, manilha_rank):
    if not cards:
        return 0.0
    return sum(strength(c, manilha_rank) for c in cards) / len(cards)


def next_stake(v):
    if v < 3:
        return 3
    if v < 6:
        return 6
    if v < 9:
        return 9
    return 12


# Com as tres vazas empatadas as regras variam entre casas. "mao" da a mao a quem
# liderou a primeira vaza; "ninguem" deixa a mao sem pontos.
TIED_HAND_GOES_TO = "mao"

SUIT_LABEL = {"ouros": "Ouros", "espadas": "Espadas", "copas": "Copas", "paus": "Paus"}


def card_label(card):
    return f"{card.rank} de {SUIT_LABEL[card.suit]}"


class TrucoMatch:
    """
    Uma partida completa (até 12 pontos), várias maos.

    log_events=True liga um log de eventos em português (self.events) útil pra uma
    interface mostrar o que está acontecendo. Fica desligado por padrão porque, em
    treino, formatar essas strings a cada passo de milhões de passos custa tempo à toa.
    """

    def __init__(self, seed=None, log_events=False):
        self._rng = random.Random(seed)
        self._log_events = log_events
        self.events = []
        self.scores = [0, 0]
        # dealer_first = quem comeca a mao; alterna a cada mao e nunca e tocado
        # pela resolucao de vazas. leader = quem lidera a vaza atual, e muda
        # durante a mao. Antes os dois eram o mesmo atributo, entao quem
        # comecava a mao passava a depender de quem tinha ganho a ultima vaza.
        self.dealer_first = 0
        self.leader = 0
        self.match_over = False
        self.winner = None
        self._start_hand()

    # ---------- ciclo de vida ----------

    def _start_hand(self):
        deck = make_deck()
        self._rng.shuffle(deck)
        self.vira = deck.pop()
        self.manilha_rank = RANKS[(RANKS.index(self.vira.rank) + 1) % len(RANKS)]
        # As duas maos sao ordenadas pela mesma chave. encode_obs codifica a mao
        # por posicao, logo "slot 0" tem de significar a mesma coisa nos dois
        # lugares: antes so a mao do jogador 0 era ordenada, e no self-play a
        # mesma politica via slots com significados diferentes em cada lugar.
        by_strength = lambda c: strength(c, self.manilha_rank)
        self.hands = {
            0: sorted(deck[0:3], key=by_strength),
            1: sorted(deck[3:6], key=by_strength),
        }
        self.mesa = {0: None, 1: None}
        self.vazas = []
        self.stake = 1
        self.pending_stake = None
        self.previous_stake = None
        self.truco_state = None  # None ou "awaiting"
        self.awaiting_player = None
        self.caller = None
        self.hand_done = False
        self.leader = self.dealer_first
        self.turn = self.leader
        if self._log_events:
            self.events.append(f"Nova mão. Vira: {card_label(self.vira)} — manilha é {self.manilha_rank}.")

    def advance(self):
        """Chamar depois que hand_done=True (e match_over=False) pra começar a próxima mao."""
        if self.match_over:
            return
        self.dealer_first = 1 - self.dealer_first
        self._start_hand()

    # ---------- consulta de estado ----------

    def current_actor(self):
        if self.match_over or self.hand_done:
            return None
        if self.truco_state == "awaiting":
            return self.awaiting_player
        return self.turn

    def valid_actions(self, player):
        if self.current_actor() != player:
            return set()
        if self.truco_state == "awaiting":
            actions = {4, 5}
            if self.pending_stake < 12:
                actions.add(3)
            return actions
        actions = set(range(len(self.hands[player])))
        table_empty = self.mesa[0] is None and self.mesa[1] is None
        # self.caller is reset once a card is played, so a player who just had a
        # call accepted cannot walk the stake up without committing a card.
        if table_empty and self.stake < 12 and self.caller != player:
            actions.add(3)
        return actions

    # ---------- transição ----------

    def step(self, player, action):
        if player != self.current_actor():
            raise ValueError("não é a vez desse jogador")
        if action not in self.valid_actions(player):
            raise ValueError("ação inválida: %r" % action)

        if self.truco_state == "awaiting":
            if action == 4:
                self._accept()
            elif action == 5:
                self._run(player)
            elif action == 3:
                self._raise(player)
            return

        if action == 3:
            self._call_truco(player)
            return

        opp = 1 - player
        card = self.hands[player].pop(action)
        self.caller = None  # uma carta jogada reabre o direito de pedir truco
        self.mesa[player] = card
        if self._log_events:
            quem = "Você" if player == 0 else "Bot"
            self.events.append(f"{quem} jogou {card_label(card)}.")
        if self.mesa[opp] is not None:
            self._resolve_vaza()
        else:
            self.turn = opp

    def _call_truco(self, player):
        self.previous_stake = self.stake
        self.pending_stake = next_stake(self.stake)
        self.truco_state = "awaiting"
        self.awaiting_player = 1 - player
        self.caller = player
        if self._log_events:
            quem = "Você" if player == 0 else "Bot"
            self.events.append(f"{quem} pediu truco! Valendo {self.pending_stake}.")

    def _accept(self):
        quem = "Você" if self.awaiting_player == 0 else "Bot"
        self.stake = self.pending_stake
        self.truco_state = None
        self.pending_stake = None
        self.awaiting_player = None
        if self._log_events:
            self.events.append(f"{quem} aceitou! Valendo {self.stake}.")

    def _raise(self, player):
        self.previous_stake = self.pending_stake
        self.pending_stake = next_stake(self.pending_stake)
        self.caller = player
        self.awaiting_player = 1 - player
        if self._log_events:
            quem = "Você" if player == 0 else "Bot"
            self.events.append(f"{quem} aumentou! Valendo {self.pending_stake} agora.")

    def _run(self, player):
        winner = 1 - player
        if self._log_events:
            quem = "Você" if player == 0 else "Bot"
            self.events.append(f"{quem} correu.")
        self._award_points(winner, self.previous_stake)
        self.truco_state = None
        self.hand_done = True

    def _resolve_vaza(self):
        c0, c1 = self.mesa[0], self.mesa[1]
        s0, s1 = strength(c0, self.manilha_rank), strength(c1, self.manilha_rank)
        if s0 > s1:
            winner = 0
        elif s1 > s0:
            winner = 1
        else:
            winner = None
        self.vazas.append({0: c0, 1: c1, "winner": winner})
        self.mesa = {0: None, 1: None}
        if self._log_events:
            if winner is None:
                self.events.append("Rodada empatada.")
            else:
                self.events.append(("Você" if winner == 0 else "Bot") + " venceu a rodada.")

        wins0 = sum(1 for v in self.vazas if v["winner"] == 0)
        wins1 = sum(1 for v in self.vazas if v["winner"] == 1)
        mao_winner = None
        if wins0 >= 2:
            mao_winner = 0
        elif wins1 >= 2:
            mao_winner = 1
        elif len(self.vazas) == 2 and self.vazas[0]["winner"] is None and winner is not None:
            mao_winner = winner
        elif len(self.vazas) == 3:
            if wins0 > wins1:
                mao_winner = 0
            elif wins1 > wins0:
                mao_winner = 1
            elif TIED_HAND_GOES_TO == "mao":
                mao_winner = self.dealer_first
            else:
                self.hand_done = True
                if self._log_events:
                    self.events.append("Mao empatada — ninguem pontua.")
                return

        if mao_winner is not None:
            self._award_points(mao_winner, self.stake)
            self.hand_done = True
        else:
            if winner is not None:
                self.leader = winner
            self.turn = self.leader

    def _award_points(self, winner, points):
        self.scores[winner] += points
        if self._log_events:
            quem = "você" if winner == 0 else "Bot"
            self.events.append(f"Fim da mão — {quem} leva {points} ponto(s).")
        if self.scores[winner] >= 12:
            self.match_over = True
            self.winner = winner
            if self._log_events:
                self.events.append(("Você" if winner == 0 else "Bot") + " venceu a partida!")