"""
Joga truco no terminal contra um modelo treinado (ou, sem --model, contra o bot heurístico).

Uso:
  python3 play_vs_bot.py --model checkpoints/final.zip
  python3 play_vs_bot.py            # joga contra o heurístico, sem precisar de modelo treinado
"""

import argparse

from truco_engine import TrucoMatch, RANKS
from opponents import HeuristicOpponent, RLOpponent
from encoding import encode_obs, encode_action_mask

SUIT_LABEL = {"ouros": "Ouros", "espadas": "Espadas", "copas": "Copas", "paus": "Paus"}


def card_str(card):
    if card is None:
        return "--"
    return f"{card.rank} de {SUIT_LABEL[card.suit]}"


def print_state(match):
    print()
    print(f"Placar -- Você: {match.scores[0]}  |  Bot: {match.scores[1]}")
    print(f"Vira: {card_str(match.vira)}   Manilha: {match.manilha_rank}")
    stake_txt = str(match.stake)
    if match.truco_state == "awaiting":
        stake_txt += f" (pedido pendente: {match.pending_stake})"
    print(f"Valendo: {stake_txt}")
    print(f"Mesa -- você: {card_str(match.mesa[0])}   bot: {card_str(match.mesa[1])}")
    print("Sua mão: " + "  ".join(f"[{i}] {card_str(c)}" for i, c in enumerate(match.hands[0])))


def human_turn(match):
    valid = match.valid_actions(0)
    print_state(match)
    if match.truco_state == "awaiting" and match.awaiting_player == 0:
        print(f"O bot pediu {match.pending_stake}. Suas opções:")
        opts = {"a": 4, "c": 5}
        print("  [a] aceitar   [c] correr" + ("   [u] aumentar" if 3 in valid else ""))
        if 3 in valid:
            opts["u"] = 3
        while True:
            raw = input("> ").strip().lower()
            if raw in opts:
                return opts[raw]
            print("Opção inválida.")
    else:
        opts = {}
        for i in range(len(match.hands[0])):
            opts[str(i)] = i
        prompt = "Jogue uma carta pelo número"
        if 3 in valid:
            opts["t"] = 3
            prompt += ", ou [t] pra pedir truco"
        print(prompt + ":")
        while True:
            raw = input("> ").strip().lower()
            if raw in opts:
                return opts[raw]
            print("Opção inválida.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None, help="caminho pro .zip do modelo treinado")
    args = parser.parse_args()

    if args.model:
        from sb3_contrib import MaskablePPO

        model = MaskablePPO.load(args.model)
        opponent = RLOpponent(model)
        print(f"Jogando contra o modelo treinado: {args.model}")
    else:
        opponent = HeuristicOpponent()
        print("Jogando contra o bot heurístico (sem modelo treinado carregado).")

    match = TrucoMatch()
    print("Primeiro a 12 pontos vence. Boa sorte.")

    while not match.match_over:
        actor = match.current_actor()
        if actor is None:
            print_state(match)
            print(">> fim da mão <<")
            match.advance()
            continue
        if actor == 0:
            action = human_turn(match)
        else:
            action = opponent.act(match, 1)
        match.step(actor, action)

    print_state(match)
    if match.winner == 0:
        print("\nVocê venceu a partida!")
    else:
        print("\nO bot venceu a partida.")


if __name__ == "__main__":
    main()