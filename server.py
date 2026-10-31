"""
Servidor local que expõe o TrucoMatch (o mesmo motor usado no treino) e o bot
treinado (ou o heurístico, se não achar um modelo) pra uma interface web.

Cada chamada da API executa só um passo atômico (uma jogada do humano, uma jogada
do bot, ou avançar pra próxima mão). Isso é de propósito: deixa a mesa com as duas
cartas visíveis por uma resposta inteira antes de limpar, em vez de resolver a
rodada inteira de uma vez só e devolver a mesa já vazia. Quem decide o ritmo entre
os passos é o navegador (com uma pequena pausa entre chamadas).

Uso:
  python3 server.py
  # abre http://localhost:8000

Por padrão carrega checkpoints/final.zip. Pra usar outro checkpoint:
  set TRUCO_MODEL=checkpoints/gen_5.zip && python3 server.py     (Windows)
  TRUCO_MODEL=checkpoints/gen_5.zip python3 server.py            (Linux/Mac)
"""

import os
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from truco_engine import TrucoMatch
from opponents import HeuristicOpponent, RLOpponent

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = os.environ.get("TRUCO_MODEL", str(APP_DIR / "checkpoints" / "final.zip"))


def load_opponent():
    if os.path.exists(MODEL_PATH):
        try:
            from sb3_contrib import MaskablePPO

            model = MaskablePPO.load(MODEL_PATH)
            label = f"Bot treinado ({os.path.basename(MODEL_PATH)})"
            print(f"[server] {label}")
            return RLOpponent(model), label
        except Exception as e:
            print(f"[server] falha ao carregar {MODEL_PATH} ({e}), caindo pro heurístico")
    label = "Bot heurístico (nenhum modelo treinado encontrado)"
    print(f"[server] {label}")
    return HeuristicOpponent(), label


opponent, opponent_label = load_opponent()

app = FastAPI()

# Sessions are kept in memory, oldest evicted. This is a single-player local
# demo: session_id is not a secret and is not authenticated, so anyone who can
# reach the port can read or drive any session. Fine on localhost, not fine as
# a public deployment without adding auth first.
MAX_SESSIONS = 256
matches: "OrderedDict[str, TrucoMatch]" = OrderedDict()


def get_or_create_match(session_id: str) -> TrucoMatch:
    if session_id not in matches:
        if len(matches) >= MAX_SESSIONS:
            matches.popitem(last=False)
        matches[session_id] = TrucoMatch(log_events=True)
    matches.move_to_end(session_id)
    return matches[session_id]


def card_dict(card):
    if card is None:
        return None
    return {"rank": card.rank, "suit": card.suit}


def step_and_capture_mesa(match: TrucoMatch, player: int, action: int):
    """
    Executa um único match.step(). Se esse passo completou uma vaza (a mesa foi
    comparada e limpa internamente pelo motor), devolve as duas cartas que
    acabaram de ser jogadas, pra interface mostrar essa mesa "cheia" mais uma
    vez antes de seguir pro próximo passo. Se não completou vaza, devolve None
    (a mesa ao vivo do match já reflete o estado certo).
    """
    vazas_antes = len(match.vazas)
    match.step(player, action)
    if len(match.vazas) > vazas_antes:
        v = match.vazas[-1]
        return {0: v[0], 1: v[1]}
    return None


def public_state(match: TrucoMatch, mesa_override: Optional[dict] = None, drain: bool = False):
    """
    drain=False leaves the event queue alone. GET /api/state used to clear it,
    so a client that polled the state twice lost the events in between and the
    log skipped lines. Only the endpoints that advance the game drain it now.
    """
    events = list(match.events)
    if drain:
        match.events.clear()
    your_turn = match.current_actor() == 0
    mesa = mesa_override if mesa_override is not None else match.mesa
    return {
        "opponent_label": opponent_label,
        "your_hand": [card_dict(c) for c in match.hands[0]],
        "bot_hand_count": len(match.hands[1]),
        "mesa": {"you": card_dict(mesa[0]), "bot": card_dict(mesa[1])},
        "vira": card_dict(match.vira),
        "manilha_rank": match.manilha_rank,
        "stake": match.stake,
        "pending_stake": match.pending_stake,
        "truco_awaiting_you": match.truco_state == "awaiting" and match.awaiting_player == 0,
        "scores": {"you": match.scores[0], "bot": match.scores[1]},
        "valid_actions": sorted(match.valid_actions(0)) if your_turn else [],
        "your_turn": your_turn,
        "hand_done": match.hand_done and not match.match_over,
        "game_over": match.match_over,
        "winner": None if not match.match_over else ("you" if match.winner == 0 else "bot"),
        "events": events,
    }


class ActionBody(BaseModel):
    action: int
    session_id: str = "local"


@app.get("/")
def index():
    return FileResponse(APP_DIR / "index.html", headers={"Cache-Control": "no-store, must-revalidate"})


@app.post("/api/new_game")
def new_game(session_id: str = "local"):
    matches.pop(session_id, None)
    get_or_create_match(session_id)
    return public_state(matches[session_id], drain=True)


@app.get("/api/state")
def state(session_id: str = "local"):
    return public_state(get_or_create_match(session_id))


@app.post("/api/action")
def do_action(body: ActionBody):
    match = get_or_create_match(body.session_id)
    if match.match_over:
        raise HTTPException(400, "a partida já terminou, comece um novo jogo")
    if match.hand_done:
        raise HTTPException(400, "a mão terminou, chame /api/continue antes")
    if match.current_actor() != 0:
        raise HTTPException(400, "não é sua vez")
    if body.action not in match.valid_actions(0):
        raise HTTPException(400, "ação inválida")

    mesa_override = step_and_capture_mesa(match, 0, body.action)
    return public_state(match, mesa_override, drain=True)


@app.post("/api/bot_step")
def bot_step(session_id: str = "local"):
    match = get_or_create_match(session_id)
    if match.match_over:
        raise HTTPException(400, "a partida já terminou")
    if match.hand_done:
        raise HTTPException(400, "a mão terminou, chame /api/continue antes")
    if match.current_actor() != 1:
        raise HTTPException(400, "não é a vez do bot")

    action = opponent.act(match, 1)
    mesa_override = step_and_capture_mesa(match, 1, action)
    return public_state(match, mesa_override, drain=True)


@app.post("/api/continue")
def continue_hand(session_id: str = "local"):
    match = get_or_create_match(session_id)
    if not match.match_over and match.hand_done:
        match.advance()
    return public_state(match, drain=True)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)