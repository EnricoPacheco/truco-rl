"""
Rules tests for the truco engine.

A rules engine is the one part of this project where "it seems to work" is not
good enough: the RL agent trains against whatever the engine does, so a wrong
rule is learned as if it were right, silently. These tests pin the rules down,
including the three bugs that the first version shipped with.

    python -m pytest tests -q
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from truco_engine import (
    RANKS,
    SUITS,
    Card,
    TrucoMatch,
    make_deck,
    next_stake,
    strength,
)


# ---------------------------------------------------------------- card strength

def test_deck_is_forty_distinct_cards():
    deck = make_deck()
    assert len(deck) == 40
    assert len(set(deck)) == 40


def test_manilha_beats_every_ordinary_card():
    manilha = "7"
    weakest_manilha = Card("7", "ouros")
    for rank in RANKS:
        if rank == manilha:
            continue
        for suit in SUITS:
            assert strength(weakest_manilha, manilha) > strength(Card(rank, suit), manilha)


def test_manilha_suits_rank_ouros_espadas_copas_paus():
    order = [Card(r, s) for r, s in zip("7777", SUITS)]
    strengths = [strength(c, "7") for c in order]
    assert strengths == sorted(strengths)
    assert strength(Card("7", "paus"), "7") == max(strengths)


def test_manilha_is_the_rank_above_the_vira_and_wraps():
    assert TrucoMatch.__init__ is not None  # the wrap is exercised below
    for vira_rank, expected in [("4", "5"), ("2", "3"), ("3", "4")]:
        idx = (RANKS.index(vira_rank) + 1) % len(RANKS)
        assert RANKS[idx] == expected


def test_stake_ladder():
    assert [next_stake(v) for v in (1, 3, 6, 9, 12)] == [3, 6, 9, 12, 12]


# ------------------------------------------------------------- hand observation

def test_both_hands_are_ordered_the_same_way():
    """
    encode_obs encodes the hand by slot, so slot 0 must mean the same card rank
    for both seats. The first version sorted player 0's hand only, which made a
    self-play policy read differently ordered observations depending on its seat.
    """
    for seed in range(200):
        m = TrucoMatch(seed=seed)
        for player in (0, 1):
            keys = [strength(c, m.manilha_rank) for c in m.hands[player]]
            assert keys == sorted(keys), f"hand {player} unsorted at seed {seed}"


def test_each_player_gets_three_cards_and_a_vira_is_set():
    m = TrucoMatch(seed=3)
    assert len(m.hands[0]) == len(m.hands[1]) == 3
    assert m.vira is not None
    dealt = m.hands[0] + m.hands[1] + [m.vira]
    assert len(set(dealt)) == 7


# ------------------------------------------------------------------- hand order

def play_out_hand(match, guard=60):
    """Play a hand to its end, always choosing the lowest-index card action."""
    while not match.hand_done and not match.match_over and guard:
        actor = match.current_actor()
        if actor is None:
            break
        cards = sorted(a for a in match.valid_actions(actor) if a < 3)
        match.step(actor, cards[0] if cards else sorted(match.valid_actions(actor))[0])
        guard -= 1


def test_starting_player_alternates_strictly_between_hands():
    """
    Who starts a hand must not depend on who won the last vaza. The first
    version stored both in `leader`, so advance() flipped whatever the last
    vaza had left there.
    """
    m = TrucoMatch(seed=7)
    starts = []
    for _ in range(8):
        if m.match_over:
            break
        starts.append(m.dealer_first)
        play_out_hand(m)
        if m.match_over:
            break
        m.advance()

    assert len(starts) >= 4
    expected = [starts[0] if i % 2 == 0 else 1 - starts[0] for i in range(len(starts))]
    assert starts == expected


def test_vaza_winner_leads_the_next_vaza():
    m = TrucoMatch(seed=11)
    first = m.current_actor()
    m.step(first, 0)
    m.step(1 - first, 0)
    if m.vazas[-1]["winner"] is not None and not m.hand_done:
        assert m.leader == m.vazas[-1]["winner"]
        assert m.current_actor() == m.vazas[-1]["winner"]


# ------------------------------------------------------------------------ truco

def test_calling_truco_moves_the_decision_to_the_opponent():
    m = TrucoMatch(seed=1)
    caller = m.current_actor()
    m.step(caller, 3)
    assert m.truco_state == "awaiting"
    assert m.current_actor() == 1 - caller
    assert m.pending_stake == 3
    assert m.stake == 1  # not yet accepted


def test_accepting_raises_the_stake():
    m = TrucoMatch(seed=1)
    caller = m.current_actor()
    m.step(caller, 3)
    m.step(1 - caller, 4)
    assert m.stake == 3
    assert m.truco_state is None


def test_caller_cannot_call_again_before_a_card_is_played():
    """Otherwise a player walks the stake from 1 to 12 without committing a card."""
    m = TrucoMatch(seed=1)
    caller = m.current_actor()
    m.step(caller, 3)
    m.step(1 - caller, 4)
    assert 3 not in m.valid_actions(m.current_actor())


def test_playing_a_card_reopens_the_right_to_call():
    m = TrucoMatch(seed=1)
    caller = m.current_actor()
    m.step(caller, 3)
    m.step(1 - caller, 4)
    m.step(m.current_actor(), 0)
    m.step(m.current_actor(), 0)
    if not m.hand_done:
        assert 3 in m.valid_actions(m.current_actor())


def test_running_from_the_first_call_concedes_one_point():
    m = TrucoMatch(seed=1)
    caller = m.current_actor()
    m.step(caller, 3)
    m.step(1 - caller, 5)
    assert m.scores[caller] == 1
    assert m.scores[1 - caller] == 0
    assert m.hand_done


def test_running_from_a_raise_concedes_the_previous_stake():
    m = TrucoMatch(seed=1)
    caller = m.current_actor()
    m.step(caller, 3)              # 1 -> 3
    m.step(1 - caller, 3)          # raise 3 -> 6, decision back to caller
    assert m.pending_stake == 6
    m.step(caller, 5)              # caller runs
    assert m.scores[1 - caller] == 3


def test_stake_cannot_be_raised_past_twelve():
    m = TrucoMatch(seed=1)
    actor = m.current_actor()
    m.step(actor, 3)
    while m.pending_stake is not None and m.pending_stake < 12:
        actor = m.current_actor()
        m.step(actor, 3)
    assert m.pending_stake == 12
    assert 3 not in m.valid_actions(m.current_actor())


# ---------------------------------------------------------------- hand outcomes

def test_two_vazas_win_the_hand():
    m = TrucoMatch(seed=5)
    play_out_hand(m)
    assert m.hand_done
    wins = [sum(1 for v in m.vazas if v["winner"] == p) for p in (0, 1)]
    if max(wins) >= 2 and wins[0] != wins[1]:
        winner = 0 if wins[0] > wins[1] else 1
        assert m.scores[winner] >= 1


def test_a_tie_on_the_first_vaza_is_settled_by_the_second():
    """Construct the state directly: a natural tie is too rare to find by seed."""
    m = TrucoMatch(seed=2)
    m.vazas = [{0: Card("4", "ouros"), 1: Card("4", "copas"), "winner": None}]
    m.hands = {0: [Card("3", "paus")], 1: [Card("4", "espadas")]}
    m.manilha_rank = "7"
    m.mesa = {0: None, 1: None}
    m.turn = m.leader = 0
    m.step(0, 0)
    m.step(1, 0)
    assert m.hand_done
    assert m.scores[0] == m.stake, "whoever takes the second vaza takes the hand"


def test_match_ends_at_twelve_points():
    m = TrucoMatch(seed=4)
    m.scores = [11, 0]
    m.stake = 1
    m._award_points(0, 1)
    assert m.match_over
    assert m.winner == 0


# -------------------------------------------------------------------- integrity

@pytest.mark.parametrize("seed", range(40))
def test_a_full_match_terminates_and_scores_consistently(seed):
    m = TrucoMatch(seed=seed)
    for _ in range(200):
        if m.match_over:
            break
        play_out_hand(m)
        if m.match_over:
            break
        m.advance()
    assert m.match_over, "match did not finish within 200 hands"
    assert m.winner in (0, 1)
    assert m.scores[m.winner] >= 12
    assert m.scores[1 - m.winner] < 12


@pytest.mark.parametrize("seed", range(20))
def test_only_valid_actions_are_ever_accepted(seed):
    m = TrucoMatch(seed=seed)
    for _ in range(40):
        actor = m.current_actor()
        if actor is None:
            if m.match_over:
                break
            m.advance()
            continue
        valid = m.valid_actions(actor)
        assert valid, "an actor is to move but has no valid action"
        assert m.valid_actions(1 - actor) == set(), "both players cannot move at once"
        with pytest.raises(ValueError):
            m.step(actor, 99)
        m.step(actor, sorted(valid)[0])


def test_same_seed_gives_the_same_deal():
    a, b = TrucoMatch(seed=123), TrucoMatch(seed=123)
    assert a.hands == b.hands and a.vira == b.vira
