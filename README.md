# truco-rl

A Truco engine, a Gymnasium environment, and a self-play agent trained with
masked PPO, plus a small web interface to play against it in the browser.

Truco is a 40-card trick-taking game, and the part that makes it interesting for
reinforcement learning is not the cards. It is the betting: at the start of any
trick a player can raise the stake from 1 to 3, and from there to 6, 9 or 12,
and the opponent can accept, re-raise, or fold and concede what the hand was
worth before the raise. So the agent has to decide not only which card to play
but when a hand is worth escalating and when to walk away, against an opponent
whose hand it cannot see.

## What is in here

| file | what it does |
| --- | --- |
| `truco_engine.py` | the rules: dealing, the manilha, trick resolution, the stake ladder, scoring to 12 |
| `encoding.py` | state to a fixed 165-float vector, plus the legal-action mask |
| `truco_env.py` | Gymnasium environment wrapping the engine, one episode = one full match |
| `opponents.py` | random, heuristic and trained-model policies behind one `act(match, player)` interface |
| `train_selfplay.py` | warm-up against the heuristic, then self-play against a pool of past snapshots |
| `baseline.py` | reference win rates that need no trained model |
| `server.py` | FastAPI server exposing the engine and the trained bot |
| `index.html` | the browser interface |
| `tests/` | rules tests for the engine |

## Running it

```bash
pip install -r requirements.txt
python -m pytest tests -q        # 80 rules tests, no model needed
python baseline.py               # reference win rates, no model needed
python train_selfplay.py --warmup-steps 20000 --cycles 10 --steps-per-cycle 20000
python server.py                 # then open http://localhost:8000
```

The training defaults are small on purpose, so the loop can be checked end to
end in a few minutes. A competent agent needs hundreds of thousands to millions
of steps. `server.py` loads `checkpoints/final.zip` if it exists and falls back
to the heuristic opponent if it does not, so the interface is playable before
anything is trained.

## How the agent is trained

**Action masking.** The action space is six discrete actions: play the card in
slot 0, 1 or 2, raise, accept, or fold. Most of these are illegal most of the
time, and the legal set depends on the state. Rather than penalising illegal
actions and hoping the policy learns to avoid them, the environment exposes a
mask and training uses `MaskablePPO` from sb3-contrib, which renormalises the
policy over the legal actions only. The agent never has to spend samples
learning the rules.

**Warm-up before self-play.** Self-play from a random initialisation on this
game learns slowly, because two random policies produce matches whose outcome
carries almost no information about either one's decisions. Phase 1 therefore
trains against the heuristic, which gives a consistent gradient to climb.
Phase 2 switches to self-play.

**An opponent pool, not the latest snapshot.** Training against only the current
policy invites a cycle where the agent overfits to the one strategy in front of
it and forgets how to beat what it used to play. Each cycle saves a snapshot
into a pool, and the opponent for each episode is drawn from that pool, with a
15% slice still going to the heuristic as an anchor.

**Reward.** The point difference at each exchange, scaled by 12, plus ±1 at the
end of the match. The shaping term exists because a single terminal reward over
a match that can run dozens of hands is a very sparse signal.

## Results

Baselines, 500 matches each, starting seat alternated, from `python baseline.py`:

| matchup | win rate | 95% CI |
| --- | --- | --- |
| heuristic vs random | 68.4% | 64.2% – 72.3% |
| random vs random | 48.2% | 43.9% – 52.6% |
| heuristic vs heuristic | 46.8% | 42.5% – 51.2% |

The two self-matchups straddle 50%, which is what they should do and is the
check that the evaluation harness is not itself biased. The heuristic beats
random clearly, so 68% against random is the floor a trained agent has to clear
before any claim about learning is worth making.

**The agent's own win rate is not reported here yet.** The engine changed (see
below) and the checkpoint in `checkpoints/` was trained before that change, so
any number from it would describe a different game. Retraining and measuring is
the next step. `evaluate()` in `train_selfplay.py` prints the win rate with a
Wilson interval; at 200 matches that interval is roughly ±7 points, which is why
a bare percentage is not reported.

## Rules fixed after the first version

Three bugs in the engine were found by writing the tests, and all three were
affecting training rather than just display.

**Only player 0's hand was sorted.** `encoding.py` encodes the hand by slot, so
slot 0 has to mean the same thing in both seats. Player 0's hand was sorted by
card strength and player 1's was left in deal order, so during self-play one
policy was reading two differently ordered observations depending on which seat
it was sitting in. Both hands are now sorted by the same key.

**The hand-starting player did not alternate.** `leader` was doing two jobs:
who leads the current trick, which changes during a hand, and who starts the
next hand, which should simply alternate. Trick resolution overwrote it, so
`advance()` flipped whoever had won the last trick. Over eight hands the
starting player came out as 0,0,0,1,0,1,1,0 instead of alternating. It is now
`dealer_first`, separate and untouched by trick resolution.

**A player could walk the stake from 1 to 12 without playing a card.** After a
raise was accepted the table is empty, so the same player could raise again
immediately, and again. Calling now requires that a card has been played since
your own last call.

The all-tied hand also needed a decision rather than an accident: it previously
read the mutated `leader`. It now goes to whoever led the first trick, set in
`TIED_HAND_GOES_TO` so the other convention is one line away.

## Other fixes

**`GET /api/state` was draining the event queue.** `public_state()` cleared
`match.events` on every call, including from the read endpoint, so a client that
polled the state twice lost the events in between and the game log skipped
lines. Only the endpoints that advance the game drain it now.

**Evaluation was biased and not reproducible.** The agent always started the
first hand, so the win rate mixed skill with the advantage of going first; and
the heuristic drew from the global RNG, so identical match seeds gave different
results run to run. Seats now alternate across evaluation episodes, each
opponent gets its own seeded RNG, and the win rate comes with a Wilson interval.

## Limitations

- Two players, not the four-player partnership game. No partner signalling, no
  team scoring.
- No *envido*-style side bets and no flor. The betting is the truco ladder only.
- The observation gives the agent its own hand, the table, the last two tricks,
  the manilha, the score and the stake. It does not model what the opponent is
  likely holding, so there is no explicit belief state and no bluff detection
  beyond whatever the policy infers from the betting pattern.
- The heuristic opponent is a fixed rule set, not a strong player. Beating it
  comfortably is not evidence of strong play.
- `server.py` is a local single-player demo. `session_id` is a plain string with
  no authentication, so anyone who can reach the port can read or drive any
  session. It needs auth before it is exposed beyond localhost.

## Next

1. Retrain on the corrected engine and report the win rate against the
   heuristic and against random, with intervals.
2. Ablate the two training choices that are currently justified by argument
   rather than measurement: warm-up versus self-play from scratch, and the
   opponent pool versus training against the latest snapshot only.
3. Check whether the agent's raising behaviour depends on hand strength at all,
   by plotting raise frequency against average hand strength. If it does not,
   the betting half of the game is not being learned and the reward shaping is
   the first thing to look at.
