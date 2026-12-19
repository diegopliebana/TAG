# Hanabi: native game contract

The native five-color game follows the [R&R Games base rules](https://rnrgames.com/Content/RRGames/images/ProductRules/hanabiRules.pdf).
The [accessible rules transcription](https://www.64ouncegames.com/pages/hanabi)
is useful for text lookup. Multicolor and extended-play variants are not in
this ruleset.

`HanabiForwardModel` implements `ForwardModel` in `games::hanabi`. A native
caller supplies `Parameters { seed, first_player }` and 2–5 players. The seed
is already resolved by the caller; the native match runner accepts an integer
or automatic OS seed and reports the resolved integer. The first player
defaults to seat 0, replacing the physical
rulebook's clothing choice with an explicit seat. Hands contain five cards for
2–3 players and four for 4–5. The 50-card deck uses five colors with 3/2/2/2/1
copies of ranks 1–5.

Each turn offers one complete action: `Clue { target, clue }`, `Discard { slot }`
or `Play { slot }`. A clue costs one of eight tokens, must name a color or rank
present in another player's hand, and identifies all matching slots. Discarding
returns a token and is unavailable when all eight are present. Playing a card
successfully builds the next rank of its firework; playing an unavailable rank
discards it and adds a strike. A successful 5 returns a token when possible.
Play and discard draw a replacement while the deck has cards.

The observer sees teammates' card faces, their own hand length and per-slot
color/rank possibility masks, public discards, firework heights, counters,
draw-pile count and clue history. Their own faces and deck order are absent.
`State::privileged_hand` and `privileged_deck` are for trusted research or
inspection code, not acting-agent inputs. Legal actions are derived from the
observer view; a play names a slot even if its true card would fail.

The third strike or completion of all five fireworks ends immediately. Drawing
the last card gives each player, including the drawer, one final turn. A
non-perfect final-round finish has `TeamOutcome::Scored` and `PlayerResult::Draw`;
this category records that the published rules award a 0–25 score rather than a
binary victory. Perfect completion yields `Win` for every seat; three strikes
yield `Loss`. `outcome_score` carries the team firework total separately from
these result categories.

The state owns the shuffled deck, hands, clue knowledge and chance RNG. Its
`Checkpoint` snapshot is an independent clone, including RNG progress.
`init_with_deck` supplies a controlled top-first order for tests; it validates
the full card multiset. The rules have no Python, browser, filesystem or GPU
dependency. The optional replay feature supplies exact privileged state and
recording files. The optional learning interface encodes permitted observations
without changing the rules module's platform dependencies.

## Browser play

Build the browser package and serve `web/` as described in the
[browser setup guide](../../guides/setup.md). Select Hanabi and 2-5 seats.
Human, Random, clue-aware and native MCTS controllers are available. The
default first seat is 0; a different valid seat may be entered at setup.
The game and each AI seat accept an integer seed or `auto`, resolved once and
shown in the session settings.

The active human chooses an offered clue, play or discard action. Clue buttons
name their target and color or number and identify matching visible slots.
The board shows each teammate's cards, but the observer's own cards have hidden
faces and color/rank possibility annotations. Observer switching changes whose
hand is hidden; public view hides every hand. Privileged reveal explicitly
shows all hands and the deck. Exported state, branch and session files are
privileged and preserve exact hidden cards and chance progress. The session
history and forks use the shared browser controls. The browser has no neural
Hanabi model integration.

## Native agents and sampled search

Run the [two-seat match example](../../../examples/matches/hanabi.json) with:

```powershell
cargo run --example match_play --features mcts-json,replay -- examples/matches/hanabi.json
```

`random` selects uniformly from the complete legal list. `hanabi_clue_aware`
uses only its observation: visible card counts, its own color/rank possibility
masks, public fireworks and clue constraints. It prioritizes guaranteed safe
plays, useful clues about immediately playable teammate cards, and safe
discards. It has no signaling convention or strategic memory beyond the
engine's public clue facts. It is a baseline policy, without a strength claim.
The match runner rotates controllers across seats by default, accepts fixed
seats, and reports each seat and the team score.

An initial single-observer information-set tree can be tried with the
[rotated match example](../../../examples/matches/hanabi-information-set.json):

```powershell
cargo run --example match_play --features mcts-json,replay -- examples/matches/hanabi-information-set.json
```

This mode tracks each player's choices in one tree and branches on the searching
player's permitted observations. It is still undergoing baseline validation; the
[MCTS reference](../agents/mcts-api.md#single-observer-information-set-tree)
states its current limits.

`HanabiForwardModel` also implements `SimulationModel`. It removes public and
visible cards from the 50-card supply, then makes a randomized feasible
assignment to the observer's hidden hand under all current clue constraints.
The rest becomes a sampled deck. This is a feasible-world sampler, **not** a
calibrated posterior: clue choices can carry strategic meaning that the sampler
does not model. Failed sampling leaves its RNG unchanged. Native `mcts` uses
this sampler and the existing search path; each simulated actor's legal actions
come from that actor's permitted view. `HanabiHeuristic` evaluates public team
progress only. Search settings control iterations and rollout work, and its
reported values are shared team estimates rather than card identities.

## Learning and Python

`HanabiForwardModel` implements `LearningGame` for 2-5 seats. Policy IDs are
fixed within a player count: `Play { slot }` uses 0-4, `Discard { slot }` uses
5-9, and `Clue { target, clue }` uses `10 + target * 10 + clue_code`. Color
codes 0-4 follow Red, Yellow, Green, White, Blue; rank codes 5-9 follow 1-5.
The policy size is `10 + 10 * players`. The legal mask and offered IDs come
from the native observer view, so a play action never names a hidden card face.

Numeric float32 inputs are `fireworks [5]`, `players [seats,3]`,
`hands [seats,5,3]`, `knowledge [seats,5,2]`, `discards [5,5]`,
`context [9]`, `clue_history [200,5]`, and `terminal_values [seats]`.
Own-hand color and rank entries in `hands` are zero; its present-slot channel
still records hand length. Teammate cards are visible. `knowledge` retains the
public color/rank possibility bitmasks; the deck is represented only by its
public count. Unused card slots and history rows are zero. The context entries
are clues, strikes, deck count, final turns plus one (zero before final round),
completed turns, firework score, active seat plus one, first seat plus one,
and outcome code (1 ongoing, 2 perfect, 3 failed, 4 scored).

Learning uses one team terminal value per seat:
`2 * firework_score / 25 - 1`, or zero before game end. Its declared units are
`hanabi-score=2*fireworks/25-1`, with `gamma=1` per environment action. The
separate 0-25 game score and Win/Loss/Draw result categories retain their rule
meanings. This reward treats a high-scoring final round as useful training
signal even though the framework's result category is Draw. Native MCTS, Gym
steps and Python/PyTorch self-play use permitted acting-player observations.
Native MCTS backs up the same score-scaled terminal value and its public
heuristic estimates progress on that scale. Checkpoints validate the recorded
action trace against a newly seeded Rust
game before restoring completed cycles. Browser neural inference remains a
separate design decision.
