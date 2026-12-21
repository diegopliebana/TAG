# Pandemic native game contract

`PandemicForwardModel` implements the publisher's
[base-game rulebook](https://cdn.svc.asmodee.net/production-zman/uploads/2024/09/Pandemic_Rulebook.pdf)
for two to four players. Public TAG `games.pandemic` at
`d65ad79f04992e238663c37c812dc2c5f6ce7ff2` supplied the city/card
catalog and a comparison baseline. The publisher's rules govern the Rust
behavior where TAG differs, including outbreak propagation and player-deck
exhaustion.

## Scope and parameters

`Parameters { seed, hands, fixed_roles }` takes a resolved `u64` chance seed.
The game always uses four Epidemic cards, four diseases, seven base roles, five
base events, 48 cities and a seven-card hand limit. `HandVisibility::Open` is
the publisher's introductory setting. `Closed` is an explicit research toggle
with the same four-Epidemic deck. Fixed roles must be distinct and match the
seat count. Five/six-Epidemic difficulties, survival rules, solo play and
expansions are outside this version.

The embedded city catalog and adjacency table in
[`data.rs`](../../../src/games/pandemic/data.rs) were generated from the public
TAG data. They correct the asymmetric Milan–Algiers and
Khartoum–Kinshasa edges to the publisher map. No Java rule graph or artwork is
used at runtime.

## State, observations and actions

`State` owns the city cubes and supplies, research stations, cures, pawn
positions, roles, all hands, ordered Player and Infection decks, discards,
removed cards, turn/phase progress and exact `ChanceRng` position. `Clone` and
`Checkpoint` make independent snapshots. `CITY_GRAPH` uses the shared
`core::graph::Graph` component; its immutable links remain in the game catalog.
A player observation owns the public board, counters, roles,
locations, discards and hand counts. It includes the observer's hand and, in
open mode, every hand. It never contains the hidden deck order or actual
unseen cards. Only the Forecast player sees previewed Infection cards.

`offered_actions` derives from the observation. The private-hand mode offers
a request to take a matching card, without revealing whether the other player
has it. The target may accept with an owned card or decline. Giving a known
card likewise requires the recipient's consent. Dispatcher and Airlift moves
of another pawn require the pawn owner's consent. Declining costs no action or
card. The Dispatcher may drive or fly another pawn as if it were their own,
using the Dispatcher's City cards for flights, or move a pawn directly to a
city containing another pawn. These moves require the moved pawn owner's
consent. A successful Share or Dispatcher move consumes one main action; Airlift
remains a free event. The game does not model free-form table conversation.

Main actions include movement, treatment, stations, knowledge sharing, cures
and role powers. `EndActions` ends the action part early. The engine then draws
two Player cards together and resolves each card. It checks the deck size
*before* drawing; drawing exactly the last two cards succeeds. Epidemics
increase infection rate, infect the bottom Infection card and then intensify
the discard pile. Each normal Infection card resolves one city and its entire
outbreak chain atomically. Infections stop immediately at a team loss.

`Phase` records the current decision or pending automatic work. The
conversation round starts with the active player, then visits each other seat
in order once, wrapping around the table. It occurs only at the start of the
turn and currently offers only Pass. Draws, Epidemic intensification, infection
and forced discards do not open additional conversation rounds.
The active player can play an Event card during their own Main phase without
using a main action. Forced discard offers only card-discard choices. A card
draw and its resolution are atomic; an event cannot interrupt that pair.
Forecast lets only its owner
reorder the previewed top cards through index choices; the action identifier
does not name hidden cards. The Contingency Planner's stored event is visible
on the role card and leaves the game after play.

The Medic removes all cubes of a treated color and automatically clears cured
disease at the Medic's location. The Quarantine Specialist prevents placement
and outbreaks at their city and adjacent cities, except during setup.
Eradicated diseases no longer infect. Outbreak chains visit a city at most
once per Infection card, regardless of pawns. Cube supplies are checked for
the number actually placed. Four discovered cures win immediately; eight
outbreaks, insufficient cubes or an insufficient Player deck lose immediately.

Every seat gets the same `PlayerResult` and `player_score` value (+1 win, -1
loss, 0 ongoing). Pandemic has no separate game-defined score;
cures, outbreaks, decks and cube supplies remain explicit research metrics in
the public state. Native matches rotate controller seats by default and report
per-seat and combined outcomes. Random agents use separate explicit seeds.

The rules and forward model have no Python, browser, filesystem or GPU
dependency. `SimulationModel` samples hidden hands and deck order from a
permitted observation and separate seed stream. Known cards, the Forecast
owner's arranged cards, retained known top order, public removals and announced
One Quiet Night target are preserved. The sampler uses a uniform unseen-card
shuffle; it does not condition on initial Epidemic pile strata.
The [single-observer IS-MCTS match example](../../../examples/matches/pandemic-information-set.json)
uses Closed hands; the same tree mode also runs with Open hands. The tree
searches teammate decisions and groups their private Forecast choices into
one move until the outcome is visible to the searching player.

`LearningGame` provides fixed indexed policy IDs for 2–4 seats, with a
sparse legal mask. `cities`, `players`, `hands`, `infection_cards`,
`infection_order`, `context`
and `terminal_values` are permitted float32 arrays; a hidden hand uses -1 in
its card row. `action_from_id` decodes every in-domain ID; applying it still
requires that it be offered at the current decision.
The policy size changes with seat count, so model identity includes that count
and hand visibility. Every terminal value is the same absolute-seat team
reward (+1 win, -1 loss); the ongoing heuristic is a bounded progress estimate.

## Browser and files

The browser adapter runs the sequential session with Human, Random, sampled
OSLA, MCTS or local Neural MCTS seats. Search runs in the browser worker.
After an Infection card draw places cubes or causes an outbreak, the browser
pauses in a card popup showing public placements and outbreak change. Its
Continue and Pause controls do not change game rules or recorded actions.
The map and action controls use `Observation` and its `offered_actions`; only
completed actions reach the forward model. The acting seat can differ from the
turn owner during event, consent, Forecast and discard phases. Public spectator
views remove private hands and Forecast previews. Privileged reveal is an
explicit research display that includes ordered Player and Infection decks,
top card first, and never changes the acting observation. Browser views without
explicit reveal omit the ordered decks. The Infection discard pile is public and
the browser lists its cards newest first, including in the spectator view,
without privileged reveal.
The board status strip derives the current cards-per-turn Infection rate and
seven-space track from `INFECTION_RATE`; outbreak and disease-state indicators
come from the public observation.

Pandemic rules-version 7 state files store the complete ordered decks, hands, pending phase,
board, discards, removed cards and `ChanceRng` snapshot. Import checks card and
cube conservation, setup, phase and result before restoring the position.
Branch and session files replay accepted actions and restore Random controller
RNG progress. The file formats are exact within their versioned engine and RNG
contract; they expose hidden cards and should be treated as privileged. Earlier
rules-version 1 through 5 Pandemic files are rejected because their recorded
decisions or public infection reports use previous Event availability, timing,
conversation order or report shape. Version 3 added per-card infection reports;
version 6 identifies which report comes from an Epidemic card. Version 7 saves
each seat's retained Forecast top-card knowledge for exact search continuation.

## Complete-game learning

The [self-play coordinator](../learning/mcts-selfplay.md) supports 2–4 seats
with Open or Closed hands. A frozen network is shared by all seats in each
complete game. Every decision stores the acting seat's permitted arrays, legal
mask, complete-action MCTS visit target and eventual absolute-seat value vector.
Every seat receives +1 for a team win or -1 for a team loss. Cures, outbreaks
and deck counts are diagnostics, outside the reward. A move limit aborts the
collection group before incomplete positions can enter the training buffer.

The fixed policy head has 41,036, 55,489 or 70,040 outputs for 2, 3 or 4
seats. Most are masked at a decision. A model's identity includes seat count,
hand visibility, rules version 7, encoding version 1, selected numeric
payloads, policy mapping and value perspective. The portable Rust/browser
reader accepts up to 100,000 fixed action IDs, one million network parameters
and a 10 MiB JSON model. The supplied small network fits across all six
setups; larger configurations must stay within these limits to use the same
native and browser export. The training settings check their own allocation
limits before model construction.

The real-game chance, belief/search, root-noise and training streams derive
independently from the resolved master seed. Checkpoints include the model,
optimizer, bounded replay buffer, RNG progress, recorded complete actions,
permitted inputs and outcomes. Loading replays each game to check retained
positions against real permitted observations; these files and seed-bearing
reports are privileged research artifacts. The portable model's inputs remain
permitted observations. A completed-cycle checkpoint resumes without a new
seed or a partial-game target.

Frozen evaluation places a candidate with independently seeded native Random,
sampled OSLA or MCTS teammates. Candidate seats rotate by default. Since the
first player is determined by the deal, evaluation deterministically selects
game seeds to balance the candidate's position relative to that first player;
the report records the selected seed, absolute and relative seats, outcome,
truncation and public progress. Fixed candidate seats are supported. Individual
rank is undefined for the shared team outcome. See the
[evaluation reference](../learning/model-evaluation.md) for lineage and limits.
