# Pandemic

## Run

From the repository root, run a two-player native game with Random agents:

```powershell
cargo run --offline --example pandemic -- 2 42 100 closed
```

The arguments are player count (2–4), game seed, agent seed base and hand
visibility (`open` or `closed`). Omit either seed or write `auto` to use
operating-system randomness. The example reports the resolved integers.

To run two seeded matches with rotated seats and a shared team result:

```powershell
cargo run --offline --features mcts-json,replay --example match_play -- examples/matches/pandemic.json
```

## Rules

Pandemic is a cooperative game. The team takes up to four actions per turn,
draws two Player cards and infects cities. Discover all four cures to win. The
team loses at eight outbreaks, when the supply cannot provide a required cube,
or when fewer than two Player cards remain before a required draw. The
[publisher's rulebook](https://cdn.svc.asmodee.net/production-zman/uploads/2024/09/Pandemic_Rulebook.pdf)
governs this implementation. The [game contract](../../reference/games/pandemic.md)
lists the exact native phases and information boundaries.

## Configure the game

`Parameters { seed, hands, fixed_roles }` uses a resolved integer seed. `hands`
is `Open` or `Closed`. The supported setup uses four Epidemic cards in both
cases. Closed hands are a selected information variant of the introductory
four-Epidemic game; the published introductory setting uses open hands. The
example's final argument selects the toggle:

```powershell
cargo run --offline --example pandemic -- 3 42 100 open
```

`fixed_roles` can set distinct roles for controlled experiments; omit it to
shuffle roles. Other difficulties, survival rules and expansion modes are not
available. Native matches support First Available, Random, sampled OSLA, MCTS
and local Neural MCTS
agents. The [MCTS match example](../../../examples/matches/pandemic-mcts.json)
uses fixed iterations and rotated seats.

## Play in the browser

Build and start the [browser interface](../running/browser.md), then select
**Pandemic**. Choose two to four seats, a game seed or `auto`, and **Open** or
**Closed** hands. Each seat can use Human, seeded Random, sampled OSLA, MCTS or
an imported local Neural MCTS model. The game reports the
resolved seed. The table shows a scrollable world map with named cities, links,
numbered disease-colored cube markers, colored `P0`–`P3` player markers and `R`
research-station markers. Select a city for its full counts and occupants. A
compact strip above the map shows deck counts, the current Infection rate as
cards drawn per turn on a highlighted seven-step track, outbreaks out of eight,
and each disease's Active, Cured or Eradicated state in its own color. Use + in
the strip's upper right to fill the screen with the map and status strip; use −
there to return to the cards and actions. The current
observer's permitted hand appears as large city and event cards below the map;
event cards print their effects and free-play timing.
Scroll the row horizontally when needed. A stored Contingency
Planner event appears there too. The action picker sits to the right of the
cards. First choose
a type such as **Drive**, **Direct Flight** or **Play event**. If it has several
legal instances, choose one from the second control and press **Choose action**;
if it has just one, selecting the type applies it directly. Search by
city, player, card or event when the list is long. The map pans in its own area;
the cards and actions remain in place. **Team details** is collapsed until
opened. **Pass**, **End actions**, **Accept move** and **Decline**
are direct buttons because they need no further choice. Event
conversation rounds, consent requests, Forecast ordering and forced discards
appear as separate decisions. The seat-by-seat conversation round occurs once
at the start of each player's turn, with the current player speaking first,
and currently offers only **Pass**. The
active player can play their own Event cards alongside their four regular
actions without spending one. Player draws, Epidemic resolution and Infection
draws proceed without further placeholder Pass choices. Forced discards offer
only card-discard choices; consent requests still require a real choice.
During Forecast, the choices name each previewed Infection city and let its
owner place that card next in the deck order.
When a drawn Infection card places cubes or causes an outbreak, a popup shows
the card, cube additions by city and the outbreak increase. Continue to see
the next decision or draw; **Pause** also stops automatic playback. The map
behind the popup shows the resolved position.
An Epidemic popup appears first when an Epidemic card is drawn. It identifies
the bottom Infection city, the attempted three-cube placement, actual cubes
and any outbreaks, even if prevention stops the placement.

In Closed mode, the ordinary view shows only the current observer's hand. The
spectator view shows no private hand or Forecast preview. **Privileged reveal**
shows all hands and both complete draw decks in top-first order for research
inspection. The deck lists open in a bounded section below the action picker.
**Role abilities** is a collapsed guide in the same area, with a one-line
description for each role. The **Infection discard** list is public, shows the
latest discarded city first, and stays visible without privileged reveal.
Switching human seats on one device is
not a private handoff. State, branch and whole-session files contain ordered
hidden cards and exact chance progress; handle them as privileged files. Use
the shared history controls to review and branch from a recorded position.

## Use from Python

The Python adapter registers Pandemic game operations, permitted numeric
observations, a fixed action mask, native opponents, Rust MCTS and Gymnasium
learner-step episodes. Select `pandemic` with 2–4 players and optional
`{"hands":"Closed"}` parameters. A returned legal action ID is valid only for
the current decision; the mask identifies offered choices. Follow the
[Python setup guide](../setup.md) to build the adapter after changing Rust.

## Train and evaluate

After [Python and PyTorch setup](../setup.md), run the small complete-game
workflow from the repository root:

```powershell
.\.venv\Scripts\python.exe adapters/python/examples/selfplay_train.py --config examples/selfplay/pandemic.json
.\.venv\Scripts\python.exe adapters/python/examples/selfplay_evaluate.py --model results/pandemic-model.json --config examples/evaluation/pandemic.json
```

The [training configuration](../../../examples/selfplay/pandemic.json) selects
two seats and Open hands. Copy it to choose 2–4 seats, `"Open"` or `"Closed"`
hands, search and network sizes, games, parallelism, optimizer, evaluation and
distinct output paths. It runs one complete game and one optimizer update as
a workflow check. To continue a checkpoint whose configuration requests more
cycles, run `selfplay_train.py --resume results/pandemic-training.pt`. For a
fresh run, copy the configuration and choose new output paths. The top-level
seed may be an integer or `null` for OS randomness; omit `parameters.seed`.

The exported JSON is a portable model, the `.pt` file is the completed-cycle
checkpoint, and the results JSON records outcomes, seeds and losses. The
[evaluation configuration](../../../examples/evaluation/pandemic.json) rotates
the candidate against a Random teammate; replace `evaluation.opponent` with
sampled OSLA or MCTS, or use `evaluation.opponents` for a mixed lineup. Reports
give team wins and losses by candidate seat, the candidate's position relative
to the deal-determined first player, and public progress. Truncated games are
separate. Use [the shared training guide](../learning/mcts-selfplay.md) for all
settings and [evaluation guide](../learning/evaluate-mcts-models.md) for lineups.

To play the export with native local inference, run the
[neural match example](../../../examples/matches/neural/pandemic-neural-mcts.json):

```powershell
cargo run --offline --release --features mcts-json,replay,inference --example match_play -- examples/matches/neural/pandemic-neural-mcts.json
```

In the browser, load the matching model JSON and select Neural MCTS for a seat. A model
is specific to seat count, hand mode, rules and encoding. The browser's
portable JSON model limit is 10 MiB; the supplied small model fits. The
[game reference](../../reference/games/pandemic.md#complete-game-learning)
defines value targets, replay validation and resource limits. These examples
verify the workflow; their settings are not a strength recommendation.

## Reference

See the [Pandemic game contract](../../reference/games/pandemic.md) and
[match guide](../running/matches.md).
