# Hanabi

## Run

From the repository root, run two seeded native matches with rotated seats:

```powershell
cargo run --offline --features mcts-json,replay --example match_play -- examples/matches/hanabi.json
```

The example reports the resolved game and agent seeds, per-seat results and
the team's firework score.

## Rules

In this cooperative game, players build five fireworks in color order from
1 through 5. On each turn, give a clue, discard a card or play a card. Three
failed plays end the game; emptying the deck starts one final turn per player.
The [publisher's rules](https://rnrgames.com/Content/RRGames/images/ProductRules/hanabiRules.pdf)
govern the five-color base game implemented here.

## Configure the game

Choose 2-5 players. The first player defaults to seat 0 and can be changed.
Enter an integer game seed or use `auto` for operating-system randomness.
Each AI seat also has a seed. Random and clue-aware are baseline controllers;
native matches and tournaments also accept `osla`, a one-step lookahead agent;
native MCTS uses observer-consistent sampled worlds.

## Play in the browser

Build and serve the browser as shown in the [setup guide](../setup.md), then
select Hanabi. The current observer's own cards show `Hidden card` with their
known possible colors and numbers; teammates' cards are face up. Choose an
offered clue, play or discard button. Clue buttons name their target, color or
number and matching visible positions. The board shows fireworks, clues,
strikes, deck size, discards, clue history and final turns.

The observer selector changes which hand is hidden. Public view hides every
hand. The separate privileged reveal shows all hands and the deck. Exported
state, branch and session files include hidden information; use the shared
history and fork controls to inspect or continue a position.

## Use from Python

After [building the Python adapter](../setup.md), create and step a game:

```python
from tag_rust.engine.api import create
with create("hanabi", {"seed": 42}, players=2) as game:
    view = game.observe(game.next_player, ("hands", "knowledge", "context"))
    game.apply(int(view.offered_action_ids[0]), position=game.position)
```

The observer's own card faces are encoded as zero, while its clue knowledge
and teammates' visible cards remain available. Native MCTS and Gym learner
steps use the same Rust action and observation mapping.

## Train and evaluate

The [self-play example](../../../examples/selfplay/hanabi.json) runs a small
two-seat PyTorch cycle with checkpoint and model export:

```powershell
.\.venv\Scripts\python.exe adapters/python/examples/selfplay_train.py --config examples/selfplay/hanabi.json
```

The example's master seed is 42; omit it or use `null` to resolve and report
an operating-system seed. Checkpoint resume and frozen-model evaluation use
the shared [self-play workflow](../../reference/learning/mcts-selfplay.md).
The model's team value is the 0-25 score scaled to -1..1, while reports retain
the original firework score and rule outcome.

## Reference

The [Hanabi game contract](../../reference/games/hanabi.md) defines actions,
observations, scoring and native agents.
