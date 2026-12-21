# Run the cooperative adviser experiment

This separate native experiment runs The Game, Hanabi or Pandemic with Random
players. It can deliver static text, text computed by game-specific Rust
rules, or one response from a local llama.cpp model to every seat before the
first game action. **Advice is off by default.** The ordinary match, browser
and Python workflows work independently of this experiment.

Commands below run in PowerShell from the repository root. Complete the
[native setup](../setup.md) first. `--offline` uses dependencies already in the
local Cargo cache; omit it when preparing a machine that needs to download
dependencies through your normal setup process.

## Run without advice

```powershell
cargo run --offline --manifest-path experiments/cooperative-adviser/Cargo.toml -- --game thegame --players 2 --seed 41
```

This runs an ordinary two-player The Game match. The output shows the resolved
game seed, a seed for each Random player, the number of accepted actions, the
result and any game score. Leaving out `--seed 41` obtains one seed from the
operating system and prints it; copy that integer to repeat the run.
You can also write `--adviser off` explicitly. In off mode, the experiment does
not load an advice file or create an advice event.

## Deliver static advice

Create the `.scratch` directory if it is absent, then run:

```powershell
New-Item -ItemType Directory -Force .scratch | Out-Null
cargo run --offline --manifest-path experiments/cooperative-adviser/Cargo.toml -- --game thegame --players 2 --seed 41 --adviser static --trace .scratch/thegame-advice.json
```

The experiment reads [The Game's advice file](../../../experiments/cooperative-adviser/advice/thegame.txt),
delivers that text to all seats before the first action, and writes a JSON
trace. Enabling static advice requires `--trace PATH`; the parent directory
must exist. This version does not ask for revised advice during the game.

The built-in files for [Hanabi](../../../experiments/cooperative-adviser/advice/hanabi.txt)
and [Pandemic](../../../experiments/cooperative-adviser/advice/pandemic.txt) are
selected automatically with `--game hanabi` or `--game pandemic`. For a
closed-hand Pandemic game, add `--hands closed`. Pandemic defaults to open
hands. The Game accepts 1 to 5 players, Hanabi 2 to 5 and Pandemic 2 to 4.

To try your own wording, create a UTF-8 text file and pass it explicitly:

```powershell
Copy-Item experiments/cooperative-adviser/advice/thegame.txt .scratch/my-advice.txt
cargo run --offline --manifest-path experiments/cooperative-adviser/Cargo.toml -- --game thegame --players 2 --seed 41 --adviser static --advice-file .scratch/my-advice.txt --trace .scratch/my-advice-run.json
```

Edit `.scratch/my-advice.txt` between runs. Give each new run a different trace
path. Advice files must contain nonblank UTF-8 text of at most 4,096 bytes.
The experiment checks this text format, but it does not understand the advice or
verify its factual claims. When writing advice, use only facts available to
every player; do not assert hidden cards, hands or deck order. The selected
file is read before play; a missing or invalid file stops an enabled run before
the first move. An off-mode run never reads an advice file.

## Generate advice with Rust rules

The `basic` ruleset has one function per supported game. Run it for Hanabi:

```powershell
cargo run --offline --manifest-path experiments/cooperative-adviser/Cargo.toml -- --game hanabi --players 2 --seed 41 --adviser rules --ruleset basic --trace .scratch/hanabi-rules.json
cargo run --offline --manifest-path experiments/cooperative-adviser/Cargo.toml -- --replay .scratch/hanabi-rules.json
```

The rule function receives a **shared observation**: a projection of facts
available to every player at that position. For example, it can read Hanabi's
public clue count and clue history, but it does not receive card faces from a
teammate's hand. Pandemic's projection includes open hands only in the open-hand
variant; it excludes a player's retained private Forecast knowledge. This
projection is not a determinization: unknown cards are left unknown, not filled
in with sampled guesses. The ruleset returns free-form text, which is delivered
to every player through the same experiment channel as static advice.

To implement another ruleset, open
[`experiments/cooperative-adviser/src/rules.rs`](../../../experiments/cooperative-adviser/src/rules.rs).
Implement its `AdviceRules` trait, then find the `pub fn named(game, name)`
function in that same file. This function maps the name supplied by `--ruleset`
to a Rust implementation. It currently recognizes only `"basic"` and creates
`BasicRules(game)`. Add another match arm for your new implementation, for
example `"my_rules" => Ok(Box::new(MyRules(game)))`, then run with
`--ruleset my_rules` after rebuilding the package.

The new implementation's `advise` method receives only `SharedObservation`,
never `State` or a simulation fork. Use `data()` to inspect the versioned
game-specific fields. The `BasicRules` implementation in the same file provides
an example for each supported game.

## Ask a local llama.cpp model

Complete the [Windows model setup](local-adviser-model-windows.md) and leave
`.\tools\adviser\start-server.ps1` running on the **same computer** as this Rust
experiment. It uses port 8081 and the model alias `adviser-qwen3-4b` by default.
Then, from the repository root, run:

```powershell
New-Item -ItemType Directory -Force .scratch | Out-Null
cargo run --offline --manifest-path experiments/cooperative-adviser/Cargo.toml -- --game thegame --players 2 --seed 41 --adviser local --trace .scratch/thegame-local.json
cargo run --offline --manifest-path experiments/cooperative-adviser/Cargo.toml -- --replay .scratch/thegame-local.json
```

The Rust client sends one versioned **common-public view** at game start to
`127.0.0.1:8081/v1/chat/completions`. It derives a sampler seed from the resolved game seed,
requests a short answer, checks the response, and records the exact text and
public view in the trace. Replay uses that recorded text and does not contact
the server. The request uses only loopback; a server on another computer is
not reachable through this option.

The default model alias is `adviser-qwen3-4b`. If you start a
[different model](local-adviser-model-windows.md#use-a-different-model), add
`--model` with the name that the start script prints. If you chose a
different server port, add `--model-port N`. `--model-timeout-seconds N`
defaults to 120; `--model-max-tokens N` defaults to 2048. A server failure,
timeout, blank answer or answer cut off at the token limit stops the run before
the first move. The model may still make incorrect or unsupported claims;
inspect the recorded advice before using it as research input.

The client uses a small HTTP/1.1 implementation for the local server. It
expects a nonstreaming JSON response with `Content-Length` or connection
closure and limits the response to 128 KiB. It does not support chunked
transfer encoding. The current llama.cpp server interface is documented in
its [server reference](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).

## Let an AI player use the text

Advice generation and advice use are separate. The experiment coordinator
produces one text message for all seats. The player-side
[`AdvisedAgent` adapter](../../../experiments/cooperative-adviser/src/consumer.rs)
owns an ordinary AI agent and an `AdviceInterpreter` for that agent type.
`deliver_to_all` passes the same text to every adapter before play. For each
seat, `prepare` interprets the text into a typed update without changing the
agent. If every seat accepts it, `apply` receives `&mut A` and installs that
update in its underlying agent. Subsequent choices still go through the
ordinary `Agent::choose` interface and the game's legal action list.

The text has no automatic meaning: the interpreter must define which wording
it recognizes and what typed change each recognized instruction causes. The
adapter is generic over the AI agent type; it is not tied to MCTS.

**Can an interpreter install a heuristic that has already been implemented?**
It can use the underlying agent's existing configuration API. There is no
universal `Agent::set_heuristic` method. The available paths are:

| AI agent | Existing way to supply a heuristic | Current limit |
|---|---|---|
| [OSLA](../../../src/agents/osla.rs) | Pass a state evaluator to `OslaAgent::new(evaluator, seed)`. | No public evaluator setter after construction. |
| [MCTS](../../../src/search/mcts/engine/setup.rs) | Register a state evaluator with `EvaluatorRegistry::register_state`, or an action evaluator with `register_action`. Choose its `EvaluatorSpec` in `Settings` (`state_evaluator`, `progressive_bias`, `puct_preferences`, `expansion` or `rollout`), then call `MctsAgent::new(settings, &registry)`. | Evaluators are built at construction. `settings()` is read-only; there is no public live evaluator setter. |
| Your own agent | Give it a setter or an owned heuristic field, then call that from `AdviceInterpreter::apply(&mut agent, update)`. | The agent defines what the update means and when it is safe to apply. |

For an existing OSLA or MCTS agent, an interpreter can select a known
evaluator and construct the agent with it **before play**. The interpreter's
`apply` method has a mutable reference to the agent, but that does not grant
access to its private fields. Replacing a running search agent during a match
would also have to preserve its random-number and evaluator progress; this
adapter does not implement such a midgame replacement.

The [consumer test](../../../experiments/cooperative-adviser/tests/consumer.rs)
is at `experiments/cooperative-adviser/tests/consumer.rs`. Its
`advice_reaches_each_agent_and_changes_its_choice` test defines a small
`ChoiceAgent`: the interpreter changes its `choose_last` setting, and the test
checks that its first accepted action differs from an unadvised run. Another
test delivers text to a `RandomAgent` without changing its policy. These tests
demonstrate the receiver mechanism; they do not install a new OSLA or MCTS
evaluator.

`run_match_advised` connects these adapters to the current experiment runner.
This is a Rust library entry point. The current CLI still constructs Random
agents with delivery-only receivers, so the commands above record advice but
do not make those players act on it. If an interpreter changes agent decisions,
replay must reconstruct that same agent and interpreter; the current CLI replay
reconstructs only Random agents.

## Command options

| Option | Meaning |
|---|---|
| `--game thegame\|hanabi\|pandemic` | Required for a new run; selects the game. |
| `--players N` | Number of seats; defaults to 2. |
| `--seed N` | Master integer seed; omission asks the operating system for one. |
| `--hands open\|closed` | Pandemic hand visibility; defaults to open. |
| `--adviser off\|static\|rules\|local` | Advice source; defaults to off. |
| `--model NAME` | llama.cpp model alias for local advice; defaults to `adviser-qwen3-4b`. |
| `--model-port N` | Local llama.cpp port; defaults to 8081. |
| `--model-timeout-seconds N` | Local request timeout; defaults to 120. |
| `--model-max-tokens N` | Maximum generated local-model tokens; defaults to 2048. |
| `--ruleset NAME` | Programmatic ruleset when `--adviser rules`; defaults to `basic`. |
| `--advice-file PATH` | Select another static text file; used only with `--adviser static`. |
| `--trace PATH` | Write a JSON trace; required whenever advice is enabled. |
| `--replay PATH` | Verify a saved trace; use alone, without the other options. |

## Replay and inspect a run

```powershell
cargo run --offline --manifest-path experiments/cooperative-adviser/Cargo.toml -- --replay .scratch/thegame-advice.json
Get-Content .scratch/thegame-advice.json -Raw
```

Replay uses the advice text saved in the trace, so it still works if the source
text file has changed or disappeared. It runs the game again with the recorded
seeds and checks the actions, outcome, score, public advice view and final RNG
progress. Exact replay is established for the same engine, experiment package
and dependency versions. The trace also records the game's rules version.

The trace's `advice.public_view` records the projected shared observation.
Version 2 contains game-specific common facts, including open Pandemic hands
and Hanabi clue masks, while excluding private hands and deck order. Older
version 1 traces used only each game's `PublicState` and remain replayable.
Read `advice.public_view_version` before interpreting the fields. Traces are
research records and should be handled as experiment data.

## Current limits

Static or programmatic text is **delivered and recorded**, but the Random players do not
interpret it. Existing MCTS also has no free-text interpreter. Identical seed
and setup therefore produce identical moves with advice on or off. The CLI
currently runs one game per invocation with Random players and delivers advice
only at game start. Configurable local/remote source profiles, midgame revisions
and player interpretation of advice remain future capabilities.

For source code and package-level details, see the
[experiment package](../../../experiments/cooperative-adviser/README.md).
