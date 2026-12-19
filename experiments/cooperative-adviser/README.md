# Cooperative adviser experiment

For runnable commands, options, trace inspection and current limits, use the
[cooperative adviser guide](../../docs/guides/running/cooperative-adviser.md).

This separate Rust package delivers static, rule-generated or local-model text to all seats before a native
game starts. It currently supports The Game, Hanabi and Pandemic with Random
player controllers. Its default is **off**. The normal `tag-rust` matches,
Python adapter and browser do not load this package or its advice files.

From the repository root, run an ordinary game without advice:

```powershell
cargo run --offline --manifest-path experiments/cooperative-adviser/Cargo.toml -- --game thegame --players 2 --seed 41
```

Enable a static file and save the complete advice/move trace:

```powershell
cargo run --offline --manifest-path experiments/cooperative-adviser/Cargo.toml -- --game thegame --players 2 --seed 41 --adviser static --trace .scratch/thegame-advice.json
cargo run --offline --manifest-path experiments/cooperative-adviser/Cargo.toml -- --replay .scratch/thegame-advice.json
```

The built-in files are `advice/thegame.txt`, `advice/hanabi.txt` and
`advice/pandemic.txt`. Choose another file with `--advice-file PATH`. That path
is read only when `--adviser static` is selected; an absent or invalid path
does not affect an off-mode game. Enabled games require `--trace` so the exact
text can be replayed after its source file changes. The trace contains the
resolved game and per-seat agent seeds, rules version, advice, the initial common-public view,
every accepted action, outcome, score and final RNG snapshots. Treat traces as
experiment records. The current projection includes only public game facts.

Select programmatic advice with `--adviser rules --ruleset basic --trace PATH`.
The [`AdviceRules` interface](src/rules.rs) receives the shared observation and
returns text. Register another named Rust ruleset in `rules::named`.

Select a separately running local llama.cpp model with `--adviser local --trace
PATH`. The default endpoint is `127.0.0.1:8080`, and the default model alias
is `adviser-qwen3-4b`. The [local model guide](../../docs/guides/running/local-adviser-model-windows.md)
sets up the server. The Rust client is in [`local_model.rs`](src/local_model.rs).
The saved response replays without a server. This source currently runs once
at game start; Random players still ignore the advice.

For AI players that use advice, [`AdvisedAgent` and `AdviceInterpreter`](src/consumer.rs)
provide a separate, generic Rust library adapter. `deliver_to_all` prepares a
typed effect for every seat and gives each interpreter mutable access to its
underlying agent. The current CLI still uses Random players that ignore text;
its replay reconstructs those players. See the [usage guide](../../docs/guides/running/cooperative-adviser.md#let-an-ai-player-use-the-text).

`--game hanabi` and `--game pandemic` use the other static files. Pandemic
defaults to open hands; pass `--hands closed` for its closed-hand variant.
Omitting `--seed` resolves one integer from operating-system randomness and
prints it. All seats receive identical text at game start. Advice delivery is
an experiment event and uses no game action, turn, card or clue token.

**What this implementation demonstrates:** off-mode parity with the ordinary runner,
file or rule delivery, public-view isolation and exact trace replay. The built-in
Random controller and existing MCTS do not interpret prose. The advice has no
effect on their choices yet. New traces use a version 2 common-public view that
includes shared facts such as open Pandemic hands; version 1 traces remain
replayable. A future study must choose a text-consuming player controller.
