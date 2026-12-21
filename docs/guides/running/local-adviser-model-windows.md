# Set Up a Local Adviser Model (Windows)

This guide installs a language model that runs on your own computer, and uses it to give
advice in a cooperative game: The Game, Hanabi or Pandemic. The model runs in
[llama.cpp](https://github.com/ggml-org/llama.cpp), a free program for running language
models locally. You do not need Python, Docker, the CUDA Toolkit or any account.

> [!NOTE]
> The model's advice is given to every player at the start of the game and saved, but
> **the current Random players do not act on it**. See
> [current limits](cooperative-adviser.md#current-limits).

## Contents

1. [Check what you need](#1-check-what-you-need)
2. [Install llama.cpp and the model](#2-install-llamacpp-and-the-model)
3. [Start the model](#3-start-the-model)
4. [Test the model](#4-test-the-model)
5. [Run a game with advice](#5-run-a-game-with-advice)

**Further information**

- [Use another port](#use-another-port)
- [Use a different model](#use-a-different-model)
  - [Let the model think](#let-the-model-think)
  - [Switch between installed models](#switch-between-installed-models)
- [Change the settings](#change-the-settings)
- [Remove the model](#remove-the-model)

**Problems?** See the [Appendix: Errors](#appendix-errors).

## 1. Check what you need

| Requirement | Details |
|---|---|
| Windows | 64-bit Windows 10 or 11, with an Intel or AMD processor |
| Graphics card | NVIDIA, ideally with 8 GB of video memory |
| NVIDIA driver | Version 551.61 or later |
| Disk space | About 6 GB while installing, 4.5 GB afterwards |
| This project | Steps 1 to 5 of [Setup and Getting Started](../setup.md), which install Rust and download the repository |

To see your graphics card, its memory and the driver version, open PowerShell and run:

```powershell
nvidia-smi
```

If the command is not found or the driver is too old, install the latest driver from
[NVIDIA](https://www.nvidia.com/Download/index.aspx) and restart. `CUDA Version` in the
output is what the driver supports; you do not need to install CUDA.

## 2. Install llama.cpp and the model

Open PowerShell in the repository folder and run:

```powershell
.\tools\adviser\setup.ps1
```

This checks your graphics card and driver, then downloads about 3.7 GB: llama.cpp and the
[Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) model. It
verifies each file and does not need administrator rights. If the download stops, run the
same command again to resume it.

Everything is saved in the `.local-llm` folder of the repository, which Git ignores. To use
another folder or drive, add `-InstallDir`, and use it again in step 3:

```powershell
.\tools\adviser\setup.ps1 -InstallDir D:\local-llm
```

This installs the default model. To choose another one, add its name with `-Model`. For
example, this installs a larger model (a 5 GB download):

```powershell
.\tools\adviser\setup.ps1 -Model Qwen/Qwen3-8B-GGUF
```

See [Use a different model](#use-a-different-model) for how to choose one.

**Check:** the script ends with `Setup complete`. You can check the installation again at
any time with:

```powershell
.\tools\adviser\setup.ps1 -Check
```

## 3. Start the model

Close other programs that use the graphics card heavily, such as games, then run:

```powershell
.\tools\adviser\start-server.ps1
```

This starts the default model. If you installed another one in step 2, start it with the
same `-Model` option:

```powershell
.\tools\adviser\start-server.ps1 -Model Qwen/Qwen3-8B-GGUF
```

Some models, including this one, can "think" before answering. To turn that on, add
`-Thinking` to the command. See [Let the model think](#let-the-model-think) for details.

**Check:** wait for the message `listening on http://localhost:8081`. The first start can
take a minute or more; later ones take a few seconds. Leave this window open while you use
the model, and press **Ctrl+C** in it when you want to stop.

The model only accepts requests from your own computer.

## 4. Test the model

Open a **second** PowerShell window in the repository folder and run:

```powershell
.\tools\adviser\test-server.ps1
```

**Check:** it prints the model's name, a short answer and the time it took:

```text
Model: adviser-qwen3-4b
Answer: Communication helps in cooperative board games by allowing players to share strategies, ...
Time: 0.6 seconds
```

The first answer after installing can take up to a minute. Your answer and time may differ.

You can also chat with the model in your web browser at <http://127.0.0.1:8081>.

A fluent answer shows that the model works, not that what it says is correct.

## 5. Run a game with advice

In the second window, with the model still running:

```powershell
New-Item -ItemType Directory -Force .scratch | Out-Null
cargo run --manifest-path experiments/cooperative-adviser/Cargo.toml -- --game thegame --players 2 --seed 41 --adviser local --trace .scratch/thegame-local.json
```

This starts a two-player match of The Game. The model receives only the information that
every player can see, and its advice is saved with the whole game in the `--trace` file.

The first run also builds the experiment. **Check:** the output includes `advice=local` and
the name of the trace file:

```text
game=TheGame players=2 seed=41 actions=28 results=[Loss, Loss] score=... advice=local
agent_seeds=[14873797093642526444, 10062913280885648799]
trace=.scratch/thegame-local.json
```

Losing is normal here, because the players choose random moves.

To read the advice:

```powershell
(Get-Content .scratch/thegame-local.json -Raw -Encoding UTF8 | ConvertFrom-Json).advice.text
```

You should see up to a few sentences of advice about the starting position.

To repeat the saved game and check that it gives the same result, which does not need the
model:

```powershell
cargo run --manifest-path experiments/cooperative-adviser/Cargo.toml -- --replay .scratch/thegame-local.json
```

**Check:** it prints `Replay verified: 28 actions; advice events: 1`.

For the other games, use `--game hanabi` or `--game pandemic`, and a different `--trace`
file for each run, because an existing file is replaced. See [Run the cooperative adviser experiment](cooperative-adviser.md) for
all the options.

## Use another port

The model uses port 8081, so it can run at the same time as the
[browser version of the games](../setup.md#optional-browser-graphic-mode), which uses 8080.
If another program already uses 8081, choose a different port, such as 8082, and give it to
all the commands:

```powershell
.\tools\adviser\start-server.ps1 -Port 8082
.\tools\adviser\test-server.ps1 -Port 8082
cargo run --manifest-path experiments/cooperative-adviser/Cargo.toml -- --game thegame --players 2 --seed 41 --adviser local --model-port 8082 --trace .scratch/thegame-8082.json
```

Run the first command in its own window. The chat page is then at <http://127.0.0.1:8082>.

## Use a different model

You can install almost any chat model published in **GGUF** format on
[Hugging Face](https://huggingface.co/models?library=gguf). Give its name to both scripts
with `-Model`:

```powershell
.\tools\adviser\setup.ps1 -Model unsloth/gemma-3-1b-it-GGUF:Q4_K_M
.\tools\adviser\start-server.ps1 -Model unsloth/gemma-3-1b-it-GGUF:Q4_K_M
```

The name has two parts:

- **Repository** (`unsloth/gemma-3-1b-it-GGUF`): the name at the top of the model's Hugging
  Face page. It usually ends in `GGUF`.
- **Version** (`Q4_K_M`): how much the model is compressed. Higher numbers are usually more
  accurate, but bigger. If you leave it out, the script uses `Q4_K_M`. If it cannot find the
  version, it lists the ones available.

To choose a model:

- **Size:** for a card with 8 GB of video memory, look for files up to about 5 GB. Larger
  ones may still work, but more slowly.
- **Type:** choose a chat model, often called `Instruct` or `it`.
- **Not supported:** models that need a Hugging Face account, or that are split into several
  files.

Two models also have a short name:

| Name | Model | Download |
|---|---|---|
| `4b` (default) | [Qwen3-4B-Instruct-2507](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF), version Q5_K_M | 2.9 GB |
| `8b` | [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B-GGUF), version Q4_K_M | 5 GB |

**In step 5**, add `--model` with the model's name to the `cargo run` command, so that the
trace file records which model gave the advice. The scripts print this name for you, for
example:

```text
In the adviser experiment, add: --model gemma-3-1b-it-q4_k_m
```

### Let the model think

Some models can "think" before answering. The start script turns this off when the model
allows it, so that answers are quicker. To turn it on, add `-Thinking`:

```powershell
.\tools\adviser\start-server.ps1 -Model Qwen/Qwen3-8B-GGUF -Thinking
```

The game command stays the same as without thinking.

- Answers take longer, and the trace file saves only the final advice, not the thinking.
- The default model cannot think, so `-Thinking` does not work with it.
- The adviser program allows up to 2048 tokens per answer, including the thinking. In our
  tests, two Qwen3 models used about 500 to 1100. If another model needs more, see
  error 9 in the [Appendix](#appendix-errors).

### Switch between installed models

Installing a model **does not remove the others**, so you can keep as many as fit on your
disk. The model you use is the one you start:

```powershell
# The default model
.\tools\adviser\start-server.ps1

# Another installed model
.\tools\adviser\start-server.ps1 -Model unsloth/gemma-3-1b-it-GGUF:Q4_K_M
```

To switch, press **Ctrl+C** in the model's window, then start the other one. The `--model`
option of the `cargo run` command only records the name; it does not change which model
answers.

To compare models, use the same game, players and `--seed`, so they all receive the same
position.

To see which models are installed, or to free disk space, open the `models` folder inside
`.local-llm`. The `4b` and `8b` models are single files there, and each other repository has
its own folder. Delete the file or folder of a model you no longer want.

## Change the settings

Options for `start-server.ps1`:

| Option | Meaning |
|---|---|
| `-Model NAME` | Which model to start, with the same name used to install it; default `4b`. See [Use a different model](#use-a-different-model). |
| `-Port 8082` | Port to use; default 8081. See [Use another port](#use-another-port). |
| `-Context 2048` | How much text the model can handle at once, in tokens; default 4096. Lower values use less video memory. |
| `-GpuLayers auto` | How much of the model runs on the graphics card: `all`, `auto` or a number of layers. Default `all` for the `4b` model and `auto` for the others. |
| `-Thinking` | Lets the model think before answering; off by default. See [Let the model think](#let-the-model-think). |
| `-InstallDir D:\local-llm` | Folder chosen during the installation |

For everything else llama.cpp can do, see its
[server reference](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).

## Remove the model

Stop the model, then delete the `.local-llm` folder, or the one you chose with
`-InstallDir`. Nothing else is installed on your computer.

## Appendix: Errors

1. **"Running scripts is disabled on this system"**: see the first error in the
   [setup guide](../setup.md#appendix-errors).
2. **`nvidia-smi was not found`, or the driver version is too old**: install the latest
   driver from [NVIDIA](https://www.nvidia.com/Download/index.aspx) and restart.
3. **A download fails, or a file does not match its checksum**: run `setup.ps1` again. It
   resumes an unfinished download and replaces a damaged file.
4. **`Not enough disk space`**: free some space, or choose another drive with `-InstallDir`.
5. **`Could not find ... on Hugging Face`, or `Could not choose one file`**: check the name
   you gave to `-Model`. See [Use a different model](#use-a-different-model).
6. **`Port 8081 is already in use`**: another program is using it, perhaps a model you
   already started. Stop that one, or [use another port](#use-another-port).
7. **The model runs out of video memory**: close other programs that use the graphics card.
   If that is not enough, start it with `-Context 2048`, and then also with
   `-GpuLayers auto`, which is slower, or choose a smaller model.
8. **`No answer from http://127.0.0.1:8081`, or `ConnectionRefused` in step 5**: check that
   the window from step 3 is still open and ready, and that all commands use the same port.
9. **`local model response reached its token limit`**: the answer, including any thinking,
   was longer than 2048 tokens. Start the model without `-Thinking`, or start it with
   `-Context 8192` and add `--model-max-tokens 4096` to the `cargo run` command. A larger
   context uses more video memory.
10. **The advice is wrong**: this is expected at times. Compare it with the
    information the model received, which is saved in the trace file under
    `advice.public_view`.
