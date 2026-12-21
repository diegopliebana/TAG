# Setup and Getting Started

This guide takes a Windows PC from nothing to running games, then explains the commands
used in the other guides. Follow steps 1 to 5 in order; everything after them is optional.

## Contents

**Setup**

1. [Install Rust](#1-install-rust)
2. [Install Visual Studio 2022 with the C++ tools and Windows SDK](#2-install-visual-studio-2022-with-the-c-tools-and-windows-sdk)
3. [Clone the repository](#3-clone-the-repository)
4. [Open PowerShell in the cloned folder](#4-open-powershell-in-the-cloned-folder)
5. [Run the setup script](#5-run-the-setup-script)

**Optional installs**

- [What else can I install?](#what-else-can-i-install)
- [Optional: Browser (graphic mode)](#optional-browser-graphic-mode)
- [Optional: Python with Gymnasium](#optional-python-with-gymnasium)
- [Optional: Python with neural training](#optional-python-with-neural-training)

**Commands and further information**

- [Understanding the commands](#understanding-the-commands)
- [Verify the tools](#verify-the-tools)
- [Manual and additional setup](manual-setup.md) (separate page): install without the setup
  script, extra tools for developers, plotting and presentations, and Linux/macOS commands

**Problems?** See the [Appendix: Errors](#appendix-errors).

## 1. Install Rust

1. Download the **x64** `rustup-init.exe` from
   [rust-lang.org/tools/install](https://rust-lang.org/tools/install/) and run it.
   On an ARM PC, choose the ARM64 version.
2. If it says the **Visual Studio C++ prerequisites** are missing, choose one:
   - **Quick install via the Visual Studio Community installer**: installs the C++
     tools and Windows SDK for you. You can then just run the checks in step 2.
   - **Manually install the prerequisites**: continue with Rust now, then follow
     step 2.
3. At the installation menu, choose **1) Proceed with standard installation**. The
   defaults are the ones you need:

   | Option | Value |
   |---|---|
   | Default host triple | `x86_64-pc-windows-msvc` (`aarch64-pc-windows-msvc` on ARM) |
   | Default toolchain | `stable` |
   | Profile | `default` |
   | Modify PATH variable | `yes` |

4. Open a **new** PowerShell window and check the installation:

   ```powershell
   rustup show
   rustc --version
   cargo --version
   ```

   `rustup show` should list a `stable-...-msvc` toolchain as the default.

| Problem | Solution |
|---|---|
| `cargo` or `rustc` is not recognized | Close every PowerShell window and open a new one. If it persists, add `%USERPROFILE%\.cargo\bin` to your user PATH. |
| No default toolchain is configured | Run `rustup default stable`. |
| The default toolchain ends in `-gnu` | Run `rustup default stable-msvc`. |

**Optional:** if you want a Rust IDE for editing and debugging, you can install
[RustRover](https://www.jetbrains.com/rust/download/). It is not needed for this setup.

## 2. Install Visual Studio 2022 with the C++ tools and Windows SDK

Rust needs the Microsoft C++ linker and the Windows SDK to build programs. The free
Community edition is enough. In PowerShell, run:

```powershell
winget install --id Microsoft.VisualStudio.2022.Community -e
```

Then add both components in one go (also if Visual Studio 2022 was already installed):

1. Open **Visual Studio Installer** from the Start menu and select **Modify** next to
   Visual Studio 2022.
2. Tick **Desktop development with C++**.
3. Before applying, look at the installation details on the right and make sure these
   are both ticked:
   - **MSVC v143 - VS 2022 C++ x64/x86 build tools**
   - **Windows 11 SDK** (or Windows 10 SDK); if there are several, pick the newest
4. Select **Modify** to install everything.

**Check:** this should list at least one SDK version, such as `10.0.22621.0`:

```powershell
Get-ChildItem "${env:ProgramFiles(x86)}\Windows Kits\10\Lib" -Name
```

## 3. Clone the repository

This needs [Git for Windows](https://git-scm.com/install/windows). If `git --version`
fails, install Git and open a new PowerShell window. Then go to the folder where you
keep your projects and run:

```powershell
git clone https://github.com/diegopliebana/TAG.git
```

## 4. Open PowerShell in the cloned folder

Open a normal PowerShell window (administrator rights are not needed) and go to the
folder you cloned, for example:

```powershell
cd D:\git\TAG
```

## 5. Run the setup script

```powershell
.\tools\setup.ps1 -Profile native
```

This downloads the project's Rust libraries, builds the games and agents, and plays a
sample match. It needs internet access. Setup is complete when the match finishes
without an error. If something fails, see the [list of errors](#appendix-errors).

> [!TIP]
> **You can stop installing here** if all you need is to run single games and
> tournaments in headless mode (no graphics). Continue with:
>
> - **[Run matches](running/matches.md)**: pick a game and its agents, and play it once
>   or many times.
> - **[Run tournaments](running/tournaments.md)**: compare several agents over one or
>   more games.
>
> For graphics or Python, see [what else you can install](#what-else-can-i-install).

## What else can I install?

Each of these is optional and builds on the steps above. Install only what you need:

| Option | What it lets you do |
|---|---|
| [Browser](#optional-browser-graphic-mode) | Play and watch games with graphics, against people or AI agents, and review replays. |
| [Python: Gymnasium](#optional-python-with-gymnasium) | Control games from Python through the Gymnasium interface, for example to train your own reinforcement learning agent. |
| [Python: neural training](#optional-python-with-neural-training) | Train neural network agents with PyTorch, then use them in matches, tournaments or the browser. |

To check an installation without installing or building anything, add `-Check` to its
setup command, for example `.\tools\setup.ps1 -Profile python -Gym -Check`. It lists
anything missing and how to install it.

## Optional: Browser (graphic mode)

The games run inside your web browser, on your own computer. You need Chrome or Edge,
and Python to serve the page (any Python 3 version works for this).

1. Check that Python is available:

   ```powershell
   python --version
   ```

   If it is not, install the
   [Python Install Manager](https://www.python.org/downloads/windows/), run
   `pymanager install 3.14`, follow its PATH prompts and open a new PowerShell window.

2. From the repository folder, install the browser tools and build the browser version:

   ```powershell
   .\tools\setup.ps1 -Profile browser
   ```

   This adds Rust's WebAssembly target and the `wasm-bindgen` tool, then builds the
   games for the browser. It needs internet access, and the first run can take several
   minutes.

3. Start the local server and leave that window open:

   ```powershell
   .\serve-browser.ps1
   ```

4. Open <http://127.0.0.1:8080> in Chrome or Edge, select **New game**, choose a game
   and who plays each seat, and press **Start game**.

Press **Ctrl+C** in the PowerShell window to stop the server. Next time, you only need
steps 3 and 4; repeat step 2 after changing or updating the Rust code.

See [Play and review games in the browser](running/browser.md) for replays, saved games
and display options.

## Optional: Python with Gymnasium

[Gymnasium](https://gymnasium.farama.org/) is a standard Python interface for
reinforcement learning. Your Python code chooses the moves for one player, and the
framework plays the others and returns the observations and rewards.

A game does not work with Gymnasium automatically. It needs to provide:

- **Observations**: what the player can see, as arrays of numbers with a fixed shape
  and range, without revealing hidden information.
- **Actions**: a fixed number for every possible move, and which moves are legal now.
- **Rewards**: a value for the learner when the game ends. By default this comes from
  the result: +1 for a win, -1 for a loss and 0 for a draw. Hanabi uses its final score
  instead.
- **Registration**: the game has to be added to the Python adapter, so it can be
  created and played from Python.

This is already done for the following games, and **any new game will need it too** (see
[Add learning support to a game](../reference/learning/adding-support.md)):

- [Tic-Tac-Toe](games/tictactoe.md) (`tictactoe`)
- [Connect 4](games/connect4.md) (`connect4`)
- [Can't Stop](games/cantstop.md) (`cantstop`)
- [Love Letter](games/loveletter.md) (`loveletter`)
- [Sushi Go!](games/sushigo.md) (`sushigo`)
- [The Game](games/thegame.md) (`thegame`)
- [Pandemic](games/pandemic.md) (`pandemic`)
- [Hanabi](games/hanabi.md) (`hanabi`)

To set it up:

1. Check that **Python 3.14** is installed. Other versions, older or newer, do not work
   here, but you can keep them installed alongside it:

   ```powershell
   py -3.14 --version
   ```

   If it is not, install the
   [Python Install Manager](https://www.python.org/downloads/windows/) if you do not
   have it, then run the following and open a new PowerShell window:

   ```powershell
   pymanager install 3.14
   ```

2. From the repository folder, run the setup script:

   ```powershell
   .\tools\setup.ps1 -Profile python -Gym
   ```

   This creates a Python environment in the `.venv` folder, separate from your other
   Python installations. It then installs NumPy and Gymnasium there and builds the
   Python version of the games. It needs internet access. At the end, it prints the
   list of available games.

3. Check that it works by playing one game of Connect 4 with random moves:

   ```powershell
   .\.venv\Scripts\python.exe adapters/python/examples/play_episode.py --seed 42
   ```

   You should see:

   ```text
   Episode master seed: 42
   learner reward=1.0, results=[3, 1], steps=8
   ```

Run your own scripts with `.\.venv\Scripts\python.exe` as well, so they can find the
games. Repeat step 2 after changing or updating the Rust code.

See [Collect learner episodes](learning/episodes-and-collection.md) to write your own
scripts, choose opponents and run several games at once.

## Optional: Python with neural training

This lets you train your own neural network agents with
[PyTorch](https://pytorch.org/). In the main workflow, called **self-play**, an MCTS
agent plays against itself and a network learns from those games. The trained network
then guides the search of a **Neural MCTS** agent.

Example training configurations are included for all eight games. A new game needs the
same support described in the [Gymnasium section](#optional-python-with-gymnasium), and
its own training configuration.

1. Check that **Python 3.14** is installed, as in step 1 of the
   [Gymnasium section](#optional-python-with-gymnasium).

2. From the repository folder, run the setup script with **both** options, because the
   training code also uses Gymnasium:

   ```powershell
   .\tools\setup.ps1 -Profile python -Gym -Neural
   ```

   If you already set up Gymnasium, this adds PyTorch to the same `.venv` folder. It
   needs internet access and about 800 MB of disk space. It installs the CPU version of
   PyTorch, so you do not need a graphics card or CUDA.

3. Check that it works by training a very small Pandemic model, which takes a few
   seconds:

   ```powershell
   .\.venv\Scripts\python.exe adapters/python/examples/selfplay_train.py --config examples/selfplay/pandemic.json --max-cycles 1
   ```

   It finishes by printing `"completed_cycles": 1` and the files it saved in the
   `results` folder:

   | File | Use |
   |---|---|
   | `pandemic-model.json` | The trained model, to load into an agent |
   | `pandemic-training.pt` | Continue training later |
   | `pandemic-results.json` | Training settings and results |

4. Play two games with your new model:

   ```powershell
   cargo run --release --features mcts-json,replay,inference --example match_play -- examples/matches/neural/pandemic-neural-mcts.json
   ```

   It should report `completed 2/2 games`. Expect it to lose: this model is only a
   check that everything works, and a useful one needs much more training.

To train on another game, use its file from `examples/selfplay/` in step 3. Training
**replaces** any earlier files with the same names, including the Tic-Tac-Toe, Connect 4
and Can't Stop models that come with the repository. To keep them, copy the
configuration and change its `output` file names.

The [browser](#optional-browser-graphic-mode) accepts trained models for every game except Hanabi.
Matches and tournaments accept them for Tic-Tac-Toe, Connect 4, The Game and Pandemic.

See [Train a Neural MCTS model](learning/mcts-selfplay.md) to configure and continue
training, and [Train a model](learning/README.md) for the other training methods.

## Understanding the commands

Cargo is Rust's build and dependency tool, comparable to using Maven or Gradle
for a Java project. It reads `Cargo.toml` to find programs, libraries and dependencies.
Run these commands from the repository root unless a guide says otherwise.

For example:

```powershell
cargo run --release --example random -- 7 8
```

| Part | Meaning and when to use it |
|---|---|
| `cargo run` | Build a program if needed, then run it. Cargo reuses an up-to-date build. `cargo build` only builds; `cargo test` builds and runs tests. |
| `--release` | Compile optimized code. Compilation usually takes longer, but simulations and search generally run faster. Use it for experiments and performance measurements. Omit it during development for faster compilation and easier debugging. This selects a build profile, not a publication or deployment action. |
| `--example random` | Select the Rust example program named `random`, defined in this repository. Other guides select programs such as `match_play` or `tournament`. |
| `--` | End Cargo's options. Everything after this separator is passed to the selected program. |
| `7 8` | Arguments for `random`: player 0's agent seed, followed by player 1's agent seed. Their meaning depends on the program; see its argument reference. |

For a first run, `cargo run --example random -- 7 8` is enough. Omitting
`--release` selects the development profile. Ordinary native development outputs
are under `target/debug/`; release outputs are under `target/release/`.

Other build options used in the manuals:

| Option or command | Meaning and when to use it |
|---|---|
| `--features mcts-json,replay` | Enable named optional parts of the Rust package. Here, `mcts-json` enables JSON search configuration and `replay` enables replay support. `inference` enables native portable-model inference. Follow the feature list shown for your workflow. |
| `-p tag-browser` | Select a package in the Cargo workspace, which groups related Rust packages. This selects the browser adapter rather than the default package. |
| `--manifest-path adapters/python/Cargo.toml` | Select a particular package manifest instead of the one Cargo would find from the current directory. The Python adapter has its own manifest. |
| `--target wasm32-unknown-unknown` | Build for WebAssembly in the browser instead of the host operating system. The corresponding Rust target must be installed first. |
| `--offline` | Forbid Cargo from accessing the network. All required dependency versions and registry information must already be cached locally. This is optional; omit it for normal use so Cargo can download missing dependencies. |
| `cargo fetch` | Download the locked dependencies in advance without building the project. Useful before working offline; dependencies for a separate manifest need a separate fetch. |
| `--locked` | Require Cargo to use an existing lockfile without changing dependency resolution; fail if it would need updating. In `cargo install`, this uses the tool package's supplied lockfile. It does not itself disable network access. |

`--offline` controls dependency access; it does not change game rules, seeds or
agent behavior, and is not required to repeat an experiment. A cache populated
for one platform or feature selection may still lack dependencies for another.
For the selected workflow, fetch/build while online before relying on offline use.

Python commands such as `.\.venv\Scripts\python.exe -m pip install ...` use the
interpreter inside the project's virtual environment, keeping its packages separate
from other Python installations. `-m NAME` runs an installed Python module;
`-c "..."` executes the quoted Python code. `maturin develop` builds the Rust
extension and installs it into that environment. Its `--release` and `--offline`
options select an optimized Rust build and prevent Cargo network access, respectively.
`$env:NAME = ...` sets an environment variable in the current PowerShell session;
the adapter build uses these variables to select the Python environment.

In option references, `[value]` means an optional argument; do not type the square
brackets. Names such as `NAME` and `ARGS...` are placeholders to replace, not
literal command arguments. Paths are relative to the repository root; quote a
path containing spaces. Python program options such as `--seed` belong directly
after the script name and need no Cargo separator.

## Verify the tools

Run the commands for the parts you installed. Each one should print a version number.

For the basic setup (steps 1 to 5):

```powershell
rustc --version
cargo --version
git --version
```

For the browser:

```powershell
python --version
wasm-bindgen --version
```

For Python with Gymnasium, and with neural training (last line):

```powershell
py -3.14 --version
.\.venv\Scripts\python.exe -c "import numpy; print(numpy.__version__)"
.\.venv\Scripts\python.exe -c "import gymnasium; print(gymnasium.__version__)"
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__)"
```

To check the developer tools as well, see the
[complete list](manual-setup.md#verify-the-tools).

## Appendix: Errors

1. **"Running scripts is disabled on this system" (`UnauthorizedAccess`)**: Windows
   blocks PowerShell scripts by default, even for administrators. Allow local scripts
   for your user account, answer **Y** if asked, and run the setup script again:

   ```powershell
   Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
   .\tools\setup.ps1 -Profile native
   ```

   To allow scripts only until you close the current window, use this instead:

   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   ```

2. **The script "is not digitally signed"**: Windows has marked it as downloaded from
   the internet. Unblock it and try again:

   ```powershell
   Unblock-File .\tools\setup.ps1
   ```

3. **`Missing: cargo` or `Missing: rustc`**: install Rust (step 1), then open a new
   PowerShell window.
4. **``linker `link.exe` not found``**: install the C++ tools (step 2).
5. **`cannot open input file 'kernel32.lib'`**: install the Windows SDK (step 2).
6. **`Missing: python`, or `python` opens the Microsoft Store**: install Python (step 1
   of the [browser section](#optional-browser-graphic-mode)), then open a new PowerShell
   window.
7. **The browser server cannot start because port 8080 is in use**: choose another port
   with `.\serve-browser.ps1 -Port 8090`, then open <http://127.0.0.1:8090>.
8. **`Missing: Python 3.14`**: install Python 3.14 (step 1 of the
   [Gymnasium section](#optional-python-with-gymnasium)), then open a new PowerShell
   window.
9. **`No module named 'gymnasium'` when training**: run the setup script again with both
   options: `.\tools\setup.ps1 -Profile python -Gym -Neural`.
