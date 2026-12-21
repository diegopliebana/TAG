# Easy setup (Windows)

These steps take a Windows PC from nothing to a working native build. For the
browser and Python workflows, or more detail, see the [full setup guide](setup.md).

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
   with `.\serve-browser.ps1 -Port 8081`, then open <http://127.0.0.1:8081>.
8. **`Missing: Python 3.14`**: install Python 3.14 (step 1 of the
   [Gymnasium section](#optional-python-with-gymnasium)), then open a new PowerShell
   window.
9. **`No module named 'gymnasium'` when training**: run the setup script again with both
   options: `.\tools\setup.ps1 -Profile python -Gym -Neural`.
