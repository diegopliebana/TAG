# Manual and Additional Setup

Most users only need [Setup and Getting Started](setup.md). This page covers installing
each part without the setup script, extra tools for developers, and the
Linux/macOS commands. Run all commands from the repository root.

## Contents

- [Manual setup: Rust](#manual-setup-rust)
- [Manual setup: Browser](#manual-setup-browser)
- [Manual setup: Python](#manual-setup-python)
- [Other developer tools](#other-developer-tools)
- [Optional benchmark plots](#optional-benchmark-plots)
- [Optional presentation previews](#optional-presentation-previews)
- [Equivalent POSIX-shell commands](#equivalent-posix-shell-commands)
- [Verify the tools](#verify-the-tools)

## Manual setup: Rust

The `native` profile runs the following build and example. To do it manually:

```powershell
cargo fetch
cargo build --release --features mcts-json,replay,inference
```

Check the installation with a supplied matchup:

```powershell
cargo run --release --features mcts-json,replay --example match_play -- examples/matches/random-vs-osla.json
```

## Manual setup: Browser

The `browser` profile installs the Wasm tools and runs
`tools/browser/build.ps1`. For manual setup, install the Wasm tools:

```powershell
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.129 --locked
```

Then follow [build and play](running/browser.md). Browser inference needs no Python/PyTorch
process; `serve-browser.ps1` uses Python only to serve the local application files.

## Manual setup: Python

The `python` profile performs these steps using the pins in
`adapters/python/pyproject.toml`. For manual setup, the current adapter uses
CPython 3.14. Install the base packages first:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "numpy==2.5.4" "maturin==1.15.0"
cargo fetch --manifest-path adapters/python/Cargo.toml
```

For Gymnasium episodes, install `gymnasium==1.4.0`. For neural workflows, install
Gymnasium and also the CPU PyTorch package with
`.\.venv\Scripts\python.exe -m pip install "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu`.

Build/install the Rust adapter into that environment:

```powershell
$env:VIRTUAL_ENV = (Resolve-Path .venv).Path
$env:PYO3_PYTHON = (Resolve-Path .venv/Scripts/python.exe).Path
.\.venv\Scripts\python.exe -m maturin develop --release --manifest-path adapters/python/Cargo.toml
.\.venv\Scripts\python.exe -c "import tag_rust; print(tag_rust.registered_games())"
```

Repeat the adapter build after changing Rust. Python source edits are available
through the editable installation. Choose a [training workflow](learning/README.md).

## Other developer tools

These are only needed for the browser tests and the Java comparisons, not for playing
games or training agents.

| Tool | Needed for | How to install |
|---|---|---|
| Node.js | JavaScript/Wasm and graphical tests | On [Node's download page](https://nodejs.org/en/download), select version **24**, Windows and your architecture; run the `.msi` installer with PATH integration. The suite was validated with 24.21.0. |
| JDK 21 + Maven | Optional Java/Rust comparisons | Install the **JDK 21** Windows MSI from [Eclipse Temurin](https://adoptium.net/temurin/releases/?version=21), enabling PATH and JAVA_HOME in [Custom Setup](https://adoptium.net/installation/windows). Download/extract a [Maven binary ZIP](https://maven.apache.org/download.cgi) and add its `bin` directory to your user PATH, following [Maven installation](https://maven.apache.org/install.html). |

To edit PATH, search Windows for **Edit environment variables for your account**,
select **Path → Edit → New**, and add the installed tool's `bin` directory. Use
your installation location; `JAVA_HOME` points to the JDK directory, without `bin`.

The Java tools are not needed for ordinary Rust tests or playing games. Their
configuration belongs in the [comparison-tool instructions](../../tools/java-comparison/README.md).
No npm packages, browser-driver installation or CUDA setup is needed for the
current browser tests and CPU training workflows. Cargo manages Rust dependencies
through the repository manifests/lock files; do not install each library manually.

## Optional benchmark plots

The measurement reports include ready-made figures. To regenerate plots locally,
install Matplotlib into the Python environment (the recorded version is 3.11.2):

```powershell
.\.venv\Scripts\python.exe -m pip install "matplotlib==3.11.2"
```

Matplotlib is needed only by plotting tools, not by the engine, browser or training.

## Optional presentation previews

The editable PowerPoint generator uses Python's standard library. Its optional
`--preview` mode uses Pillow and installed Arial/Consolas fonts on Windows:

```powershell
.\.venv\Scripts\python.exe -m pip install Pillow
```

Pillow generates layout previews; PowerPoint reads the editable PPTX separately.

## Equivalent POSIX-shell commands

The recorded runtime checks use Windows. On a POSIX host with a working Rust
toolchain/native linker and Python 3.14 already installed, use these shell
equivalents. They describe command syntax; they are not a separate claim of
Linux/macOS runtime validation.

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install "numpy==2.5.4" "maturin==1.15.0"
cargo fetch
cargo fetch --manifest-path adapters/python/Cargo.toml
VIRTUAL_ENV="$PWD/.venv" PYO3_PYTHON="$PWD/.venv/bin/python" .venv/bin/python -m maturin develop --release --manifest-path adapters/python/Cargo.toml
.venv/bin/python -c 'import tag_rust; print(tag_rust.registered_games())'
```

For episodes, add `.venv/bin/python -m pip install "gymnasium==1.4.0"`.
For neural workflows, also add
`.venv/bin/python -m pip install "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu`.
The Windows setup script has no POSIX counterpart yet.

Cargo/Node commands elsewhere are the same. Replace the Windows interpreter path
with `.venv/bin/python`; `.exe` binary suffixes and PowerShell launchers are
Windows-specific. Serve browser files with
`.venv/bin/python -m http.server 8080 --bind 127.0.0.1 --directory web` instead of
the PowerShell launcher. Install missing host tools using their platform-specific
vendor instructions; do not assume Windows wheels/bindings work on another host.

## Verify the tools

```powershell
rustc --version
cargo --version
py -3.14 --version
python --version
wasm-bindgen --version
node --version
git --version
.\.venv\Scripts\python.exe -c "import numpy; print(numpy.__version__)"
.\.venv\Scripts\python.exe -c "import gymnasium; print(gymnasium.__version__)"
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__)"
java -version
javac -version
mvn -version
```

Check only the tools you installed: `gymnasium` and `torch` belong to the `-Gym` and
`-Neural` options, and the Java commands are only for the optional Java comparisons.
The setup script's `-Check` mode performs the package checks for the selected profile.

The graphical test command is `node tools/browser/test-browser.mjs`;
build the Wasm files first using the [browser manual](running/browser.md).

Details: [Python builds/debugging](../reference/python/setup.md),
[browser tools and checks](../../web/README.md).
