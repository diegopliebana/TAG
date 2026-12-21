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
> Playing in the browser and training neural agents need the extra tools in the
> [full setup guide](setup.md).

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
