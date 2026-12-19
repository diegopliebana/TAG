# Set up a local adviser language model on Windows

This guide is for the second machine: Windows 11, an RTX 2060 SUPER with 8 GB
of video memory, 32 GB of RAM and about 98 GB free on `D:`. It installs
[llama.cpp](https://github.com/ggml-org/llama.cpp), a program that runs a
language model locally, and
[Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).
The model is stored as a **GGUF** file, a format llama.cpp can load. `Q5_K_M`
names a compressed version of the weights; its file is about 2.89 GB.

After these steps, you can chat with the model in a browser and call its local
HTTP endpoint. **The repository's cooperative adviser CLI can call this local
model at game start.** It also accepts static text and Rust rules. The
[adviser experiment guide](cooperative-adviser.md#ask-a-local-llamacpp-model)
shows the command.

Perform these steps manually **on the second machine**. You do not need
Python, PyTorch, Docker, the CUDA Toolkit or a Hugging Face account. Internet
access is needed for the downloads; model inference then runs locally.

## 1. Check the NVIDIA driver

Open **Start**, type **PowerShell**, open it, and run:

```powershell
nvidia-smi
```

Look for **GeForce RTX 2060 SUPER**, approximately **8192 MiB** total memory,
and the driver version. The CUDA 12.4 build below needs a compatible NVIDIA
driver. [NVIDIA lists version 551.61 or later](https://docs.nvidia.com/cuda/archive/12.4.0/cuda-toolkit-release-notes/index.html)
for CUDA 12.4 on Windows. If yours is older, download the Windows driver for
this GPU from [NVIDIA](https://www.nvidia.com/Download/index.aspx), install
it, restart and rerun `nvidia-smi`. The `CUDA Version` shown by `nvidia-smi`
describes driver capability; it does not mean you installed the CUDA Toolkit.
If the command is missing, check the NVIDIA driver installation first.

## 2. Make folders on D:

Run these commands in PowerShell:

```powershell
New-Item -ItemType Directory -Force D:\local-llm\llama | Out-Null
New-Item -ItemType Directory -Force D:\local-llm\models | Out-Null
New-Item -ItemType Directory -Force D:\local-llm\downloads | Out-Null
```

The `llama` folder holds the program and DLLs; `models` holds GGUF files;
`downloads` holds temporary ZIPs. Replace `D:` throughout if you use another
drive.

## 3. Download llama.cpp

1. Open the [official llama.cpp releases page](https://github.com/ggml-org/llama.cpp/releases).
   Open a release and expand **Assets**. Use **the same release** for both
   downloads in the next step.
2. Download the **Windows x64 (CUDA 12)** program ZIP, named approximately
   `llama-b<release>-bin-win-cuda-12.4-x64.zip`, and the matching **CUDA 12.4
   DLLs** ZIP, named `cudart-llama-bin-win-cuda-12.4-x64.zip`. Save both to
   `D:\local-llm\downloads`. Choose x64, CUDA 12.4; avoid CUDA 13 and ARM64
   for this machine.
3. In File Explorer, right-click each ZIP and choose **Extract All**. Copy
   the extracted folder's contents containing `llama-server.exe` to
   `D:\local-llm\llama`. Copy the extracted CUDA DLL files into that **same**
   folder. Keep the program ZIP's companion DLLs there too.
4. Verify in PowerShell:

   ```powershell
   Test-Path D:\local-llm\llama\llama-server.exe
   & D:\local-llm\llama\llama-server.exe --version
   ```

The first command should print `True`; the second should print a version.
No administrator terminal or PATH change is needed. If Windows asks whether
to run the downloaded executable, check that the ZIP came from the official
release page. If a later release changes the asset layout, consult the
[llama.cpp server documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).

## 4. Download the model

1. Open the [GGUF files page](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/tree/main).
2. Find **`Qwen3-4B-Instruct-2507-Q5_K_M.gguf`**, open its file page, click
   **Download**, and save it in `D:\local-llm\models`. Only this one GGUF
   file is needed.
3. Check the file:

   ```powershell
   Get-Item D:\local-llm\models\Qwen3-4B-Instruct-2507-Q5_K_M.gguf |
       Select-Object Name, Length
   ```

`Length` should be roughly **2.89 billion bytes**. If the browser added
`(1)` to the filename, use the actual filename in the next command. A tiny
file usually means a web page or incomplete download was saved. The
[original model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
explains the model; the linked GGUF page supplies the compressed file.

## 5. Start the server

Close other GPU-intensive programs. In PowerShell, enter this command. The
backtick at each line's end continues the command on the next line:

```powershell
& D:\local-llm\llama\llama-server.exe `
    -m D:\local-llm\models\Qwen3-4B-Instruct-2507-Q5_K_M.gguf `
    -c 4096 -np 1 -ngl all `
    --alias adviser-qwen3-4b `
    --host 127.0.0.1 --port 8080
```

Wait for the listening message. Keep this window open while using the model.
Press **Ctrl+C** there to stop it. `-m` points to the GGUF file; `-c 4096`
sets the context token limit; `-np 1` allows one request at a time; `-ngl all`
asks llama.cpp to place model layers on the GPU. `--alias` names the model
for API requests. `127.0.0.1` accepts requests only from this machine.

The GGUF file size is not the total video-memory requirement: the context
cache and processing buffers also use VRAM. If loading runs out of GPU memory,
close other GPU applications, retry with `-c 2048`, then try `-ngl auto`
instead of `-ngl all`. Automatic placement may use system RAM and run more
slowly. Check actual GPU memory use with `nvidia-smi` in another window.

## 6. Test chat and HTTP

On the **second machine**, open `http://127.0.0.1:8080` in a browser. The
llama.cpp chat page should appear. Ask a simple question. A fluent response
proves that generation works; it does not establish that the answer is correct.
The model cannot know the current game position until given its public view.

To test the HTTP endpoint, keep the server running and open a **second**
PowerShell window. Run:

```powershell
$request = @{
    model = 'adviser-qwen3-4b'
    messages = @(
        @{ role = 'system'; content = 'Give brief advice. State uncertainty clearly.' }
        @{ role = 'user'; content = 'For The Game, why can playing a card within 10 of a pile top help?' }
    )
    max_tokens = 120
    temperature = 0
} | ConvertTo-Json -Depth 5

$reply = Invoke-RestMethod `
    -Uri 'http://127.0.0.1:8080/v1/chat/completions' `
    -Method Post `
    -ContentType 'application/json' `
    -Body $request

$reply.choices[0].message.content
```

You should see text. `max_tokens` limits the response length and
`temperature = 0` reduces sampling variation. This uses llama.cpp's
[OpenAI-compatible chat endpoint](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).
For **connection refused**, check that the first window still runs and both
commands use port `8080`. For **model not found**, check the `--alias` value.

## 7. Use the response with the current adviser experiment

Use the [local adviser command](cooperative-adviser.md#ask-a-local-llamacpp-model)
with `--adviser local --trace PATH`. Rust sends the common-public view to this
server and records the model's answer. Check its claims against the recorded
view, especially any mention of hidden hands or deck order. Current Random
players record advice but do not change moves because of it. Adding an
advice-aware player remains a separate implementation task.

Run the game experiment on this same machine: `127.0.0.1` means the computer
where the Rust process runs. This local source deliberately uses loopback.

## 8. Optional: compare Qwen3-8B

After the 4B model works, download only `Qwen3-8B-Q4_K_M.gguf` (about
5.03 GB) from the [official Qwen3-8B GGUF files page](https://huggingface.co/Qwen/Qwen3-8B-GGUF/tree/main)
to `D:\local-llm\models`. Stop the 4B server with **Ctrl+C**, then run:

```powershell
& D:\local-llm\llama\llama-server.exe `
    -m D:\local-llm\models\Qwen3-8B-Q4_K_M.gguf `
    -c 4096 -np 1 -ngl auto `
    --alias adviser-qwen3-8b `
    --host 127.0.0.1 --port 8080
```

Use `adviser-qwen3-8b` in the HTTP request. This model may exceed available
VRAM; `-ngl auto` can put some work in RAM. The
[model card](https://huggingface.co/Qwen/Qwen3-8B-GGUF) explains its thinking
mode. For brief adviser responses, append `/no_think` to the user message.
Compare both models on **the same public positions** and record the prompt,
model file, context size, response time and incorrect claims. We have not
measured speed or advice quality on this machine.

## Common problems

| Symptom | Check |
|---|---|
| `llama-server.exe` is missing | Look inside the extracted ZIP's nested folder and copy the executable and companion DLLs to `D:\local-llm\llama`. |
| A CUDA DLL is missing | Get the matching CUDA 12.4 DLL ZIP from the **same release**; put the DLLs beside the executable. |
| Server uses CPU only | Check `nvidia-smi` and the server's offload messages; confirm that you downloaded the x64 CUDA build and its DLLs. |
| GPU out-of-memory error | Close other GPU work, reduce `-c` to `2048`, or use `-ngl auto`. |
| Model fails to load | Check the complete `.gguf` filename and expected size. |
| Browser cannot connect | Keep the server running; open `http://127.0.0.1:8080` on the **same** PC. |
| Output is confidently wrong | Provide relevant public rules and view; check claims against the actual game state. |

For later releases and further settings, use the
[llama.cpp server reference](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).
