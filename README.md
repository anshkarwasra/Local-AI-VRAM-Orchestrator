# Local-AI-VRAM-Orchestrator

A lightweight background service that monitors system resources (GPU utilization, available VRAM, RAM) in real time. When a user sends a prompt, the orchestrator evaluates the current hardware load and dynamically decides whether to route the request to a local quantized model, offload it to the CPU, or queue it until resources free up.

It runs as a small HTTP proxy in front of [Ollama](https://ollama.com):

```
your app  ->  orchestrator (127.0.0.1:8080)  ->  Ollama (localhost:11434)  ->  GPU or CPU
```

## How it works

For each request to `/api/generate` or `/api/chat`, the orchestrator:

1. Looks up the estimated memory needed for the requested model (`modelMemoryGB` in `main.cpp`).
2. Reads free VRAM (NVML) and free RAM (`MemAvailable` on Linux, `GlobalMemoryStatusEx` on Windows), and asks Ollama (`/api/ps`) what is already loaded.
3. Picks a route:
   - **GPU** if the model is already on the GPU, or free VRAM is above the estimate plus 0.5 GB.
   - **CPU** if free RAM is above the estimate plus 2 GB. The request is forwarded with `options.num_gpu = 0`.
   - **Queue** otherwise. The request waits and rechecks every 2 seconds, and returns `503` after 120 seconds.
4. Forwards the request to Ollama and returns its response.

Memory held by models Ollama already has loaded counts as available, since Ollama can evict them.

## Requirements

- An NVIDIA GPU with a current driver
- [Ollama](https://ollama.com) installed and running, with at least one model pulled
- A C++17 compiler
- NVML header and library (`nvml.h`, shipped with the CUDA toolkit)
- [cpp-httplib](https://github.com/yhirose/cpp-httplib) (single header)
- [nlohmann/json](https://github.com/nlohmann/json)

## Project layout

`main.cpp` includes `../cpp-httplib/httplib.h`, so lay the project out like this:

```
Local-AI-VRAM-Orchestrator/
  cpp-httplib/
    httplib.h
  src/
    main.cpp
```

## Configuration

Edit the model table near the top of `main.cpp`. The key must exactly match the model name your client sends:

```cpp
const std::map<std::string, double> modelMemoryGB = {
  {"qwen2.5:7b", 5.5},
};
```

The value is the estimated memory (in GB) the model needs, including KV cache. Check `ollama ps` after loading a model to see its real size. Requests for models not in this table get a `400`.

Other values (port, Ollama address, timeouts, safety margins) are constants in `main.cpp`.

## Linux

### 1. Install dependencies

Arch:

```bash
sudo pacman -S cuda nlohmann-json
```

Debian/Ubuntu:

```bash
sudo apt install nvidia-cuda-toolkit nlohmann-json3-dev
```

Download cpp-httplib:

```bash
mkdir -p cpp-httplib
curl -L https://raw.githubusercontent.com/yhirose/cpp-httplib/master/httplib.h -o cpp-httplib/httplib.h
```

### 2. Build

Arch (CUDA lives in `/opt/cuda`):

```bash
g++ -std=c++17 src/main.cpp -I/opt/cuda/include -lnvidia-ml -lpthread -o vram-orch
```

Debian/Ubuntu: replace `/opt/cuda` with `/usr/local/cuda` or wherever `nvml.h` is on your system.

`libnvidia-ml.so` comes with your NVIDIA driver. If the linker can't find it, install your distro's `nvidia-utils` package.

### 3. Run it as a systemd user service

```bash
install -Dm755 vram-orch ~/.local/bin/vram-orch
mkdir -p ~/.config/systemd/user
cat > ~/.config/systemd/user/vram-orch.service <<'EOF'
[Unit]
Description=VRAM orchestrator

[Service]
ExecStart=%h/.local/bin/vram-orch
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
EOF

systemctl --user daemon-reload
systemctl --user enable --now vram-orch
```

Check it:

```bash
systemctl --user status vram-orch
journalctl --user -u vram-orch -f
```

To start it at boot, before you log in: `loginctl enable-linger $USER`.

After rebuilding, copy the binary again and run `systemctl --user restart vram-orch`.

## Windows

> The code uses the Windows memory API, but the Windows build and service setup have not been tested yet.

### 1. Install dependencies

- Install the latest NVIDIA driver and the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads). It provides `nvml.h` and `nvml.lib`.
- Install Visual Studio with the "Desktop development with C++" workload.
- Download [`httplib.h`](https://github.com/yhirose/cpp-httplib/blob/master/httplib.h) into `cpp-httplib\`.
- Download [`json.hpp`](https://github.com/nlohmann/json/releases) into `third_party\nlohmann\json.hpp`.

### 2. Build

Open "x64 Native Tools Command Prompt for VS" in the project folder:

```bat
cl /std:c++17 /EHsc /O2 src\main.cpp /Ithird_party /I"%CUDA_PATH%\include" "%CUDA_PATH%\lib\x64\nvml.lib" /Fe:vram-orch.exe
```

`nvml.dll` is installed with the NVIDIA driver.

### 3. Run it at logon

From a Command Prompt:

```bat
schtasks /create /tn VramOrch /tr "C:\path\to\vram-orch.exe" /sc onlogon
schtasks /run /tn VramOrch
```

This is the simplest option, but it does not restart the program if it crashes. For a real Windows service with automatic restarts, wrap the executable with [WinSW](https://github.com/winsw/winsw).

## Usage

Point your client at the orchestrator instead of Ollama.

Plain request:

```bash
curl http://127.0.0.1:8080/api/generate \
  -d '{"model":"qwen2.5:7b","prompt":"hi"}'
```

LangChain:

```python
from langchain_ollama import ChatOllama

llm = ChatOllama(model="qwen2.5:7b", base_url="http://127.0.0.1:8080")
```

To see where a request ran, check the `PROCESSOR` column of `ollama ps`.

## Responses

| Status | Meaning |
| --- | --- |
| 200 | Forwarded to Ollama, response returned as-is |
| 400 | Invalid request body or model not in `modelMemoryGB` |
| 502 | Ollama unreachable |
| 503 | Timed out waiting for resources |

## Limitations

- Streaming is disabled (`stream` is forced to `false`) for now.