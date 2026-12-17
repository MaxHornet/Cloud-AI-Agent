<div align="center">

# ☁️ Cloud-Based AI Agent

**Autonomous Local Terminal Coding Agent Powered by Cloud GPU Streaming (Google Colab + `llama.cpp`)**

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![llama.cpp](https://img.shields.io/badge/Backend-llama.cpp%20CUDA%2012-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://github.com/ggml-org/llama.cpp)
[![OpenAI Compatible](https://img.shields.io/badge/API-OpenAI%20Compatible-412991?style=for-the-badge&logo=openai&logoColor=white)](https://platform.openai.com/docs/api-reference)
[![Rich CLI](https://img.shields.io/badge/Terminal-Rich%20%2B%20Prompt%20Toolkit-FF6F00?style=for-the-badge)](https://github.com/Textualize/rich)

<p>
  Run heavy quantized GGUF models on a cloud GPU in Google Colab and stream responses in real time to a lightweight, autonomous coding agent on your own machine.
</p>

[Overview](#-overview) •
[Architecture](#-architecture) •
[Features](#-features) •
[Quick Start](#-quick-start) •
[Modes & XML Tools](#-modes--xml-tools) •
[Configuration](#-configuration)

</div>

---

## ✨ Overview

Running capable 12B+ coding models locally often hits laptop or desktop VRAM limits. This project splits **heavy inference** from **local execution**:

1. **Cloud Inference Server — [`LocalAl(Official_LLamacpp).ipynb`](LocalAl%28Official_LLamacpp%29.ipynb)**  
   Launches a prebuilt CUDA 12 `llama.cpp` server (`ai-dock/llama.cpp-cuda`) on a Google Colab GPU (tested on an NVIDIA Tesla T4), downloads a quantized GGUF model (default: `gemma-4-12B-it-qat-UD-Q4_K_XL.gguf`), and exposes an OpenAI-compatible `/v1` API over **Cloudflare Tunnel** (primary, zero-config) or **ngrok**.

2. **Local Terminal Agent — [`Agent.py`](Agent.py)**  
   Runs directly inside your project directory on Windows, macOS, or Linux. It streams completions token-by-token from the cloud endpoint into a Rich terminal UI and lets the model inspect, patch, create files, and run terminal commands locally in an iterative feedback loop.

> [!TIP]
> You can also point [`Agent.py`](Agent.py) at a local **LM Studio** server (`http://127.0.0.1:1234/v1`) or any other OpenAI-compatible `/v1` endpoint without changing a single line of agent logic.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph Cloud["Cloud GPU Server - Google Colab"]
        direction TB
        M["GGUF Model (Q4_K_XL)"]
        S["llama-server (CUDA 12 / Flash Attn / Q8 KV)"]
        T["Cloudflare or ngrok Tunnel (/v1)"]
        M --> S --> T
    end

    subgraph Local["Local Machine - Agent.py"]
        direction TB
        UI["Rich Live Stream + Prompt Toolkit UI"]
        Mode{"Mode (Tab)"}
        Plan["PLAN Mode (temp 0.7) - Markdown"]
        Build["BUILD Mode (temp 0.1) - XML Parser"]
        Tools["read_file / edit_file / write_file / run_cmd"]
        Mem["Feedback Loop (Last 10 Messages)"]

        UI --> Mode
        Mode -->|PLAN| Plan --> UI
        Mode -->|BUILD| Build --> Tools --> Mem --> Build
    end

    T <-->|"HTTPS Streamed Chat Completions"| UI
```

### How the Loop Works

1. You type a prompt in the terminal (`PLAN` or `BUILD` mode).
2. [`Agent.py`](Agent.py) builds a system prompt containing your OS/shell context (`PowerShell`, `CMD`, or `Bash/Zsh`), working directory, and live relative file tree.
3. A background streaming thread (`_stream_worker`) pulls tokens from the Colab `llama-server` tunnel and renders them smoothly on one updating line via `rich.live.Live`.
4. In **`BUILD`** mode, XML tool tags in the reply are parsed and executed locally. Tool outputs (file contents, patch status, command stdout/stderr, exit codes) are automatically sent back to the model until the task completes.

---

## 🚀 Features

- **Cloud-to-Local Streaming**: Offload GPU compute to Colab while keeping your repository, terminal, and file edits on your local machine.
- **Instant Mode Switching (`Tab`)**: Toggle mid-session between conversational **`PLAN`** mode and autonomous **`BUILD`** mode via `prompt_toolkit`.
- **Real-Time Live Terminal UI**: Animated `Agent is thinking...` indicator, continuous single-line token streaming at 20 FPS, yellow Rich panels for `<plan>` thoughts, and a bottom toolbar showing the active mode and session token estimate.
- **Surgical Search-and-Replace Editing**: Modifies existing files cleanly via `<edit_file>` `<search>` / `<replace>` blocks rather than rewriting entire files.
- **Self-Correcting Command Loop**: Executes shell commands via `<run_cmd>` (`20s` timeout) and feeds exit codes + output back to the agent so it can diagnose and fix errors automatically.
- **Bounded Sliding-Window Context**: Retains the latest `10` messages (`MAX_HISTORY_MESSAGES = 10`) across user turns and tool feedback cycles so long sessions don't overflow the context window.
- **GPU-Tuned Colab Notebook**: Automatically discovers `.so` library paths, enables Flash Attention (`--flash-attn on`) and 8-bit KV cache (`q8_0`), and falls back from `15096` to `4048` context length if VRAM is constrained.

---

## 📂 Repository Structure

```text
.
├── Agent.py                         # Local Rich/Prompt-Toolkit autonomous XML coding agent
├── LocalAl(Official_LLamacpp).ipynb # Colab GPU llama.cpp server + Cloudflare/ngrok tunnel launcher
└── README.md                        # Project documentation
```

---

## ⚡ Quick Start

### 1. Launch the Cloud LLM Server (Google Colab)

1. Open [`LocalAl(Official_LLamacpp).ipynb`](LocalAl%28Official_LLamacpp%29.ipynb) in Google Colab and switch your runtime to a **GPU** (e.g., **T4 GPU**).
2. *(Optional)* **Cloudflare Tunnel** (`trycloudflare.com`) starts automatically with zero credentials. If you also want an **ngrok** backup tunnel, set `NGROK_AUTHTOKEN` in your Colab environment before running.
3. Run the **Start Server!** cell. Once ready, Colab displays an **API Ready** card with your **PRIMARY BASE URL** (for example: `https://<subdomain>.trycloudflare.com/v1`).
4. *(Optional)* Use the **Check Usage** cell (`!nvidia-smi`) to monitor GPU VRAM, and run **Unload Model or Close Server** when done.

### 2. Install Local Dependencies

On your local machine, install the three Python packages required by [`Agent.py`](Agent.py):

```bash
pip install openai rich prompt_toolkit
```

### 3. Configure and Run the Local Agent

Open [`Agent.py`](Agent.py) and paste your Colab tunnel URL (or a local LM Studio server URL) into `LM_STUDIO_URL`:

```python
LM_STUDIO_URL = "https://your-tunnel-url.trycloudflare.com/v1"  # Or http://127.0.0.1:1234/v1
API_KEY = "lm-studio"
MODEL_NAME = "local-model"
```

Navigate to the project folder you want the agent to work inside and launch it:

```bash
python Agent.py
```

- Press **`Tab`** anytime to switch between **`PLAN`** and **`BUILD`** modes.
- Type `exit` or `quit` to end the session.

---

## 🛠️ Modes & XML Tools

### Operating Modes

| Mode | Prompt | Temperature | Purpose |
| :--- | :--- | :---: | :--- |
| **`PLAN`** *(default)* | `You [PLAN] >` | `0.7` | Senior Software Architect persona. Explains concepts, designs solutions, and outputs standard Markdown without executing tools. |
| **`BUILD`** | `You [BUILD (Auto)] >` | `0.1` | Autonomous Developer persona. Reasons inside `<plan>` blocks and executes file/shell tools in an automated feedback loop. |

### Supported XML Tools (`BUILD` Mode)

| Tag | Action | Notes |
| :--- | :--- | :--- |
| `<plan>...</plan>` | Displays agent reasoning | Rendered in a yellow Rich panel titled **Agent Plan**. |
| `<read_file path="..." />` | Reads a local file | Feeds full file text back into the agent's context. |
| `<edit_file path="...">...</edit_file>` | Search-and-replace patch | Uses `<search>...</search>` and `<replace>...</replace>` for exact matching edits. |
| `<write_file path="...">...</write_file>` | Creates or overwrites a file | Automatically creates missing parent directories. |
| `<run_cmd>...</run_cmd>` | Runs a shell command | `20s` timeout; feeds exit code and up to `2000` chars of stdout/stderr back to the agent. |

<details>
<summary><b>Example XML Tool Output Generated in BUILD Mode</b></summary>

```xml
<plan>
Inspect main.py before adding the CLI argument parser.
</plan>
<read_file path="main.py" />
```

```xml
<edit_file path="main.py">
<search>
def calculate_total(x, y):
    return x + y
</search>
<replace>
def calculate_total(x, y):
    tax = 1.05
    return (x + y) * tax
</replace>
</edit_file>
<run_cmd>python main.py</run_cmd>
```

</details>

---

## ⚙️ Configuration

### [`Agent.py`](Agent.py)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `LM_STUDIO_URL` | `"https://your-tunnel-url.trycloudflare.com/v1"` | OpenAI-compatible `/v1` base URL from your Colab tunnel or local LM Studio server. |
| `API_KEY` | `"lm-studio"` | API key sent by the OpenAI client (any dummy string works when server auth is disabled). |
| `MODEL_NAME` | `"local-model"` | Model identifier passed to `/v1/chat/completions`. |
| `DEBUG_ERRORS` | `False` | Set `True` to print raw streaming exceptions instead of the friendly connection hint. |
| `MAX_HISTORY_MESSAGES` | `10` | Sliding window limit keeping the last 10 messages across turns and tool-feedback steps. |

### [`LocalAl(Official_LLamacpp).ipynb`](LocalAl%28Official_LLamacpp%29.ipynb)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `MODEL_URL` | `gemma-4-12B-it-qat-UD-Q4_K_XL.gguf` | Hugging Face GGUF download URL (swappable with any GGUF model). |
| `MODEL_FILENAME` | `None` | Auto-inferred from `MODEL_URL` when `None`. |
| `MODEL_DIR` | `Path("./model")` | Directory where the downloaded GGUF file is cached. |
| `HOST` / `PORT` | `"0.0.0.0"` / `8000` | Bind address and port for `llama-server`. |
| `N_CTX_FIRST` / `N_CTX_FALLBACK` | `15096` / `4048` | Initial context window with automatic retry fallback for 16 GB VRAM GPUs. |
| `NGROK_AUTHTOKEN` | `""` *(env var)* | Optional environment variable for enabling the secondary ngrok tunnel. |

---

## ⚠️ Safety & Notes

> [!WARNING]
> **Autonomous Local Execution:** In **`BUILD`** mode, [`Agent.py`](Agent.py) executes `<run_cmd>` commands with `shell=True` and writes/patches files directly in your current working directory without per-action confirmation prompts. Run it inside a version-controlled or isolated workspace, and stay in **`PLAN`** mode when you only want architectural advice.

> [!NOTE]
> - **File Tree Filtering:** `get_file_tree()` automatically skips `.git`, `__pycache__`, `node_modules`, `venv`, `.env`, `.vscode`, `build`, `dist`, `.DS_Store`, `agent.py`, and `package-lock.json`.
> - **Token Counter:** The bottom toolbar displays an approximate session output token count (`len(full_response) // 4`).
> - **Colab Session Lifetime:** Cloudflare Quick Tunnel URLs change each time you restart the Colab notebook, so remember to update `LM_STUDIO_URL` in [`Agent.py`](Agent.py) for each new Colab session.
