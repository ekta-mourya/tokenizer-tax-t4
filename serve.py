"""Start or stop a vLLM OpenAI-compatible server on port 8000.

Usage:
    python serve.py start MODEL [--extra="--flag value ..."] [--log logs/name.log]
    python serve.py stop

`start` exits with 0 once the server answers /health, or 1 if it failed (the end
of the log is printed). Pass extra flags as --extra="..." so argparse doesn't
mistake them for its own options.
"""
import argparse
import subprocess
import time
import urllib.request
from pathlib import Path

PORT = 8000
STARTUP_TIMEOUT_S = 900
GPU_IDLE_MIB = 1500  # below this, the previous server has released the GPU

# The [v] and [E] brackets stop pkill/pgrep from matching their own command line.
SERVER_PATTERN = "[v]llm serve"
ENGINE_PATTERN = "[E]ngineCore"


def run_shell(command: str) -> subprocess.CompletedProcess:
    return subprocess.run(command, shell=True, capture_output=True, text=True)


def gpu_memory_used_mib() -> int:
    output = run_shell("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits").stdout
    return max((int(value) for value in output.split() if value.isdigit()), default=0)


def is_healthy() -> bool:
    try:
        urllib.request.urlopen(f"http://localhost:{PORT}/health", timeout=2)
        return True
    except OSError:
        return False


def is_running() -> bool:
    return bool(run_shell(f"pgrep -f '{SERVER_PATTERN}'").stdout)


def stop() -> None:
    run_shell(f"pkill -f '{SERVER_PATTERN}'")
    for _ in range(30):
        time.sleep(2)
        if gpu_memory_used_mib() < GPU_IDLE_MIB:
            return
    # The engine process sometimes outlives the API server and keeps the GPU.
    print("GPU still busy after a graceful stop; force-killing vLLM")
    run_shell(f"pkill -9 -f '{SERVER_PATTERN}'; pkill -9 -f '{ENGINE_PATTERN}'")
    time.sleep(5)


def start(model: str, extra_flags: str, log_path: Path) -> bool:
    stop()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = (f"nohup vllm serve {model} --dtype half --max-model-len 4096 --port {PORT} "
               f"{extra_flags} > {log_path} 2>&1 &")
    print(command)
    subprocess.run(command, shell=True)

    started_at = time.time()
    while time.time() - started_at < STARTUP_TIMEOUT_S:
        if is_healthy():
            print(f"Server up after {time.time() - started_at:.0f} s")
            return True
        if not is_running():
            break
        time.sleep(3)

    print(f"Server failed to start. Last lines of {log_path}:")
    print("".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)[-25:]))
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["start", "stop"])
    parser.add_argument("model", nargs="?")
    parser.add_argument("--extra", default="", help="extra flags passed to `vllm serve`")
    parser.add_argument("--log", type=Path, default=Path("logs/vllm.log"))
    args = parser.parse_args()

    if args.action == "stop":
        stop()
        return
    if not args.model:
        parser.error("start needs a MODEL")
    raise SystemExit(0 if start(args.model, args.extra, args.log) else 1)


if __name__ == "__main__":
    main()
