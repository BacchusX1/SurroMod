#!/usr/bin/env python3
"""
SurroMod Launcher
=================
Starts the frontend dev-server (Vite) from a single Python entry point.

Usage:
    python launcher.py          # install deps (if needed) + start dev server
    python launcher.py --install  # force re-install of npm dependencies
    python launcher.py --build    # create a production build
"""

from __future__ import annotations

import argparse
import os
import platform
import signal
import shutil
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

# ─── Paths ───────────────────────────────────────────────────────────────────

ROOT_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT_DIR / "src" / "frontend"
NODE_MODULES = FRONTEND_DIR / "node_modules"
PACKAGE_JSON = FRONTEND_DIR / "package.json"

# ─── Helpers ─────────────────────────────────────────────────────────────────


def _find_npm() -> str:
    """Return the npm executable path, or exit with a helpful message."""
    npm = shutil.which("npm")
    if npm is None:
        print(
            "\n[ERROR] 'npm' not found on PATH.\n"
            "  Please install Node.js (>= 18) from https://nodejs.org\n"
        )
        sys.exit(1)
    return npm


def _run(cmd: list[str], cwd: Path, *, check: bool = True) -> subprocess.CompletedProcess:
    """Run a command, streaming output to the terminal."""
    print(f"\n  → {' '.join(cmd)}  (in {cwd})\n")
    return subprocess.run(cmd, cwd=cwd, check=check)


def _run_background(cmd: list[str], cwd: Path) -> subprocess.Popen:
    """Start a long-running process in the background in its own process group."""
    print(f"\n  → {' '.join(cmd)}  (in {cwd})\n")
    return subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,  # own process group → clean tree kills
    )


def _kill_process_tree(proc: subprocess.Popen, label: str, timeout: int = 5) -> None:
    """
    Gracefully terminate a process and its entire process group.
    Falls back to SIGKILL if SIGTERM doesn't work within *timeout* seconds.
    """
    if proc.poll() is not None:
        return  # already dead

    pgid = None
    try:
        pgid = os.getpgid(proc.pid)
    except (OSError, ProcessLookupError):
        pass

    # 1) SIGTERM the whole group
    try:
        if pgid is not None:
            os.killpg(pgid, signal.SIGTERM)
        else:
            proc.terminate()
    except (OSError, ProcessLookupError):
        pass

    try:
        proc.wait(timeout=timeout)
        print(f"  ✔ {label} stopped.")
        return
    except subprocess.TimeoutExpired:
        pass

    # 2) SIGKILL the whole group as fallback
    print(f"  ⚠ {label} did not stop in time – force-killing …")
    try:
        if pgid is not None:
            os.killpg(pgid, signal.SIGKILL)
        else:
            proc.kill()
    except (OSError, ProcessLookupError):
        pass

    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass
    print(f"  ✔ {label} killed.")


def _kill_orphans_on_port(port: int) -> None:
    """
    Find and kill any leftover processes listening on *port*.
    Retries until the port is free (up to 3 attempts).
    """
    for attempt in range(3):
        try:
            result = subprocess.run(
                ["lsof", "-ti", f":{port}"],
                capture_output=True, text=True,
            )
        except FileNotFoundError:
            # lsof not available – try fuser as fallback
            try:
                result = subprocess.run(
                    ["fuser", f"{port}/tcp"],
                    capture_output=True, text=True,
                )
            except FileNotFoundError:
                return  # no tool to check

        pids_raw = result.stdout.strip()
        if not pids_raw:
            return  # port is free

        pids = pids_raw.split()
        sig = signal.SIGTERM if attempt < 2 else signal.SIGKILL
        sig_name = "SIGTERM" if sig == signal.SIGTERM else "SIGKILL"
        print(f"  ⚠ Port {port} in use by PID(s) {', '.join(pids)} – sending {sig_name} …")

        for pid_str in pids:
            try:
                os.kill(int(pid_str), sig)
            except (OSError, ProcessLookupError, ValueError):
                pass

        time.sleep(1)


def _cleanup_stale_processes() -> None:
    """Kill any orphaned processes on the backend/frontend ports from a previous run."""
    _kill_orphans_on_port(8000)  # uvicorn backend
    _kill_orphans_on_port(5173)  # Vite frontend


def _port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    """Return True if *host:port* accepts a TCP connection."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _wait_for_backend(
    proc: subprocess.Popen, host: str, port: int, *, timeout: float = 60.0,
) -> bool:
    """Poll the backend port until it accepts connections.

    Returns True once the backend is reachable. Returns False (and prints a
    diagnostic) if the backend exits before binding the port or the timeout
    expires — in that case the caller should abort startup.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            print(
                f"\n[ERROR] Backend exited with code {proc.returncode} "
                f"before binding {host}:{port}.\n"
                f"        Re-run uvicorn manually to see the traceback:\n"
                f"        python -m uvicorn src.backend.server:app "
                f"--host {host} --port {port}\n"
            )
            return False
        if _port_open(host, port):
            return True
        time.sleep(0.25)

    print(
        f"\n[ERROR] Backend did not start listening on {host}:{port} "
        f"within {timeout:.0f}s — aborting.\n"
    )
    return False


# ─── Actions ─────────────────────────────────────────────────────────────────


def install_deps(npm: str, *, force: bool = False) -> None:
    """Install npm dependencies if node_modules is missing or --install flag set."""
    if not PACKAGE_JSON.exists():
        print(f"[ERROR] package.json not found at {PACKAGE_JSON}")
        sys.exit(1)

    if NODE_MODULES.exists() and not force:
        print("  ✔ node_modules already present – skipping install (use --install to force)")
        return

    print("  ⏳ Installing npm dependencies …")
    _run([npm, "install"], cwd=FRONTEND_DIR)
    print("  ✔ Dependencies installed.")


def start_dev_server(npm: str) -> None:
    """Start the Vite dev-server and the Python backend, then open the browser."""
    print("\n🚀 Starting SurroMod …\n")

    # ── Clean up any orphans from a previous run ─────────────────────────
    _cleanup_stale_processes()

    # ── Start Python backend ──────────────────────────────────────────────
    backend_host = "127.0.0.1"
    backend_port = 8000
    backend_cmd = [
        sys.executable, "-m", "uvicorn",
        "src.backend.server:app",
        "--host", "0.0.0.0",
        "--port", str(backend_port),
        "--reload",
        "--reload-dir", "src/backend",
    ]
    print(f"  → Backend: {' '.join(backend_cmd)}")
    # Don't pipe stdout/stderr — let backend logs flow directly to the
    # terminal.  Using _run_background (which pipes stdout) would cause
    # the pipe buffer to fill up during long HP-tuning runs because nobody
    # reads the backend pipe, blocking all logging and freezing requests.
    backend_proc = subprocess.Popen(
        backend_cmd,
        cwd=ROOT_DIR,
        start_new_session=True,
    )

    # ── Wait until the backend is actually listening ─────────────────────
    # Without this gate Vite starts proxying immediately and the browser
    # opens to a wall of "ECONNREFUSED 127.0.0.1:8000" errors while the
    # backend is still warming up (torch / numpy import, FastAPI startup).
    print("  ⏳ Waiting for backend to bind port 8000 …")
    if not _wait_for_backend(backend_proc, backend_host, backend_port):
        _kill_process_tree(backend_proc, "Backend (uvicorn)")
        sys.exit(1)
    print("  ✔ Backend ready.")

    # ── Start Vite frontend ──────────────────────────────────────────────
    print("\n  → Frontend: npm run dev\n")
    proc = _run_background([npm, "run", "dev", "--", "--host"], cwd=FRONTEND_DIR)

    # ── Helper: shut everything down cleanly ──────────────────────────────
    def shutdown() -> None:
        print("\n\n  ⏹ Shutting down …")
        _kill_process_tree(proc, "Frontend (Vite)")
        _kill_process_tree(backend_proc, "Backend (uvicorn)")

    # Read output lines until we see the local URL, then open the browser
    url: str | None = None
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            if "Local:" in line and url is None:
                # Vite prints something like "  ➜  Local:   http://localhost:5173/"
                parts = line.strip().split()
                for part in parts:
                    if part.startswith("http"):
                        url = part
                        break
                if url:
                    print(f"\n  🌐 SurroMod is running at {url}\n")
                    # webbrowser.open shells out to xdg-open which is noisy on
                    # WSL / headless setups (prints a wall of "$browser: not
                    # found" lines) and isn't useful there. Suppress it unless
                    # we're on macOS / Windows where it actually works.
                    try:
                        if sys.platform in ("darwin", "win32"):
                            webbrowser.open(url)
                        else:
                            # Linux / WSL: try opening but silence stderr
                            with open(os.devnull, "w") as devnull:
                                subprocess.Popen(
                                    ["xdg-open", url],
                                    stdout=devnull, stderr=devnull,
                                )
                    except Exception:
                        pass  # opening the browser is a nice-to-have
    except KeyboardInterrupt:
        shutdown()
        return

    # If the Vite process ended on its own, also stop the backend
    proc.wait()
    shutdown()
    if proc.returncode and proc.returncode != 0:
        print(f"\n[ERROR] Dev-server exited with code {proc.returncode}")
        sys.exit(proc.returncode)


def build_production(npm: str) -> None:
    """Create a production build."""
    print("\n📦 Building production bundle …\n")
    _run([npm, "run", "build"], cwd=FRONTEND_DIR)
    print("\n  ✔ Build complete.  Output in src/frontend/dist/")


# ─── CLI ─────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SurroMod Launcher – start the surrogate-model builder UI",
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help="Force re-install of npm dependencies",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Create a production build instead of starting the dev-server",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  ⚙️  SurroMod Launcher")
    print("=" * 60)
    print(f"  Python  : {sys.version.split()[0]}")
    print(f"  Platform: {platform.system()} {platform.machine()}")
    print(f"  Root    : {ROOT_DIR}")

    npm = _find_npm()

    # Check Node.js version
    node_version = subprocess.run(
        ["node", "--version"], capture_output=True, text=True
    ).stdout.strip()
    print(f"  Node.js : {node_version}")
    print(f"  npm     : {npm}")
    print("=" * 60)

    install_deps(npm, force=args.install)

    if args.build:
        build_production(npm)
    else:
        start_dev_server(npm)


if __name__ == "__main__":
    main()
