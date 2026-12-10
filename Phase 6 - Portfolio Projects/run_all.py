"""Launcher terpadu untuk menjalankan semua proyek Phase 6 (P01, P02, dan P03) sekaligus."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = BASE_DIR.parent

SCRIPTS = [
    (
        "P01 Research Assistant (UI: http://localhost:8501)",
        BASE_DIR / "p01_research_assistant" / "run.py",
        ".venv",
        ("streamlit", "openai", "chromadb", "pdfplumber", "dotenv"),
    ),
    (
        "P02 Autonomous Agent   (UI: http://localhost:8502 | API: http://127.0.0.1:8001)",
        BASE_DIR / "p02_autonomous_agent" / "run.py",
        ".venv",
        ("streamlit", "openai", "langgraph", "fastapi", "uvicorn", "requests", "dotenv"),
    ),
    (
        "P03 Content Studio     (UI: http://localhost:8503 | API: http://127.0.0.1:8002)",
        BASE_DIR / "p03_content_studio" / "run.py",
        ".venv-crewai",
        ("streamlit", "crewai", "langchain_openai", "fastapi", "uvicorn", "requests", "dotenv"),
    ),
]


def python_executable(environment: str) -> Path:
    environment_dir = WORKSPACE_DIR / environment
    if os.name == "nt":
        return environment_dir / "Scripts" / "python.exe"
    return environment_dir / "bin" / "python"


def stop_processes(processes: list[tuple[str, subprocess.Popen]]) -> None:
    for _, process in processes:
        if process.poll() is not None:
            continue
        try:
            if os.name == "nt":
                process.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                os.killpg(process.pid, signal.SIGINT)
        except ProcessLookupError:
            pass

    for _, process in processes:
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                process.kill()
            else:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            process.wait()


def missing_modules(interpreter: Path, modules: tuple[str, ...], cwd: Path) -> list[str]:
    check_code = (
        "import importlib.util, sys; "
        "missing = [name for name in sys.argv[1:] "
        "if importlib.util.find_spec(name) is None]; "
        "print(' '.join(missing)); "
        "raise SystemExit(bool(missing))"
    )
    result = subprocess.run(
        [str(interpreter), "-c", check_code, *modules],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode not in (0, 1):
        raise RuntimeError(
            f"Gagal memeriksa dependency dengan {interpreter}: "
            f"{result.stderr.strip() or result.returncode}"
        )
    return result.stdout.split()


def main() -> int:
    procs: list[tuple[str, subprocess.Popen]] = []
    print("=" * 70)
    print("Menjalankan Phase 6 Portfolio Projects (P01 - P03)...")
    print("=" * 70)

    for label, script, environment, modules in SCRIPTS:
        interpreter = python_executable(environment)
        if not script.is_file():
            print(f"File launcher tidak ditemukan untuk {label}: {script}", file=sys.stderr)
            return 1
        if not interpreter.is_file():
            print(
                f"Python environment {environment} tidak ditemukan: {interpreter}\n"
                f"Buat environment tersebut dan install requirements proyek terkait terlebih dahulu.",
                file=sys.stderr,
            )
            return 1
        try:
            missing = missing_modules(interpreter, modules, script.parent)
        except (OSError, RuntimeError) as error:
            print(f"Gagal memeriksa dependency {label}: {error}", file=sys.stderr)
            return 1
        if missing:
            requirements = script.parent / "requirements.txt"
            print(
                f"Dependency {label} belum lengkap ({', '.join(missing)}).\n"
                f"Install dengan:\n"
                f'  "{interpreter}" -m pip install -r "{requirements}"',
                file=sys.stderr,
            )
            return 1

    try:
        for label, script, environment, _ in SCRIPTS:
            print(f"-> Memulai {label}")
            interpreter = python_executable(environment)
            process_options = (
                {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
                if os.name == "nt"
                else {"start_new_session": True}
            )
            process = subprocess.Popen(
                [str(interpreter), str(script)],
                cwd=str(script.parent),
                **process_options,
            )
            procs.append((label, process))

        print("\nSemua layanan sedang berjalan. Tekan Ctrl+C untuk menghentikan semua.")
        while True:
            for label, process in procs:
                exit_code = process.poll()
                if exit_code is not None:
                    print(
                        f"{label} berhenti dengan exit code {exit_code}; "
                        "menghentikan layanan lainnya.",
                        file=sys.stderr,
                    )
                    return exit_code or 1
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nMenghentikan semua layanan Phase 6...")
        return 0
    except OSError as error:
        print(f"Gagal memulai layanan Phase 6: {error}", file=sys.stderr)
        return 1
    finally:
        stop_processes(procs)


if __name__ == "__main__":
    raise SystemExit(main())
