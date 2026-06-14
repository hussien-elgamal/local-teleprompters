"""
check_models.py — Health-check script for multi-model ASR setup.

Verifies that both model files are present, loads each one, runs inference
on a short silent audio clip, then prints a summary.

Usage (from stt-server/):
    python check_models.py

Exit code:
    0 — all checks passed
    1 — one or more checks failed
"""

from __future__ import annotations

import sys
import time
import numpy as np

# ── ANSI colours ──────────────────────────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
RESET  = "\033[0m"
BOLD   = "\033[1m"

OK   = f"{GREEN}[✓]{RESET}"
FAIL = f"{RED}[✗]{RESET}"
INFO = f"{YELLOW}[·]{RESET}"


def _silent_audio(duration_sec: float = 1.0, sample_rate: int = 16000) -> np.ndarray:
    """Return a float32 numpy array of silence."""
    return np.zeros(int(duration_sec * sample_rate), dtype=np.float32)


def check_model(model_key: str) -> bool:
    """
    Run a full load-and-infer check for one model.
    Returns True if everything is OK.
    """
    from model_manager import ModelManager, MODEL_PATHS, MODEL_DISPLAY_NAMES

    display = MODEL_DISPLAY_NAMES.get(model_key, model_key)
    nemo_path = MODEL_PATHS[model_key]

    print(f"\n{BOLD}── Checking: {display} ──{RESET}")

    # ── 1. File existence ───────────────────────────────────────────────
    print(f"  {INFO} Looking for: {nemo_path}")
    if not nemo_path.exists():
        print(f"  {FAIL} File NOT found: {nemo_path}")
        print(f"       Please place the model at: {nemo_path}")
        return False
    print(f"  {OK} File found ({nemo_path.stat().st_size / 1e6:.1f} MB)")

    # ── 2. Load model ──────────────────────────────────────────────────
    print(f"  {INFO} Loading model …")
    manager = ModelManager()
    t0 = time.perf_counter()
    try:
        manager.load_model(model_key)
    except Exception as exc:
        print(f"  {FAIL} Load failed: {exc}")
        return False
    load_time = time.perf_counter() - t0
    print(f"  {OK} Model loaded in {load_time:.2f}s on {manager.device}")

    # ── 3. Inference on silent audio ───────────────────────────────────
    print(f"  {INFO} Running inference on 1s silent audio …")
    audio = _silent_audio()
    t0 = time.perf_counter()
    try:
        result = manager.transcribe(audio)
    except Exception as exc:
        print(f"  {FAIL} Inference failed: {exc}")
        return False
    infer_time = time.perf_counter() - t0
    rtf = infer_time / 1.0  # audio duration = 1 s
    print(f"  {OK} Inference OK in {infer_time*1000:.0f}ms  (RTF={rtf:.3f})")
    print(f"  {OK} Transcript (silent): {repr(result)}")

    # ── Clean up memory before the next model ─────────────────────────
    del manager

    return True


def main() -> int:
    from model_manager import MODEL_PATHS

    print(f"\n{BOLD}=== Multi-Model ASR Health Check ==={RESET}")
    print(f"Models directory: {list(MODEL_PATHS.values())[0].parent.parent}")

    results: dict[str, bool] = {}
    for key in MODEL_PATHS:
        results[key] = check_model(key)

    # ── Summary ────────────────────────────────────────────────────────
    print(f"\n{BOLD}── Summary ─────────────────────────────────────{RESET}")
    all_ok = True
    for key, ok in results.items():
        icon = OK if ok else FAIL
        print(f"  {icon} {key}")
        if not ok:
            all_ok = False

    if all_ok:
        print(f"\n{GREEN}{BOLD}All checks passed. Ready for production.{RESET}\n")
        return 0
    else:
        print(f"\n{RED}{BOLD}Some checks failed. See details above.{RESET}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
