"""
model_manager.py — Multi-model ASR manager.

Added on top of the original single-model server.py to support:
  • EgypTalk-ASR-v2  (FastConformer Hybrid Large, Egyptian dialect, batch transcribe())
  • nemotron-3.5-asr-streaming-0.6b  (Cache-Aware Streaming RNNT, unchanged logic)

The original server.py is kept intact; this module is imported by the
patched lifespan / transcription helpers in server.py.

Model selection is controlled at startup via the environment variable:
    STT_MODEL=egyptalk   → EgypTalk-ASR-v2
    STT_MODEL=nemotron   → nemotron-3.5-asr-streaming-0.6b  (default)

Model files must be placed manually by the operator:
    models/egyptalk/model.nemo
    models/nemotron/model.nemo
"""

from __future__ import annotations

import gc
import logging
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

logger = logging.getLogger("stt-server.model_manager")

# ---------------------------------------------------------------------------
# Constants — paths and identifiers
# ---------------------------------------------------------------------------

# Root directory where model files live (relative to this file's location).
MODELS_ROOT = Path(__file__).parent / "models"

EGYPTALK_MODEL_NAME = "EgypTalk-ASR-v2"
NEMOTRON_MODEL_NAME = "nemotron-3.5-asr-streaming-0.6b"

MODEL_PATHS: dict[str, Path] = {
    "egyptalk": MODELS_ROOT / "egyptalk" / "asr-egyptian-nemo-v2.0.nemo",
    "nemotron": MODELS_ROOT / "nemotron" / "nemotron-3.5-asr-streaming-0.6b.nemo",
}

HF_MODELS: dict[str, dict[str, str]] = {
    "egyptalk": {"repo_id": "NAMAA-Space/EgypTalk-ASR-v2", "filename": "asr-egyptian-nemo-v2.0.nemo"},
    "nemotron": {"repo_id": "nvidia/nemotron-3.5-asr-streaming-0.6b", "filename": "nemotron-3.5-asr-streaming-0.6b.nemo"},
}

# Human-readable names reported in logs / health endpoint.
MODEL_DISPLAY_NAMES: dict[str, str] = {
    "egyptalk": EGYPTALK_MODEL_NAME,
    "nemotron": NEMOTRON_MODEL_NAME,
}

TARGET_SAMPLE_RATE = 16000


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _pick_device() -> str:
    """Return 'cuda', 'mps', or 'cpu' depending on availability."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _release_gpu_memory() -> None:
    """Free CUDA / MPS memory caches after unloading a model."""
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    try:
        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# ModelManager
# ---------------------------------------------------------------------------

class ModelManager:
    """
    Manages lifecycle of ASR models.

    Only one model is kept in memory at a time.  Switching models releases
    the current one first (del + gc.collect + empty_cache) before loading
    the new one — important for the 24 GB L4 target GPU.

    Usage (in server.py lifespan):
        manager = ModelManager()
        manager.load_model("nemotron")   # or "egyptalk"

    Then replace direct references to `asr_model` with `manager.model`.
    """

    def __init__(self) -> None:
        self._current_key: Optional[str] = None   # "egyptalk" | "nemotron"
        self.model = None                          # the raw NeMo ASRModel
        self.device: str = _pick_device()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def current_model_name(self) -> str:
        """Human-readable name of the currently loaded model, or empty str."""
        if self._current_key is None:
            return ""
        return MODEL_DISPLAY_NAMES.get(self._current_key, self._current_key)

    @property
    def is_egyptalk(self) -> bool:
        return self._current_key == "egyptalk"

    @property
    def is_nemotron(self) -> bool:
        return self._current_key == "nemotron"

    def load_model(self, model_key: str) -> None:
        """
        Load a model by key ("egyptalk" or "nemotron").

        • If the requested model is already loaded, this is a no-op.
        • If a different model is loaded, it is unloaded first.
        • Models are loaded from local .nemo files (no HuggingFace download).
        """
        model_key = model_key.lower().strip()
        if model_key not in MODEL_PATHS:
            raise ValueError(
                f"Unknown model key '{model_key}'. "
                f"Valid keys: {list(MODEL_PATHS.keys())}"
            )

        # ── Already loaded ──────────────────────────────────────────────
        if self._current_key == model_key and self.model is not None:
            logger.info(
                "[ModelManager] '%s' is already loaded — skipping.",
                self.current_model_name,
            )
            return

        # ── Unload current model ─────────────────────────────────────────
        if self.model is not None:
            logger.info(
                "[ModelManager] Unloading '%s' to free memory.",
                self.current_model_name,
            )
            del self.model
            self.model = None
            self._current_key = None
            gc.collect()
            _release_gpu_memory()

        # ── Verify .nemo file exists or Download ─────────────────────────────────────
        nemo_path = MODEL_PATHS[model_key]
        if not nemo_path.exists():
            logger.info("[ModelManager] Model file not found at %s. Attempting to download from HuggingFace...", nemo_path)
            try:
                from huggingface_hub import hf_hub_download
                hf_info = HF_MODELS[model_key]
                # Download to the specified folder
                nemo_path.parent.mkdir(parents=True, exist_ok=True)
                downloaded_path = hf_hub_download(
                    repo_id=hf_info["repo_id"],
                    filename=hf_info["filename"],
                    local_dir=str(nemo_path.parent),
                    local_dir_use_symlinks=False
                )
                logger.info("[ModelManager] Successfully downloaded model to %s", downloaded_path)
            except ImportError:
                raise ImportError(
                    f"[ModelManager] huggingface_hub is required to download models automatically.\n"
                    f"Please install it using 'pip install huggingface_hub' or manually place the .nemo file at: {nemo_path}"
                )
            except Exception as e:
                raise RuntimeError(
                    f"[ModelManager] Failed to download model: {e}\n"
                    f"Please place the .nemo file manually at: {nemo_path}"
                )

        # ── Load from local .nemo ────────────────────────────────────────
        logger.info(
            "[ModelManager] Loading '%s' from %s …",
            MODEL_DISPLAY_NAMES[model_key],
            nemo_path,
        )

        import nemo.collections.asr as nemo_asr  # lazy import — not at module level

        t0 = time.perf_counter()
        model = nemo_asr.models.ASRModel.restore_from(str(nemo_path))
        model.eval()

        # Move to best available device
        model = model.to(self.device)
        elapsed = time.perf_counter() - t0

        logger.info(
            "[ModelManager] '%s' loaded in %.2fs on %s.",
            MODEL_DISPLAY_NAMES[model_key],
            elapsed,
            self.device,
        )

        self.model = model
        self._current_key = model_key

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def transcribe(self, audio: np.ndarray) -> str:
        """
        Run inference on a 16 kHz mono float32 numpy array.

        Dispatches to the correct backend depending on which model is active:
          • EgypTalk  → model.transcribe()   (batch, non-streaming)
          • Nemotron  → direct_transcribe()  (original RNNT logic, unchanged)

        Returns the transcribed text string.

        Logs model name, latency (ms), RTF, and the transcript.
        """
        if self.model is None:
            raise RuntimeError("[ModelManager] No model is loaded.")

        duration_sec = len(audio) / TARGET_SAMPLE_RATE
        t0 = time.perf_counter()

        if self.is_egyptalk:
            text = self._transcribe_egyptalk(audio)
        else:
            # Nemotron — unchanged logic (see direct_transcribe in server.py).
            text = self._transcribe_nemotron(audio)

        latency_sec = time.perf_counter() - t0
        rtf = latency_sec / duration_sec if duration_sec > 0 else 0.0

        logger.info(
            "[ModelManager] model=%s | latency=%.0fms | RTF=%.3f | transcript=%r",
            self.current_model_name,
            latency_sec * 1000,
            rtf,
            text[:80],  # truncate long transcripts in logs
        )

        return text

    # ------------------------------------------------------------------
    # Private backend implementations
    # ------------------------------------------------------------------

    def _transcribe_egyptalk(self, audio: np.ndarray) -> str:
        """
        EgypTalk-ASR-v2 inference using model.transcribe().

        EgypTalk is a non-streaming FastConformer Hybrid model.  We use
        pseudo-streaming here: the full audio chunk is fed to transcribe()
        as a batch of one, which returns instantly.  The caller (server.py)
        may already chunk audio or pass the whole file; both work fine.
        """
        import tempfile
        import soundfile as sf

        # NeMo's transcribe() accepts file paths, so we write to a temp WAV.
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            sf.write(tmp_path, audio, TARGET_SAMPLE_RATE, subtype="PCM_16")
            results = self.model.transcribe([tmp_path])
            # transcribe() returns a list of hypotheses (strings or objects).
            if results and len(results) > 0:
                r = results[0]
                return r.text if hasattr(r, "text") else str(r)
            return ""
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def _transcribe_nemotron(self, audio: np.ndarray) -> str:
        """
        Nemotron RNNT inference — mirrors the original direct_transcribe()
        in server.py exactly, but operates on self.model instead of the
        global asr_model.

        This is intentionally a copy so that server.py's original function
        remains untouched and can continue to be used for the streaming path.
        """
        model = self.model
        audio_tensor = torch.tensor(audio).unsqueeze(0).to(model.device)
        audio_len = torch.tensor([audio.shape[0]], dtype=torch.long).to(model.device)

        with torch.no_grad():
            processed, processed_len = model.preprocessor(
                input_signal=audio_tensor, length=audio_len,
            )
            encoded, encoded_len = model.encoder(
                audio_signal=processed, length=processed_len,
            )
            hypotheses = model.decoding.rnnt_decoder_predictions_tensor(
                encoded, encoded_len, return_hypotheses=False,
            )
            return hypotheses[0].text
