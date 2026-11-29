"""Local checkpoints and shared runtime limits."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMO_CACHE = ROOT / "backend" / "demo_cache"
MODEL_DIR = Path(os.environ.get("CLEARSTAGE_MODEL_DIR", ROOT / "models")).resolve()
WHISPER_QUANTIZED = "mlx-community/whisper-large-v3-turbo-4bit"
WHISPER_FULL = "mlx-community/whisper-large-v3-turbo"
DEFAULT_LLM_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
QWEN = os.environ.get("LOCAL_LLM_MODEL") or DEFAULT_LLM_MODEL
OMNIVOICE = "mlx-community/OmniVoice-4bit"
KOKORO = "mlx-community/Kokoro-82M-bf16"
CHECKPOINTS = tuple(dict.fromkeys((WHISPER_QUANTIZED, WHISPER_FULL, DEFAULT_LLM_MODEL, QWEN, OMNIVOICE)))
SAMPLE_RATE = 16_000
MAX_AUDIO_SECONDS = 12
MAX_UPLOAD_BYTES = 768 * 1024
ORIGIN = "http://localhost:5173"


def model_path(repo: str) -> Path:
    return MODEL_DIR / repo.rsplit("/", 1)[1]


def require_model(repo: str) -> str:
    path = model_path(repo)
    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"{repo} is missing. Run ./start.sh --setup --backend-only.")
    return str(path)


def download_models() -> None:
    from huggingface_hub import snapshot_download

    for repo in (*CHECKPOINTS, KOKORO):
        print(f"Downloading {repo}", flush=True)
        try:
            snapshot_download(
                repo,
                local_dir=model_path(repo),
                allow_patterns=("*.json", "*.safetensors", "*.npz", "*.tiktoken", "*.jinja", "*.model"),
            )
        except Exception:
            if repo != KOKORO:
                raise
            print("Kokoro download failed. Mode 1 can use the cached OmniVoice checkpoint.", flush=True)
        if repo == WHISPER_QUANTIZED:
            # mlx-whisper 0.4.3 looks for weights.safetensors.
            checkpoint = model_path(repo)
            alias = checkpoint / "weights.safetensors"
            if (checkpoint / "model.safetensors").is_file() and not alias.exists():
                alias.symlink_to("model.safetensors")


if __name__ == "__main__":
    download_models()
