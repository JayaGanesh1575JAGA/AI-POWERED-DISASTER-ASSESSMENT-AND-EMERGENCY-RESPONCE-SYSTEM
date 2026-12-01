"""Runtime configuration loaded from environment / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    root_dir: Path = ROOT_DIR
    data_dir: Path = ROOT_DIR / "data"
    sample_dir: Path = ROOT_DIR / "data" / "samples"
    cache_dir: Path = ROOT_DIR / "data" / "cache"
    store_dir: Path = ROOT_DIR / "store"
    outputs_dir: Path = ROOT_DIR / "outputs"
    models_dir: Path = ROOT_DIR / "models"

    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model_flash: str = os.getenv("GEMINI_MODEL_FLASH", "gemini-2.5-flash")
    gemini_model_pro: str = os.getenv("GEMINI_MODEL_PRO", "gemini-2.5-pro")
    use_pro_planner: bool = os.getenv("USE_PRO_PLANNER", "false").lower() in ("1", "true", "yes")

    ee_service_account: str = os.getenv("EE_SERVICE_ACCOUNT", "")
    ee_private_key_path: str = os.getenv("EE_PRIVATE_KEY_PATH", "")
    ee_project: str = os.getenv("EE_PROJECT", "")
    google_maps_api_key: str = os.getenv("GOOGLE_MAPS_API_KEY", "")

    default_lat: float = float(os.getenv("DEFAULT_LAT", "13.0827"))
    default_lon: float = float(os.getenv("DEFAULT_LON", "80.2707"))
    default_location_name: str = os.getenv("DEFAULT_LOCATION_NAME", "Chennai, Tamil Nadu, India")
    navic_feed_path: str = os.getenv("NAVIC_FEED_PATH", "")

    demo_mode: bool = os.getenv("DEMO_MODE", "true").lower() in ("1", "true", "yes")
    per_agent_token_cap: int = int(os.getenv("PER_AGENT_TOKEN_CAP", "800"))
    per_run_token_cap: int = int(os.getenv("PER_RUN_TOKEN_CAP", "3500"))
    max_output_tokens: int = int(os.getenv("MAX_OUTPUT_TOKENS", "256"))


def get_settings() -> Settings:
    if os.getenv("VERCEL") or not os.access(ROOT_DIR, os.W_OK):
        tmp_base = Path("/tmp/promtathon")
        s = Settings(
            cache_dir=tmp_base / "cache",
            store_dir=tmp_base / "store",
            outputs_dir=tmp_base / "outputs",
        )
    else:
        s = Settings()
    for d in (s.data_dir, s.sample_dir, s.cache_dir, s.store_dir, s.outputs_dir, s.models_dir):
        try:
            d.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
    return s
