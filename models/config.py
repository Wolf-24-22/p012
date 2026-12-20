"""Central configuration, model specs, git hash, and fingerprinting."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from dotenv import dotenv_values, load_dotenv


@dataclass(frozen=True)
class ModelSpec:
    """Configuration and per-1M-token pricing for a single LLM tier."""

    tier: str
    model_id: str
    price_in_per_1m: float
    price_out_per_1m: float

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Compute independent USD cost from token counts."""
        return (
            (max(0, input_tokens) * self.price_in_per_1m)
            + (max(0, output_tokens) * self.price_out_per_1m)
        ) / 1_000_000.0


@dataclass(frozen=True)
class PolicyConfig:
    """Three-band semantic cache policy thresholds."""

    t_low: float = 0.72
    t_high: float = 0.92
    verifier_threshold: float = 0.50
    mode: str = "borderline"  # "no_verifier" | "borderline" | "verify_all"


@dataclass(frozen=True)
class TimeSensitivityConfig:
    """Differentiator D2: category-based TTL expiry and threshold boosts."""

    enabled: bool = True
    ttl_seconds_static: float = 365 * 24 * 3600.0
    ttl_seconds_slow: float = 24 * 3600.0
    ttl_seconds_volatile: float = 300.0
    threshold_boost_static: float = 0.0
    threshold_boost_slow: float = 0.04
    threshold_boost_volatile: float = 0.12
    bypass_volatile: bool = False


@dataclass(frozen=True)
class ProjectConfig:
    """Top-level reproducible configuration snapshot for experiments."""

    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_pricing_source_url: str = ""
    groq_pricing_checked_date: str = ""
    models: dict[str, ModelSpec] = field(default_factory=dict)
    embed_model_ots: str = "BAAI/bge-small-en-v1.5"
    embed_model_bi_encoder: str = "sentence-transformers/all-MiniLM-L6-v2"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    nli_model: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    seeds: tuple[int, ...] = (42, 1337, 2026)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    time_sensitivity: TimeSensitivityConfig = field(default_factory=TimeSensitivityConfig)
    llm_cache_path: Path = Path("results/llm_cache.sqlite")
    llm_log_path: Path = Path("results/llm_calls.jsonl")
    results_dir: Path = Path("results")
    estimated_device_tdp_watts: float = 65.0
    grid_carbon_intensity_g_per_kwh: float = 400.0


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def load_config(env_path: str | Path | None = None) -> ProjectConfig:
    """Load ProjectConfig from environment variables and an optional .env file."""
    file_vars: dict[str, str] = {}
    if env_path is not None:
        file_vars = {
            k: v for k, v in dotenv_values(dotenv_path=Path(env_path)).items() if v is not None
        }
    else:
        load_dotenv(override=False)

    def _get(name: str, default: str) -> str:
        val = os.getenv(name)
        if val is not None and val.strip() != "":
            return val
        return file_vars.get(name, default)

    def _get_float(name: str, default: float) -> float:
        raw = _get(name, "")
        return float(raw) if raw.strip() != "" else default

    def _get_bool(name: str, default: bool) -> bool:
        raw = _get(name, "")
        if raw.strip() == "":
            return default
        return raw.strip().lower() in {"1", "true", "yes", "on"}

    models = {
        "fast": ModelSpec(
            tier="fast",
            model_id=_get("GROQ_MODEL_FAST", "llama-3.1-8b-instant"),
            price_in_per_1m=_get_float("GROQ_PRICE_FAST_IN", 0.05),
            price_out_per_1m=_get_float("GROQ_PRICE_FAST_OUT", 0.08),
        ),
        "strong": ModelSpec(
            tier="strong",
            model_id=_get("GROQ_MODEL_STRONG", "llama-3.3-70b-versatile"),
            price_in_per_1m=_get_float("GROQ_PRICE_STRONG_IN", 0.59),
            price_out_per_1m=_get_float("GROQ_PRICE_STRONG_OUT", 0.79),
        ),
        "judge": ModelSpec(
            tier="judge",
            model_id=_get("GROQ_MODEL_JUDGE", "llama-3.1-8b-instant"),
            price_in_per_1m=_get_float("GROQ_PRICE_JUDGE_IN", 0.05),
            price_out_per_1m=_get_float("GROQ_PRICE_JUDGE_OUT", 0.08),
        ),
        "e2e_eval": ModelSpec(
            tier="e2e_eval",
            model_id=_get("GROQ_MODEL_E2E_EVAL", "llama-3.3-70b-versatile"),
            price_in_per_1m=_get_float("GROQ_PRICE_E2E_EVAL_IN", 0.59),
            price_out_per_1m=_get_float("GROQ_PRICE_E2E_EVAL_OUT", 0.79),
        ),
    }

    return ProjectConfig(
        groq_api_key=_get("GROQ_API_KEY", "").strip(),
        groq_base_url=_get("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/"),
        groq_pricing_source_url=_get("GROQ_PRICING_SOURCE_URL", ""),
        groq_pricing_checked_date=_get("GROQ_PRICING_CHECKED_DATE", ""),
        models=models,
        embed_model_ots=_get("EMBED_MODEL_OTS", "BAAI/bge-small-en-v1.5"),
        embed_model_bi_encoder=_get(
            "EMBED_MODEL_BI_ENCODER", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        cross_encoder_model=_get(
            "CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        ),
        nli_model=_get("NLI_MODEL", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"),
        time_sensitivity=TimeSensitivityConfig(
            enabled=_get_bool("ENABLE_TIME_SENSITIVITY", True),
        ),
        llm_cache_path=Path(_get("LLM_CACHE_PATH", "results/llm_cache.sqlite")),
        llm_log_path=Path(_get("LLM_LOG_PATH", "results/llm_calls.jsonl")),
        results_dir=Path(_get("RESULTS_DIR", "results")),
        estimated_device_tdp_watts=_get_float("ESTIMATED_DEVICE_TDP_WATTS", 65.0),
        grid_carbon_intensity_g_per_kwh=_get_float("GRID_CARBON_INTENSITY_G_PER_KWH", 400.0),
    )


class UncommittedGitError(RuntimeError):
    """Raised when a real (non-dry-run) experiment runs without a git commit."""


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def get_git_hash(cwd: str | Path | None = None) -> str:
    """Return the short git HEAD commit hash, or 'uncommitted' if no commit exists."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        )
        commit = proc.stdout.strip()
        if proc.returncode == 0 and commit:
            return commit
    except (OSError, subprocess.SubprocessError):
        pass
    return "uncommitted"


def require_git_commit(cwd: str | Path | None = None) -> str:
    """Fail loudly if git has no commit yet (git_hash == 'uncommitted')."""
    commit = get_git_hash(cwd)
    if commit == "uncommitted":
        raise UncommittedGitError(
            "Refusing to run a real (non --dry-run) experiment while git_hash is 'uncommitted'. "
            "Run `git add . && git commit -m \"...\"` first so results are reproducible."
        )
    return commit


def is_git_dirty(cwd: str | Path | None = None) -> bool:
    """Return True if the git working tree has uncommitted changes."""
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            return bool(proc.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return True


def get_protocol_hash(protocol_path: str | Path | None = None) -> str:
    """Return the full SHA-256 hex digest of docs/PROTOCOL.md."""
    path = Path(protocol_path) if protocol_path is not None else _repo_root() / "docs" / "PROTOCOL.md"
    if not path.exists():
        raise FileNotFoundError(
            f"Protocol file not found: {path}. Create docs/PROTOCOL.md before running experiments."
        )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_fingerprint(payload: Any) -> str:
    """Compute a deterministic short SHA-256 hex digest for JSON-serializable data."""
    canonical = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def snapshot_config(
    cfg: ProjectConfig,
    extra: dict[str, Any] | None = None,
    *,
    require_committed: bool = False,
    protocol_path: str | Path | None = None,
) -> dict[str, Any]:
    """Serialize config without secrets, recording git hash and PROTOCOL.md SHA-256."""
    git_hash = require_git_commit() if require_committed else get_git_hash()
    raw = asdict(cfg)
    raw.pop("groq_api_key", None)
    raw["llm_cache_path"] = str(cfg.llm_cache_path)
    raw["llm_log_path"] = str(cfg.llm_log_path)
    raw["results_dir"] = str(cfg.results_dir)
    raw["seeds"] = list(cfg.seeds)
    raw["git_hash"] = git_hash
    raw["git_dirty"] = is_git_dirty()
    raw["protocol_path"] = "docs/PROTOCOL.md"
    raw["protocol_sha256"] = get_protocol_hash(protocol_path)
    if extra:
        raw["extra"] = extra
    raw["config_fingerprint"] = compute_fingerprint(raw)
    return raw
