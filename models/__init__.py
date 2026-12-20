"""LLM client and configuration package."""

from models.client import GroqAPIError, GroqClient, MissingAPIKeyError, call_model
from models.config import (
    ModelSpec,
    PolicyConfig,
    ProjectConfig,
    TimeSensitivityConfig,
    UncommittedGitError,
    compute_fingerprint,
    get_git_hash,
    get_protocol_hash,
    is_git_dirty,
    load_config,
    require_git_commit,
    snapshot_config,
)

__all__ = [
    "GroqAPIError",
    "GroqClient",
    "MissingAPIKeyError",
    "call_model",
    "ModelSpec",
    "PolicyConfig",
    "ProjectConfig",
    "TimeSensitivityConfig",
    "UncommittedGitError",
    "compute_fingerprint",
    "get_git_hash",
    "get_protocol_hash",
    "is_git_dirty",
    "load_config",
    "require_git_commit",
    "snapshot_config",
]
