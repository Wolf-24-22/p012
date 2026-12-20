"""Stage-2 equivalence verifiers package."""

from verifier.features import FEATURE_MODES, build_pair_features, feature_dim
from verifier.rule_baseline import RuleBaselineVerifier

__all__ = [
    "FEATURE_MODES",
    "build_pair_features",
    "feature_dim",
    "RuleBaselineVerifier",
]
