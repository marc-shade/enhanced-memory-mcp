"""Layer 1 Neural Memory Controller for enhanced-memory-mcp (OWM + CDP + Binary Portfolio Routing)."""

from .rlm_distiller import retrieve_top1_strategy, run_distillation

try:
    from .controller import NeuralMemoryController, extract_candidate_features
    from .owm_cdp import CDPRotator, OWMLinearHead, RMSNormLayer
    from .shadow_daemon import compute_prospective_status, run_cycle

    __all__ = [
        "CDPRotator",
        "NeuralMemoryController",
        "OWMLinearHead",
        "RMSNormLayer",
        "compute_prospective_status",
        "extract_candidate_features",
        "retrieve_top1_strategy",
        "run_cycle",
        "run_distillation",
    ]
except ImportError:
    # Keep stdlib-only Layer 2 strategy helpers importable even under a bare Python lacking numpy.
    __all__ = [
        "retrieve_top1_strategy",
        "run_distillation",
    ]
