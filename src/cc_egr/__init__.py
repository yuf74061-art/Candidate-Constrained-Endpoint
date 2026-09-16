"""CC-EGR: flat host-report releases and label-free confined reranking."""

from .detector import DetectorConfig, Release, host_report, make_release, predict, raw_report_sum
from .metrics import evaluate
from .privacy import rho_from_epsilon_delta, row_clip, sigma_from_rho
from .ranking import cc_egr_scores, h3_scores, stable_order, unrestricted_scores

__all__ = [
    "DetectorConfig", "Release", "host_report", "make_release", "predict", "raw_report_sum",
    "rho_from_epsilon_delta", "row_clip", "sigma_from_rho", "cc_egr_scores", "h3_scores",
    "stable_order", "unrestricted_scores", "evaluate",
]
