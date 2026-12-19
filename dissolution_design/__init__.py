"""Compare sampling schedules for a simulated two-rate release curve using profile likelihood and information matrices."""

from .design import add_times, information, log_volume
from .inference import fit_curve, profile_plateau
from .kinetics import jacobian, release

__all__ = [
    "add_times",
    "information",
    "log_volume",
    "fit_curve",
    "profile_plateau",
    "jacobian",
    "release",
]
