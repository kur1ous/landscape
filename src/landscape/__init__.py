from . import style
from .directions import (
    check_direction, direction_between, normalize_direction, orthogonalize, random_direction,
)
from .evaluate import Evaluator, accuracy, subsample
from .grid import Surface, plane_slice
from .interpolate import Curve, along_direction, along_random_directions, between_checkpoints
from .plots import plot_curve, plot_curve_band, plot_surface

__version__ = "0.1.0"

__all__ = [
    "Curve",
    "Evaluator",
    "Surface",
    "accuracy",
    "along_direction",
    "along_random_directions",
    "between_checkpoints",
    "check_direction",
    "direction_between",
    "normalize_direction",
    "orthogonalize",
    "plane_slice",
    "plot_curve",
    "plot_curve_band",
    "plot_surface",
    "random_direction",
    "style",
    "subsample",
]
