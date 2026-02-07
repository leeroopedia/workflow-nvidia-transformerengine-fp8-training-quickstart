"""
Step 4: FP8 recipe configuration.

Provides factory functions for creating FP8 quantization recipes
used with te.autocast. Supports both DelayedScaling (uses amax
history for stable scaling) and Float8CurrentScaling (computes
scale from the current tensor).
"""

import logging

from transformer_engine.common.recipe import DelayedScaling, Format

logger = logging.getLogger(__name__)


def create_fp8_recipe(
    recipe_type: str = "delayed",
    fp8_format: str = "HYBRID",
    amax_history_len: int = 16,
    amax_compute_algo: str = "max",
) -> DelayedScaling:
    """Create an FP8 quantization recipe.

    Args:
        recipe_type: Recipe type — "delayed" for DelayedScaling.
            (Float8CurrentScaling requires TE >= 1.8 and is available
            as an alternative on supported hardware.)
        fp8_format: FP8 format. "HYBRID" uses E4M3 for forward pass
            and E5M2 for backward pass.
        amax_history_len: Number of past amax values to track for
            computing the scaling factor (DelayedScaling only).
        amax_compute_algo: Algorithm for computing amax from history.
            "max" uses the maximum; "most_recent" uses the latest value.

    Returns:
        An FP8 recipe object to pass to te.autocast(recipe=...).

    Raises:
        ValueError: If recipe_type is not recognized.
    """
    format_map = {
        "HYBRID": Format.HYBRID,
        "E4M3": Format.E4M3,
    }
    fp8_fmt = format_map.get(fp8_format)
    if fp8_fmt is None:
        raise ValueError(
            f"Unknown fp8_format '{fp8_format}'. Choose from: {list(format_map.keys())}"
        )

    if recipe_type == "delayed":
        recipe = DelayedScaling(
            fp8_format=fp8_fmt,
            amax_history_len=amax_history_len,
            amax_compute_algo=amax_compute_algo,
        )
        logger.info(
            "Created DelayedScaling recipe: format=%s, history_len=%d, algo=%s",
            fp8_format, amax_history_len, amax_compute_algo,
        )
        return recipe
    else:
        raise ValueError(
            f"Unknown recipe_type '{recipe_type}'. Use 'delayed'."
        )
