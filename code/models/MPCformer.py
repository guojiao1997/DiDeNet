"""Backwards-compatible alias for the DiDeNet model.

DiDeNet (the paper name) is implemented in models/DiDeNet.py. This module is
kept so that historical scripts, the MPCformer_* variants and the model
identifier `--model MPCformer` continue to work. New code should use DiDeNet.
"""

from models.DiDeNet import Model  # noqa: F401

__all__ = ["Model"]
