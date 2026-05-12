"""nearmiss package — bridge between the BEV pipeline and the Simulator near-miss predictor.

Import surface
--------------
>>> from nearmiss import NearMissAdapter, NearMissResult
>>> adapter = NearMissAdapter(fps=30.0)
>>> results: dict[int, NearMissResult] = adapter.update(track_states, ego_speed_mps)
"""
from .adapter import NearMissAdapter, NearMissResult  # noqa: F401

__all__ = ["NearMissAdapter", "NearMissResult"]
