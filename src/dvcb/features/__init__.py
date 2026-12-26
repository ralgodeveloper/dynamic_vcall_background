"""Pluggable features.

Importing a feature package registers it. The core never imports this package;
only the composition root (dvcb.app) does.
"""

from . import coin_rain  # noqa: F401  (registers 'coin_rain')

__all__ = ["coin_rain"]
