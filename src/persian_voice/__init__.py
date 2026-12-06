"""Local Persian Live Voice AI package."""

from persian_voice.env_setup import setup_local_env

# Ensure local cache isolation as soon as the package is imported.
setup_local_env()

__all__ = ["setup_local_env"]
