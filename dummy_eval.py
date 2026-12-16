"""Select this file in the course SO-101 Robot Console."""

from pathlib import Path
import sys

# The course adapter imports this file by absolute path from its own directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from track1.console_policy import DummyPolicy, DummyPolicyConfig

__all__ = ["DummyPolicy", "DummyPolicyConfig"]
