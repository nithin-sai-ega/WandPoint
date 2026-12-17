"""WandPoint: visual-inertial spatial air mouse for Windows."""

from __future__ import annotations

from pathlib import Path

__version__ = "0.1.0"

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
WEB_CLIENT_DIR = REPO_ROOT / "web_client"
CHECKPOINT_DIR = REPO_ROOT / "checkpoints"
STATE_DIR = REPO_ROOT / ".wandpoint"
