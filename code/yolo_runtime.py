"""Portable environment setup for the YOLO / R-CNN pipeline.

This is the portable replacement for the laptop's vendored ``yolo_runtime``
module (which loads torch and ultralytics from the EviQTO project's
vendored wheels). On a standard machine with torch installed from pip
(see ``requirements.txt``), this module provides the same ``configure()``
and ``ROOT`` interface the pipeline scripts import.

- ``ROOT`` is the repository root (the parent of the ``code/`` directory).
- ``configure()`` sets the deterministic-CUDA workspace config and points
  Ultralytics and matplotlib at local cache directories, and disables
  Ultralytics auto-install. It does NOT prepend vendored package paths
  (there are none on a standard install).

On the original research laptop the scripts import the vendored module
instead (the ``sys.path.insert`` at the top of each script points at the
EviQTO folder first); the behaviour is the same. Pretrained weights are
looked up under ``ROOT / '07_MODELS' / 'pretrained'`` — download them from
the official sources (see README.md) and place them there.
"""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]


def configure(cuda=True):
    config = ROOT / '.ultralytics'
    config.mkdir(parents=True, exist_ok=True)
    mpl = ROOT / '.mpl_cache'
    mpl.mkdir(parents=True, exist_ok=True)
    os.environ['YOLO_CONFIG_DIR'] = str(config)
    os.environ['MPLCONFIGDIR'] = str(mpl)
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
