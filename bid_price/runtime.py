"""Locate private build artifacts outside the source package."""

import os
from pathlib import Path


def work_directory():
    value = os.environ.get("AVITO_WORK_DIR", ".avito-work")
    return Path(value).expanduser().resolve()
