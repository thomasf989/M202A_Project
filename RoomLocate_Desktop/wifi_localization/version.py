"""Desktop release identity, shared by the UI and exported evaluations."""
from pathlib import Path
import re

APP_VERSION = (Path(__file__).resolve().parent.parent / 'VERSION').read_text(encoding='utf-8').strip()
if not re.fullmatch(r'desktop\.(?:[1-9]|1[0-2])\.(?:[1-9]|[12]\d|3[01])\.[1-9]\d*', APP_VERSION):
    raise ValueError('Invalid desktop VERSION; use desktop.month.day.revision')
