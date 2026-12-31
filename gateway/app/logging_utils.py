"""Structured JSON logs, one object per line on stdout (ready for Loki/ELK/CloudWatch)."""
from __future__ import annotations

import json
import logging
import sys
import time
from typing import Any

_logger = logging.getLogger("gateway")
if not _logger.handlers:
    _h = logging.StreamHandler(sys.stdout)
    _h.setFormatter(logging.Formatter("%(message)s"))
    _logger.addHandler(_h)
    _logger.setLevel(logging.INFO)
    _logger.propagate = False


def log_event(event: str, **fields: Any) -> None:
    record = {"ts": round(time.time(), 3), "event": event}
    record.update({k: v for k, v in fields.items() if v is not None})
    _logger.info(json.dumps(record, default=str))
