"""Shared request pacing for Gemini's free API tier."""

from __future__ import annotations

import logging
import re
import threading
import time


logger = logging.getLogger(__name__)


class GeminiRateLimiter:
    """Keep all Gemini calls in this process below a conservative RPM limit."""

    # The observed free-tier limit is 15 RPM. Leave headroom for rolling-window
    # enforcement and any other requests made with the same API project.
    REQUESTS_PER_MINUTE = 12
    _lock = threading.Lock()
    _next_request_at = 0.0

    @classmethod
    def wait_for_slot(cls) -> None:
        """Block until the next shared request slot is available."""
        interval = 60 / cls.REQUESTS_PER_MINUTE

        with cls._lock:
            now = time.monotonic()
            request_at = max(now, cls._next_request_at)
            cls._next_request_at = request_at + interval

        delay = request_at - now
        if delay > 0:
            logger.info("Waiting %.1f seconds to stay within Gemini free-tier quota", delay)
            time.sleep(delay)

    @classmethod
    def defer_after_rate_limit(cls, error: Exception) -> float:
        """Honor Gemini's retry delay after a 429 response when supplied."""
        match = re.search(r"retry in ([0-9]+(?:\.[0-9]+)?)s", str(error), re.IGNORECASE)
        delay = float(match.group(1)) if match else 60.0

        with cls._lock:
            cls._next_request_at = max(cls._next_request_at, time.monotonic() + delay)

        logger.warning("Gemini rate limit reached; delaying the next request for %.1f seconds", delay)
        return delay
