import logging
import threading
import time
from urllib.parse import urlparse

import httpx

log = logging.getLogger(__name__)

RETRY_STATUS = {429, 500, 502, 503, 504}


class HttpClient:
    """Polite JSON-over-HTTP client: per-host throttling plus retry with exponential backoff."""

    def __init__(
        self,
        user_agent: str,
        timeout: float = 30.0,
        host_min_interval: dict[str, float] | None = None,
        default_min_interval: float = 0.5,
        max_attempts: int = 4,
        transport: httpx.BaseTransport | None = None,
    ):
        self._client = httpx.Client(
            headers={"User-Agent": user_agent, "Accept": "application/json"},
            timeout=timeout,
            follow_redirects=True,
            transport=transport,
        )
        self._intervals = host_min_interval or {}
        self._default_interval = default_min_interval
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()
        self.max_attempts = max_attempts

    def _throttle(self, host: str) -> None:
        """Reserve this host's next request slot, then sleep until it (outside the lock, so other
        hosts aren't blocked)."""
        interval = self._intervals.get(host, self._default_interval)
        with self._lock:
            slot = max(time.monotonic(), self._last.get(host, 0.0) + interval)
            self._last[host] = slot
        wait = slot - time.monotonic()
        if wait > 0:
            time.sleep(wait)

    def get(self, url: str, params: dict | None = None) -> httpx.Response:
        host = urlparse(url).netloc
        for attempt in range(1, self.max_attempts + 1):
            self._throttle(host)
            try:
                resp = self._client.get(url, params=params)
            except httpx.TransportError as e:
                if attempt == self.max_attempts:
                    raise
                delay = min(2**attempt, 30)
                log.warning("GET %s failed (%s); retry %d in %ss", url, e, attempt, delay)
                time.sleep(delay)
                continue
            if resp.status_code in RETRY_STATUS and attempt < self.max_attempts:
                delay = _retry_after(resp) or min(2**attempt, 30)
                log.warning("GET %s -> %d; retry %d in %ss", url, resp.status_code, attempt, delay)
                time.sleep(delay)
                continue
            return resp
        raise AssertionError("unreachable")

    def close(self) -> None:
        self._client.close()


def _retry_after(resp: httpx.Response) -> float | None:
    try:
        return min(float(resp.headers["Retry-After"]), 120.0)
    except (KeyError, ValueError):
        return None
