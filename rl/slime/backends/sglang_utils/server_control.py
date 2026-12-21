import asyncio
import logging
from typing import Any

from slime.utils.http_utils import get, post

logger = logging.getLogger(__name__)

ABORT_RETRY_INTERVAL_SECONDS = 3
ABORT_IDLE_TIMEOUT_SECONDS = 120
ABORT_QUIET_CHECKS = 2


def num_requests_from_load(load: Any) -> int:
    if isinstance(load, list):
        return sum(num_requests_from_load(item) for item in load)

    if not isinstance(load, dict):
        return 0

    if "loads" in load:
        return num_requests_from_load(load["loads"])

    waiting = load.get("num_waiting_reqs", load.get("total_waiting_reqs"))
    if isinstance(load.get("num_reqs"), int):
        # Legacy /get_load reports active and queued requests separately.
        return load["num_reqs"] + (waiting if isinstance(waiting, int) else 0)

    for key in ("num_total_reqs", "total_reqs"):
        value = load.get(key)
        if isinstance(value, int):
            return value

    running = load.get("num_running_reqs", load.get("total_running_reqs"))
    return (running if isinstance(running, int) else 0) + (waiting if isinstance(waiting, int) else 0)


async def _abort_server_once(url: str) -> None:
    try:
        await post(f"{url}/abort_request", {"abort_all": True})
    except Exception as e:
        logger.warning(f"Failed to abort SGLang server at {url}: {e}")


async def _get_server_num_requests(url: str) -> int:
    return num_requests_from_load(await get(f"{url}/get_load"))


async def abort_server_until_idle(
    url: str,
    retry_interval: float = ABORT_RETRY_INTERVAL_SECONDS,
    timeout_seconds: float = ABORT_IDLE_TIMEOUT_SECONDS,
    quiet_checks: int = ABORT_QUIET_CHECKS,
) -> None:
    """Abort requests and return only after consecutive idle observations.

    Load endpoint failures are inconclusive, never evidence that the server is
    idle.  The bounded timeout deliberately fails closed so callers cannot race
    weight updates against requests whose state could not be observed.
    """
    if retry_interval < 0:
        raise ValueError("retry_interval must be non-negative")
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    if quiet_checks not in (2, 3):
        raise ValueError("quiet_checks must be 2 or 3")

    attempt = 1
    consecutive_idle = 0
    try:
        async with asyncio.timeout(timeout_seconds):
            while consecutive_idle < quiet_checks:
                logger.info(f"Abort request for SGLang server {url}")
                await _abort_server_once(url)

                try:
                    num_requests = await _get_server_num_requests(url)
                except Exception as e:
                    consecutive_idle = 0
                    logger.warning(
                        f"Failed to get SGLang server load from {url} on attempt {attempt}; "
                        f"will retry: {e}"
                    )
                else:
                    if num_requests <= 0:
                        consecutive_idle += 1
                        logger.info(
                            f"SGLang server {url} idle check "
                            f"{consecutive_idle}/{quiet_checks}."
                        )
                    else:
                        consecutive_idle = 0
                        logger.info(
                            f"SGLang server {url} still has {num_requests} requests "
                            f"after abort attempt {attempt}."
                        )

                if consecutive_idle < quiet_checks:
                    await asyncio.sleep(retry_interval)
                attempt += 1
    except TimeoutError as exc:
        raise TimeoutError(
            f"Timed out after {timeout_seconds}s waiting for SGLang server {url} "
            f"to report {quiet_checks} consecutive idle checks"
        ) from exc


async def abort_servers_until_idle(urls: list[str]) -> None:
    await asyncio.gather(*(abort_server_until_idle(url) for url in urls))
