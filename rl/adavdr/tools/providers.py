"""AdaVDR-compatible external tool providers, owned by AdaVDR."""

from __future__ import annotations

import html
import hashlib
import json
import mimetypes
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

import fcntl


_SEARCH_CACHE_VERSION = 1


def _normalized_query(value: str) -> str:
    return " ".join(str(value).split()).casefold()


def _search_cache_root() -> Path | None:
    value = os.environ.get("SEARCH_CACHE_DIR", "").strip()
    if not value or os.environ.get("SEARCH_CACHE_DISABLE", "0") == "1":
        return None
    return Path(value)


@contextmanager
def _exclusive_cache_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _cached_search(namespace: str, key_data: dict[str, Any], operation: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Return a successful cached provider response, deduplicating concurrent misses."""
    cache_root = _search_cache_root()
    if cache_root is None:
        return operation()

    canonical = json.dumps(
        {"version": _SEARCH_CACHE_VERSION, "namespace": namespace, **key_data},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    cache_dir = cache_root / namespace / digest[:2]
    cache_path = cache_dir / f"{digest}.json"
    lock_path = cache_dir / f"{digest}.lock"

    with _exclusive_cache_lock(lock_path):
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and isinstance(cached.get("value"), dict):
                value = cached["value"]
                value["cache_hit"] = True
                return value
        except (OSError, ValueError, TypeError):
            pass

        value = operation()
        if not isinstance(value, dict):
            return value
        cache_dir.mkdir(parents=True, exist_ok=True)
        temporary = cache_path.with_name(f".{cache_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}")
        temporary.write_text(
            json.dumps({"key": json.loads(canonical), "value": value}, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(temporary, cache_path)
        value["cache_hit"] = False
        return value


def _key(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if value:
        return value
    raise ValueError(f"{name} is not set")


def _retry(fn: Callable[[], Any], attempts: int = 3) -> Any:
    for attempt in range(attempts):
        try:
            return fn()
        except urllib.error.HTTPError:
            if attempt + 1 == attempts:
                raise
            time.sleep(3)


def _retry_ydc_search(fn: Callable[[], Any], attempts: int = 5) -> Any:
    """Retry transient YDC failures, including successful-but-empty responses."""
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            return fn()
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, RuntimeError) as error:
            last_error = error
            if attempt + 1 < attempts:
                time.sleep(3)
    assert last_error is not None
    raise last_error


def _request_json(request: urllib.request.Request, timeout: int = 30) -> Any:
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode())


def _compact(items: Any, limit: int = 10) -> list[dict[str, str]]:
    output = []
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict):
            result = {key: str(item.get(key) or "").strip() for key in ("title", "snippet", "link")}
            result["source"] = str(item.get("source") or item.get("domain") or "").strip()
            output.append(result)
    return output[:limit]


def format_web_results(results: list[dict[str, Any]]) -> str:
    blocks = ["Web search results:"]
    for index, item in enumerate(results, 1):
        blocks.append(
            f"Result {index}\nTitle: {item.get('title', '')}\n"
            f"Snippet: {item.get('snippet', '')}\nURL: {item.get('link', '')}"
        )
    return "\n\n".join(blocks)


def format_image_results(results: list[dict[str, Any]]) -> str:
    blocks = ["Image search results:"]
    for index, item in enumerate(results, 1):
        lines = [f"Result {index}", f"Title: {item.get('title', '')}"]
        if item.get("source"):
            lines.append(f"Source: {item['source']}")
        lines.append(f"URL: {item.get('link', '')}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _serper(endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(
        endpoint, data=json.dumps(payload).encode(),
        headers={"X-API-KEY": _key("SERPER_API_KEY"), "Content-Type": "application/json"}, method="POST",
    )
    return _request_json(request)


def web_search(query: str, limit: int = 10) -> dict[str, Any]:
    """AdaVDR order: YDC Google, Serper Search, then SerpAPI."""
    return _cached_search("web_search", {
        "query": _normalized_query(query),
        "limit": int(limit),
        "location": "us",
    }, lambda: _web_search_uncached(query, limit))


def _web_search_uncached(query: str, limit: int = 10) -> dict[str, Any]:
    """Perform one uncached AdaVDR-compatible web search."""
    params = {"engine": "google", "q": query, "num": limit, "gl": "us", "hl": "en"}
    try:
        url = "https://api.ydc-index.io/v1/custom/s/search?" + urllib.parse.urlencode(params)
        request = urllib.request.Request(url, headers={"x-api-key": _key("YDC_API_KEY")})
        def request_ydc_results():
            data = _request_json(request)
            results = data.get("organic_results", [])
            if not results:
                raise RuntimeError("YDC returned no organic results")
            return results
        raw_results = _retry_ydc_search(request_ydc_results, attempts=5)
        provider = "ydc_google"
    except Exception as ydc_error:
        try:
            data = _retry(lambda: _serper("https://google.serper.dev/search", {
                "q": query, "num": limit, "gl": "us", "hl": "en",
            }))
            raw_results = data.get("organic", [])
            if not raw_results:
                raise RuntimeError("Serper returned no organic results")
            provider = "serper"
        except Exception as serper_error:
            try:
                fallback = dict(params, api_key=_key("SERPAPI_API_KEY"))
                url = "https://serpapi.com/search.json?" + urllib.parse.urlencode(fallback)
                data = _retry(lambda: _request_json(urllib.request.Request(url)))
                raw_results = data.get("organic_results", [])
                provider = "serpapi_google"
            except Exception as serpapi_error:
                raise RuntimeError(
                    f"web search unavailable: {ydc_error}; {serper_error}; {serpapi_error}"
                ) from serpapi_error
    return {"search_results": _compact(raw_results, limit), "provider": provider}


def _focus(text: str, query: str, limit: int = 4000) -> str:
    if query:
        terms = re.findall(r"[A-Za-z0-9]{4,}", query)[:8]
        positions = [text.lower().find(term.lower()) for term in terms]
        positions = [position for position in positions if position >= 0]
        if positions:
            text = text[max(0, min(positions) - 500):]
    return text[:limit]


def _serper_visit(url: str, query: str) -> dict[str, str]:
    data = _serper("https://scrape.serper.dev/", {"url": url})
    metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    text = str(data.get("text") or data.get("markdown") or "").strip()
    if not text:
        raise RuntimeError("Serper Scrape returned empty content")
    return {"title": str(data.get("title") or metadata.get("title") or ""),
            "url": str(data.get("url") or metadata.get("url") or url), "content": _focus(text, query)}


def _ydc_visit(url: str, query: str) -> dict[str, str]:
    request = urllib.request.Request(
        "https://ydc-index.io/v1/contents",
        data=json.dumps({"urls": [url], "formats": ["markdown"], "crawl_timeout": 30}).encode(),
        headers={"X-API-Key": _key("YDC_API_KEY"), "Content-Type": "application/json"}, method="POST",
    )
    data = _request_json(request, 40)
    if not isinstance(data, list) or not data or not isinstance(data[0], dict):
        raise RuntimeError("YDC Contents returned an invalid response")
    page = data[0]
    text = str(page.get("markdown") or page.get("html") or "").strip()
    if not text:
        raise RuntimeError("YDC Contents returned empty content")
    return {"title": str(page.get("title") or ""), "url": str(page.get("url") or url),
            "content": _focus(text, query)}


def _direct_visit(url: str, query: str) -> dict[str, str]:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        raw, final_url = response.read(2_000_000).decode("utf-8", errors="replace"), response.geturl()
    match = re.search(r"<title[^>]*>(.*?)</title>", raw, re.I | re.S)
    title = html.unescape(re.sub(r"\s+", " ", match.group(1)).strip()) if match else ""
    text = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", raw)
    text = html.unescape(re.sub(r"\s+", " ", re.sub(r"(?s)<[^>]+>", " ", text))).strip()
    return {"title": title, "url": final_url, "content": _focus(text, query)}


def visit_page(url: str, query: str = "") -> dict[str, Any]:
    errors = []
    for provider, operation in (("serper_scrape", _serper_visit), ("ydc_contents", _ydc_visit),
                                ("direct_fetch", _direct_visit)):
        try:
            return {"webpage": _retry(lambda: operation(url, query)), "provider": provider}
        except Exception as error:
            errors.append(f"{provider}: {error}")
    try:
        data = _retry(lambda: _serper("https://google.serper.dev/search", {
            "q": query or url, "num": 10, "gl": "us", "hl": "en",
        }))
        results = _compact(data.get("organic", []))
        if not results:
            raise RuntimeError("search fallback returned no results")
        return {"webpage": {"title": "Search fallback", "url": url,
                            "content": json.dumps(results, ensure_ascii=False)},
                "provider": "serper_search_fallback"}
    except Exception as error:
        errors.append(f"serper_search_fallback: {error}")
    raise RuntimeError("visit_page unavailable: " + "; ".join(errors))


def image_search(
    image_path: str,
    work_dir: str,
    query: str = "",
    limit: int = 10,
    cache_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Upload a crop to OSS and search it with YDC Lens."""
    source = Path(image_path)
    image_digest = hashlib.sha256(source.read_bytes()).hexdigest()
    return _cached_search("image_search", {
        "image_sha256": image_digest,
        "query": _normalized_query(query),
        "limit": int(limit),
        "location": "us",
        "grounding_context": cache_context or {},
    }, lambda: _image_search_uncached(source, work_dir, query, limit))


def _image_search_uncached(source: Path, work_dir: str, query: str = "", limit: int = 10) -> dict[str, Any]:
    """Perform one uncached image upload and reverse-image search."""
    import oss2
    from adavdr.tools.image_search import run_image_lens_search

    endpoint = _key("OSS_ENDPOINT")
    bucket_name = _key("OSS_BUCKET")
    public_base = _key("OSS_PUBLIC_BASE_URL")
    bucket = oss2.Bucket(oss2.Auth(_key("OSS_ACCESS_KEY_ID"), _key("OSS_ACCESS_KEY_SECRET")), endpoint, bucket_name)
    object_key = f"{os.environ.get('OSS_PREFIX', 'vdr-eval-crops').strip('/')}/{uuid.uuid4().hex}_{source.name}"
    with source.open("rb") as stream:
        bucket.put_object(object_key, stream, headers={"Content-Type": mimetypes.guess_type(str(source))[0] or "image/jpeg"})
    image_url = f"{public_base.rstrip('/')}/{object_key}"
    try:
        try:
            results, _ = _retry(lambda: run_image_lens_search(
                "", image_url, limit, "us", "en", 30,
                response_output_path=Path(work_dir) / "tool_responses.jsonl",
                response_label=f"image_search_{uuid.uuid4().hex}_ydc_lens",
                ydc_api_key=_key("YDC_API_KEY"),
            ))
            if not results:
                raise RuntimeError("YDC Lens returned no results")
            provider = "ydc_lens"
        except Exception as ydc_error:
            data = _retry(lambda: _serper("https://google.serper.dev/images", {
                "q": query or source.stem, "num": limit, "gl": "us", "hl": "en",
            }))
            results = data.get("images", [])
            if not results:
                raise RuntimeError(f"image search unavailable: YDC={ydc_error}; Serper returned no images")
            provider = "serper_images"
    finally:
        bucket.delete_object(object_key)
    return {"image_search_result": {"image_search_results": _compact(results, limit)}, "provider": provider}
