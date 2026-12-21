"""Image search adapter extracted from the trajectory executor."""
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from adavdr.tools.common_response_log import append_response_log


SERPAPI_ENDPOINT = "https://serpapi.com/search.json"
YDC_SEARCH_ENDPOINT = os.environ.get("YDC_SEARCH_ENDPOINT", "https://api.ydc-index.io/v1/custom/s/search")


def ydc_lens_get(api_key, image_url, gl, hl, timeout):
    if not api_key:
        raise ValueError("Set YDC_API_KEY for YDC Lens search.")
    params = {
        "engine": "google_lens",
        "url": image_url,
        "gl": gl,
        "hl": hl,
    }
    return ydc_get(params, api_key, timeout)


def ydc_get(params, api_key, timeout):
    url = YDC_SEARCH_ENDPOINT + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(
        url,
        headers={"x-api-key": api_key},
        method="GET",
    )
    return _read_search_response(request, timeout, "YDC")


def _read_search_response(request, timeout, provider):
    # The provider may echo credentials in an error response or request URL.
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{provider} search HTTP {exc.code}") from None
    except (OSError, ValueError):
        raise RuntimeError(f"{provider} search failed or returned invalid JSON") from None


def serpapi_lens_get(api_key, image_url, gl, hl, timeout):
    params = {
        "engine": "google_lens",
        "url": image_url,
        "api_key": api_key,
        "gl": gl,
        "hl": hl,
    }
    url = SERPAPI_ENDPOINT + "?" + urllib.parse.urlencode(params)
    # Keep the query string out of subprocess arguments and process listings.
    request = urllib.request.Request(url, method="GET")
    return _read_search_response(request, timeout, "SerpApi")


def compact_serpapi_lens_results(response, limit):
    results = []
    for item in response.get("visual_matches", [])[:limit]:
        row = {
            "title": item.get("title", ""),
            "link": item.get("link", ""),
            "source": item.get("source", ""),
            "imageUrl": item.get("image") or item.get("thumbnail", ""),
            "thumbnailUrl": item.get("thumbnail", ""),
            "position": item.get("position"),
        }
        snippet = item.get("snippet") or item.get("description") or ""
        if snippet:
            row["snippet"] = snippet
        results.append(row)
    return results


def run_image_lens_search(
    serpapi_api_key,
    image_url,
    num_results,
    gl,
    hl,
    timeout,
    response_output_path=None,
    response_label="serpapi_lens",
    ydc_api_key="",
):
    provider = "ydc_lens" if ydc_api_key else "serpapi_lens"
    if ydc_api_key:
        response = ydc_lens_get(ydc_api_key, image_url, gl, hl, timeout)
    else:
        if not serpapi_api_key:
            raise ValueError("Set YDC_API_KEY or SERPAPI_API_KEY for image search.")
        response = serpapi_lens_get(serpapi_api_key, image_url, gl, hl, timeout)
    if response.get("error"):
        raise RuntimeError(f"{provider} returned a search error")
    results = compact_serpapi_lens_results(response, num_results)
    # Do not forward provider request metadata to the model, logs or cache.
    key = ydc_api_key or serpapi_api_key
    variants = {key, urllib.parse.quote_plus(key), urllib.parse.quote(key, safe="")}
    for row in results:
        for field, value in row.items():
            if isinstance(value, str):
                for secret in variants:
                    value = value.replace(secret, "[redacted]")
                row[field] = value
    append_response_log(response_output_path, response_label, {"visual_matches": results})
    return results, provider
