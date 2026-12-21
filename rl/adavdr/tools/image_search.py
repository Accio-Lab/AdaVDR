"""Image search adapter extracted from the trajectory executor."""
import json
import os
import shutil
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from adavdr.tools.common_response_log import append_response_log


SERPAPI_ENDPOINT = "https://serpapi.com/search.json"
YDC_SEARCH_ENDPOINT = os.environ.get("YDC_SEARCH_ENDPOINT", "https://api.ydc-index.io/v1/custom/s/search")


def ydc_lens_get(api_key, image_url, gl, hl, timeout):
    if not api_key:
        raise ValueError("Set YDC_API_KEY or pass --ydc-api-key for YDC Lens search.")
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
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"YDC search HTTP {exc.code}: {body}") from exc


def serpapi_lens_get(api_key, image_url, gl, hl, timeout):
    params = {
        "engine": "google_lens",
        "url": image_url,
        "api_key": api_key,
        "gl": gl,
        "hl": hl,
    }
    url = SERPAPI_ENDPOINT + "?" + urllib.parse.urlencode(params)
    curl_path = shutil.which("curl")
    if curl_path:
        cmd = [
            curl_path,
            "-L",
            "-sS",
            "--connect-timeout",
            str(max(1, min(10, int(timeout or 10)))),
            "--max-time",
            str(max(1, int(timeout or 60))),
            url,
        ]
        try:
            output = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True)
            return json.loads(output)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"SerpApi curl failed: {exc.output}") from exc
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"SerpApi curl returned non-JSON: {output[:500]}") from exc

    request = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"SerpApi HTTP {exc.code}: {body}") from exc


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
            raise ValueError("Set YDC_API_KEY/SERPAPI_API_KEY or pass --ydc-api-key/--serpapi-api-key for image_search.")
        response = serpapi_lens_get(serpapi_api_key, image_url, gl, hl, timeout)
    append_response_log(response_output_path, response_label, response)
    if response.get("error"):
        raise RuntimeError(f"{provider} error: {response['error']}")
    return compact_serpapi_lens_results(response, num_results), provider
