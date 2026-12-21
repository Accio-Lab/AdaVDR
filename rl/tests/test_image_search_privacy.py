"""Image retrieval must keep provider keys out of process arguments and logs."""

import io
import json
import traceback
import urllib.error
import urllib.parse
from unittest.mock import patch

import pytest

from adavdr.tools.image_search import run_image_lens_search


@pytest.mark.parametrize("provider", ["ydc_lens", "serpapi_lens"])
def test_search_credentials_stay_out_of_logs_and_results(tmp_path, provider):
    marker = "fixture +/value"
    encoded = urllib.parse.quote_plus(marker)
    log = tmp_path / "response.txt"
    response = {
        "request": {"api_key": marker},
        "visual_matches": [{"title": "sample", "link": "https://example.org/" + encoded}],
    }
    is_ydc = provider == "ydc_lens"

    def respond(request, timeout):
        if is_ydc:
            assert request.get_header("X-api-key") == marker
        else:
            query = urllib.parse.urlsplit(request.full_url).query
            assert urllib.parse.parse_qs(query)["api_key"] == [marker]
        return io.BytesIO(json.dumps(response).encode())

    with patch("urllib.request.urlopen", respond), patch("subprocess.Popen") as spawn:
        rows, name = run_image_lens_search(
            "" if is_ydc else marker, "https://example.org/image", 1, "us", "en", 10,
            response_output_path=log, ydc_api_key=marker if is_ydc else "",
        )
    spawn.assert_not_called()
    assert name == provider and rows[0]["title"] == "sample"
    for text in [log.read_text(), json.dumps(rows)]:
        assert "sample" in text and marker not in text and encoded not in text


def test_search_error_does_not_echo_server_payload(tmp_path):
    marker = "fixture-secret-to-omit"
    error = urllib.error.HTTPError("https://example.org", 401, marker, {}, io.BytesIO(marker.encode()))
    log = tmp_path / "response.txt"
    with patch("urllib.request.urlopen", side_effect=error), pytest.raises(RuntimeError) as caught:
        run_image_lens_search(marker, "https://example.org/image", 1, "us", "en", 10, log)
    assert "401" in str(caught.value)
    assert marker not in "".join(traceback.format_exception(caught.value))
    assert not log.exists()
