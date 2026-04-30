"""Unit tests for backend/services/model_service.py.

All tests mock ``httpx.post`` to avoid real network calls.

Requirements: 8.1, 8.2, 8.3
"""

from unittest.mock import MagicMock, patch

import httpx
import pytest

import backend.services.model_service as model_service
from backend.services.model_service import CropAIUnavailableError, proxy_predict

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SAMPLE_PAYLOAD = {
    "nitrogen": 90.0,
    "phosphorus": 42.0,
    "potassium": 43.0,
    "temperature": 20.87,
    "humidity": 82.0,
    "rainfall": 202.93,
    "ph": 6.5,
}

SAMPLE_RESPONSE = {
    "recommendations": [
        {"rank": 1, "crop": "rice", "confidence": 0.85, "confidence_pct": "85.0%"},
        {"rank": 2, "crop": "maize", "confidence": 0.10, "confidence_pct": "10.0%"},
        {"rank": 3, "crop": "wheat", "confidence": 0.05, "confidence_pct": "5.0%"},
    ],
    "top_crop": "rice",
}


def _make_mock_response(json_data: dict, status_code: int = 200) -> MagicMock:
    """Build a mock httpx.Response-like object."""
    mock_resp = MagicMock()
    mock_resp.status_code = status_code
    mock_resp.json.return_value = json_data
    if status_code >= 400:
        mock_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            f"HTTP {status_code}",
            request=MagicMock(),
            response=mock_resp,
        )
    else:
        mock_resp.raise_for_status = MagicMock()  # no-op for 2xx
    return mock_resp


# ---------------------------------------------------------------------------
# Tests for proxy_predict() — success path
# ---------------------------------------------------------------------------


class TestProxyPredictSuccess:
    def test_returns_upstream_json_unchanged_on_success(self):
        """proxy_predict must return the upstream JSON dict unchanged on 2xx."""
        with patch("httpx.post", return_value=_make_mock_response(SAMPLE_RESPONSE)):
            result = proxy_predict(SAMPLE_PAYLOAD)

        assert result == SAMPLE_RESPONSE

    def test_posts_to_correct_url(self):
        """proxy_predict must POST to {CROP_AI_URL}/predict."""
        with patch("httpx.post", return_value=_make_mock_response(SAMPLE_RESPONSE)) as mock_post:
            proxy_predict(SAMPLE_PAYLOAD)

        called_url = mock_post.call_args[0][0]
        assert called_url.endswith("/predict")

    def test_forwards_payload_as_json(self):
        """proxy_predict must forward the payload as the JSON body."""
        with patch("httpx.post", return_value=_make_mock_response(SAMPLE_RESPONSE)) as mock_post:
            proxy_predict(SAMPLE_PAYLOAD)

        _, kwargs = mock_post.call_args
        assert kwargs["json"] == SAMPLE_PAYLOAD

    def test_uses_10_second_timeout(self):
        """proxy_predict must use a 10-second timeout."""
        with patch("httpx.post", return_value=_make_mock_response(SAMPLE_RESPONSE)) as mock_post:
            proxy_predict(SAMPLE_PAYLOAD)

        _, kwargs = mock_post.call_args
        assert kwargs["timeout"] == 10

    def test_returns_dict_type(self):
        """proxy_predict must return a dict."""
        with patch("httpx.post", return_value=_make_mock_response(SAMPLE_RESPONSE)):
            result = proxy_predict(SAMPLE_PAYLOAD)

        assert isinstance(result, dict)

    def test_uses_crop_ai_url_env_variable(self, monkeypatch):
        """proxy_predict must use the CROP_AI_URL env variable for the upstream URL."""
        monkeypatch.setenv("CROP_AI_URL", "http://crop-ai:9000")
        # Reload the module-level constant by patching it directly
        monkeypatch.setattr(model_service, "CROP_AI_URL", "http://crop-ai:9000")

        with patch("httpx.post", return_value=_make_mock_response(SAMPLE_RESPONSE)) as mock_post:
            proxy_predict(SAMPLE_PAYLOAD)

        called_url = mock_post.call_args[0][0]
        assert called_url == "http://crop-ai:9000/predict"


# ---------------------------------------------------------------------------
# Tests for proxy_predict() — error paths
# ---------------------------------------------------------------------------


class TestProxyPredictErrors:
    def test_raises_crop_ai_unavailable_on_connect_error(self):
        """CropAIUnavailableError must be raised on httpx.ConnectError."""
        with patch("httpx.post", side_effect=httpx.ConnectError("connection refused")):
            with pytest.raises(CropAIUnavailableError):
                proxy_predict(SAMPLE_PAYLOAD)

    def test_raises_crop_ai_unavailable_on_timeout(self):
        """CropAIUnavailableError must be raised on httpx.TimeoutException."""
        with patch("httpx.post", side_effect=httpx.TimeoutException("timed out")):
            with pytest.raises(CropAIUnavailableError):
                proxy_predict(SAMPLE_PAYLOAD)

    def test_raises_crop_ai_unavailable_on_generic_request_error(self):
        """CropAIUnavailableError must be raised on any httpx.RequestError."""
        with patch("httpx.post", side_effect=httpx.RemoteProtocolError("protocol error")):
            with pytest.raises(CropAIUnavailableError):
                proxy_predict(SAMPLE_PAYLOAD)

    def test_raises_crop_ai_unavailable_on_non_2xx_status(self):
        """CropAIUnavailableError must be raised when upstream returns a non-2xx status."""
        with patch("httpx.post", return_value=_make_mock_response({}, status_code=500)):
            with pytest.raises(CropAIUnavailableError):
                proxy_predict(SAMPLE_PAYLOAD)

    def test_raises_crop_ai_unavailable_on_404(self):
        """CropAIUnavailableError must be raised when upstream returns 404."""
        with patch("httpx.post", return_value=_make_mock_response({}, status_code=404)):
            with pytest.raises(CropAIUnavailableError):
                proxy_predict(SAMPLE_PAYLOAD)

    def test_raises_crop_ai_unavailable_on_422(self):
        """CropAIUnavailableError must be raised when upstream returns 422."""
        with patch("httpx.post", return_value=_make_mock_response({}, status_code=422)):
            with pytest.raises(CropAIUnavailableError):
                proxy_predict(SAMPLE_PAYLOAD)

    def test_error_message_contains_status_code_on_http_error(self):
        """CropAIUnavailableError message must mention the HTTP status code."""
        with patch("httpx.post", return_value=_make_mock_response({}, status_code=503)):
            with pytest.raises(CropAIUnavailableError) as exc_info:
                proxy_predict(SAMPLE_PAYLOAD)

        assert "503" in str(exc_info.value)

    def test_crop_ai_unavailable_error_is_exception_subclass(self):
        """CropAIUnavailableError must be a subclass of Exception."""
        assert issubclass(CropAIUnavailableError, Exception)
