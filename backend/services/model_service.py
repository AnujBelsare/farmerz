"""Crop AI prediction proxy service for the District Service API.

Forwards prediction requests to the upstream Crop_AI_Service and returns
the response unchanged.

Sub-task 5 — proxy_predict using httpx (Requirements: 8.1, 8.2, 8.3)
"""

import os

import httpx

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CROP_AI_URL: str = os.getenv("CROP_AI_URL", "http://localhost:8000")

# ---------------------------------------------------------------------------
# Typed exception
# ---------------------------------------------------------------------------


class CropAIUnavailableError(Exception):
    """Raised when the Crop_AI_Service is unreachable or returns a non-2xx status."""


# ---------------------------------------------------------------------------
# Sub-task 5 — Prediction proxy
# ---------------------------------------------------------------------------


def proxy_predict(payload: dict) -> dict:
    """Forward *payload* to the Crop_AI_Service ``/predict`` endpoint.

    Sends a synchronous POST request to ``{CROP_AI_URL}/predict`` with the
    given payload and returns the upstream JSON response as a dict, unchanged.

    Args:
        payload: A dict containing the 7 prediction fields (nitrogen,
            phosphorus, potassium, temperature, humidity, rainfall, ph).

    Returns:
        The upstream JSON response as a plain dict (e.g.
        ``{"recommendations": [...], "top_crop": "..."}``).

    Raises:
        CropAIUnavailableError: When the upstream service is unreachable
            (``httpx.ConnectError``, ``httpx.TimeoutException``, any
            ``httpx.RequestError``) or returns a non-2xx HTTP status code.

    Requirements: 8.1, 8.2, 8.3
    """
    url = f"{CROP_AI_URL}/predict"
    try:
        response = httpx.post(url, json=payload, timeout=10)
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise CropAIUnavailableError(
            f"Crop AI service returned HTTP {exc.response.status_code}"
        ) from exc
    except httpx.TimeoutException as exc:
        raise CropAIUnavailableError(
            "Crop AI service request timed out after 10 seconds"
        ) from exc
    except httpx.RequestError as exc:
        raise CropAIUnavailableError(
            f"Crop AI service is unreachable: {exc}"
        ) from exc

    return response.json()
