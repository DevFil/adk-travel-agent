"""Accesso comune a SearchApi.io: chiamata HTTP con retry, errori e cache breve."""

from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

import httpx

SEARCHAPI_URL = "https://www.searchapi.io/api/v1/search"

# I prezzi cambiano rapidamente: una quotazione resta valida per 15 minuti.
CACHE_TTL_SECONDS = 15 * 60

QuoteCache = Dict[str, Tuple[datetime, Dict[str, Any]]]


def provider_http_error(response: Any) -> str:
    """Mantiene il messaggio del provider senza esporre credenziali."""
    status_code = getattr(response, "status_code", "unknown")
    detail = None
    try:
        payload = response.json()
        if isinstance(payload, dict):
            detail = payload.get("error") or payload.get("message")
            if isinstance(detail, dict):
                detail = detail.get("message") or detail.get("detail")
    except Exception:
        pass
    if not detail:
        raw_text = str(getattr(response, "text", "") or "").strip()
        if raw_text and len(raw_text) <= 500:
            detail = raw_text
    return f"HTTP {status_code}: {detail}" if detail else f"HTTP {status_code}"


def provider_error_code(status_code: Optional[int]) -> str:
    if status_code == 429:
        return "provider_quota_or_rate_limit"
    if status_code in (401, 403):
        return "provider_authentication"
    if status_code is not None and 400 <= status_code < 500:
        return "provider_invalid_request"
    return "provider_unavailable"


def missing_key_error(env_name: str, label: str) -> Dict[str, Any]:
    return {
        "ok": False,
        "error": f"{env_name} non configurata",
        "error_code": "provider_not_configured",
        "terminal_for_turn": True,
        "instruction": f"Configura la chiave {label}; non riprovare e non inventare prezzi.",
    }


def search(params: Dict[str, Any], label: str, timeout: float) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Esegue la ricerca (massimo 2 tentativi) e restituisce (dati, errore)."""
    last_error = None
    last_status_code: Optional[int] = None
    for _ in range(2):
        try:
            response = httpx.get(SEARCHAPI_URL, params=params, timeout=timeout)
        except Exception as exc:
            last_error = f"Errore di rete ({exc.__class__.__name__}): {exc}"
            continue
        last_status_code = response.status_code
        if response.status_code != 200:
            last_error = provider_http_error(response)
            # Un secondo tentativo non risolve autenticazione, quota o rate
            # limit e favorisce loop del modello.
            if 400 <= response.status_code < 500:
                break
            continue
        data = response.json()
        if not isinstance(data, dict):
            last_error = f"Risposta SearchApi {label} non valida (formato inatteso)"
            continue
        if data.get("error"):
            last_error = str(data["error"])
            break
        return data, None

    terminal = last_status_code is not None and 400 <= last_status_code < 500
    return None, {
        "ok": False,
        "error": last_error or f"Impossibile recuperare i risultati da SearchApi {label}",
        "error_code": provider_error_code(last_status_code),
        "terminal_for_turn": terminal,
        "instruction": (
            "Non riprovare in questo turno. Riporta esattamente l'errore del provider; "
            "non definirlo temporaneo e non inventare prezzi."
            if terminal
            else "Segnala l'errore senza inventare prezzi."
        ),
    }


def cache_get(cache: QuoteCache, key: str) -> Optional[Dict[str, Any]]:
    cached = cache.get(key)
    if not cached:
        return None
    cached_at, result = cached
    if (datetime.now(timezone.utc) - cached_at).total_seconds() <= CACHE_TTL_SECONDS:
        return deepcopy(result)
    cache.pop(key, None)
    return None


def cache_put(cache: QuoteCache, key: str, result: Dict[str, Any], at: Optional[datetime] = None) -> None:
    cache[key] = (at or datetime.now(timezone.utc), deepcopy(result))
