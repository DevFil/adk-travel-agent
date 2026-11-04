"""Tool per la ricerca voli in tempo reale tramite Google Flights (SearchApi.io)."""

import os
import hashlib
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import httpx
from dotenv import load_dotenv
from google.adk.tools import ToolContext

from ..dates import parse_iso_date, today
from . import _searchapi
from .airports import _to_iata, get_nearby_airports
from .evaluation_fixtures import flight_search_fixture, searchapi_usage_fixture

load_dotenv()

SEARCHAPI_KEY = os.getenv("SEARCHAPI_KEY", "")
SEARCHAPI_ACCOUNT_URL = "https://www.searchapi.io/api/v1/me"

_CACHE: _searchapi.QuoteCache = {}
_ACCOUNT_CACHE_TTL_SECONDS = 60
_ACCOUNT_USAGE_CACHE: Optional[tuple[datetime, Dict[str, Any]]] = None

def get_searchapi_account_usage(force_refresh: bool = False) -> Dict[str, Any]:
    """Legge i limiti account SearchApi una volta al minuto, senza consumare ricerche."""
    global _ACCOUNT_USAGE_CACHE

    fixture = searchapi_usage_fixture()
    if fixture is not None:
        return fixture

    now = datetime.now(timezone.utc)
    if not force_refresh and _ACCOUNT_USAGE_CACHE:
        cached_at, cached_result = _ACCOUNT_USAGE_CACHE
        if (now - cached_at).total_seconds() <= _ACCOUNT_CACHE_TTL_SECONDS:
            return deepcopy(cached_result)

    if not SEARCHAPI_KEY:
        return _searchapi.missing_key_error("SEARCHAPI_KEY", "voli")

    try:
        response = httpx.get(
            SEARCHAPI_ACCOUNT_URL,
            headers={"Authorization": f"Bearer {SEARCHAPI_KEY}"},
            timeout=8.0,
        )
    except Exception as exc:
        return {
            "ok": False,
            "error_code": "account_status_unavailable",
            "error": f"Stato account SearchApi non disponibile ({exc.__class__.__name__}): {exc}",
        }

    if response.status_code != 200:
        return {
            "ok": False,
            "error_code": _searchapi.provider_error_code(response.status_code),
            "error": _searchapi.provider_http_error(response),
        }

    try:
        payload = response.json()
    except Exception as exc:
        return {
            "ok": False,
            "error_code": "invalid_provider_response",
            "error": f"Risposta account SearchApi non valida ({exc.__class__.__name__})",
        }
    if not isinstance(payload, dict):
        return {
            "ok": False,
            "error_code": "invalid_provider_response",
            "error": "Risposta account SearchApi non valida (formato inatteso)",
        }

    account = payload.get("account") or {}
    api_usage = payload.get("api_usage") or {}
    current_month_usage = account.get("current_month_usage")
    monthly_allowance = account.get("monthly_allowance")
    remaining_credits = account.get("remaining_credits")
    if (
        remaining_credits is None
        and isinstance(monthly_allowance, (int, float))
        and isinstance(current_month_usage, (int, float))
    ):
        remaining_credits = max(0, monthly_allowance - current_month_usage)

    result = {
        "ok": True,
        "current_month_usage": current_month_usage,
        "monthly_allowance": monthly_allowance,
        "remaining_credits": remaining_credits,
        "searches_this_hour": api_usage.get("searches_this_hour"),
        "hourly_rate_limit": api_usage.get("hourly_rate_limit"),
    }
    _ACCOUNT_USAGE_CACHE = (now, deepcopy(result))
    return result


def searchapi_preflight_error(usage: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Converte soltanto limiti certi in errore; un guasto del check non blocca la ricerca."""
    if not usage.get("ok"):
        if usage.get("error_code") in {
            "provider_not_configured",
            "provider_authentication",
            "provider_quota_or_rate_limit",
        }:
            return {
                **usage,
                "terminal_for_turn": True,
                "instruction": "Riporta esattamente l'errore; non inventare prezzi.",
            }
        return None

    remaining = usage.get("remaining_credits")
    if isinstance(remaining, (int, float)) and remaining <= 0:
        return {
            "ok": False,
            "error_code": "provider_monthly_quota_exhausted",
            "error": "Quota mensile SearchApi Flights esaurita: 0 crediti rimanenti.",
            "terminal_for_turn": True,
            "instruction": "Non riprovare in questo turno e non inventare prezzi.",
        }

    used_this_hour = usage.get("searches_this_hour")
    hourly_limit = usage.get("hourly_rate_limit")
    if (
        isinstance(used_this_hour, (int, float))
        and isinstance(hourly_limit, (int, float))
        and hourly_limit > 0
        and used_this_hour >= hourly_limit
    ):
        return {
            "ok": False,
            "error_code": "provider_hourly_rate_limit",
            "error": "Limite orario SearchApi Flights raggiunto.",
            "terminal_for_turn": True,
            "instruction": "Non riprovare in questo turno e non inventare prezzi.",
        }
    return None


def _quote_snapshot(result: Dict[str, Any]) -> Dict[str, Any]:
    """Riduce una risposta volo ai campi necessari per confrontare due quotazioni."""
    keys = (
        "quote_id",
        "search_signature",
        "retrieved_at",
        "quote_scope",
        "source_period",
        "origin",
        "destination",
        "departure_date",
        "return_date",
        "duration_days",
        "passengers",
        "best_price_per_person_eur",
        "best_price_total_eur",
        "best_airline",
        "best_departure_airport",
        "best_departure_airport_name",
        "price_evaluation",
        "cheaper_alternatives",
        "booking_status",
        "booking_note",
        "options",
    )
    return {key: deepcopy(result.get(key)) for key in keys if result.get(key) is not None}


def _compare_quotes(previous: Dict[str, Any], current: Dict[str, Any]) -> Dict[str, Any]:
    """Spiega deterministicamente se due prezzi sono davvero confrontabili."""
    criteria = ("origin", "destination", "departure_date", "return_date", "passengers")

    def comparable(field: str, value: Any) -> Any:
        if field in ("origin", "destination"):
            return tuple(sorted(code.strip() for code in str(value or "").split(",") if code.strip()))
        return value

    changed = {
        field: {"previous": previous.get(field), "current": current.get(field)}
        for field in criteria
        if comparable(field, previous.get(field)) != comparable(field, current.get(field))
    }
    old_price = previous.get("best_price_per_person_eur")
    new_price = current.get("best_price_per_person_eur")
    comparison: Dict[str, Any] = {
        "same_search_criteria": not changed,
        "changed_criteria": changed,
    }
    if isinstance(old_price, (int, float)) and isinstance(new_price, (int, float)):
        comparison["price_delta_per_person_eur"] = round(new_price - old_price, 2)
    return comparison


def _store_quote(tool_context: Optional[ToolContext], result: Dict[str, Any]) -> None:
    if tool_context is None or not result.get("ok"):
        return
    current = _quote_snapshot(result)
    previous = tool_context.state.get("last_flight_quote")
    if isinstance(previous, dict) and previous.get("quote_id") != current.get("quote_id"):
        result["comparison_to_previous"] = _compare_quotes(previous, current)
        tool_context.state["previous_flight_quote"] = previous
        # google.adk.sessions.State supporta __setitem__, ma non pop/del.
        tool_context.state["selected_flight_option"] = None
        tool_context.state["report_ready"] = False
    tool_context.state["last_flight_quote"] = current


def fetch_return_flight(
    quote: Dict[str, Any],
    departure_token: str,
    *,
    timeout: float = 12.0,
) -> Optional[Dict[str, Any]]:
    """Recupera gli orari del volo di RITORNO per l'andata scelta.

    Google Flights (SearchApi) non espone il ritorno nella risposta A/R iniziale:
    serve una seconda chiamata col `departure_token` dell'opzione selezionata.
    Si fa una sola volta, alla selezione del volo (non per ogni opzione).
    Restituisce i campi `return_*` del volo di ritorno più economico abbinato,
    oppure None se il token manca, la chiave non è configurata o la chiamata fallisce.
    """
    if not departure_token or not SEARCHAPI_KEY:
        return None

    params = {
        "engine": "google_flights",
        "departure_id": quote.get("origin"),
        "arrival_id": quote.get("destination"),
        "outbound_date": quote.get("departure_date"),
        "return_date": quote.get("return_date"),
        "flight_type": "round_trip",
        "sort_by": "price",
        "currency": "EUR",
        "hl": "it",
        "gl": "it",
        "adults": int(quote.get("passengers") or 1),
        "departure_token": departure_token,
        "api_key": SEARCHAPI_KEY,
    }
    data, error = _searchapi.search(params, label="Flights (ritorno)", timeout=timeout)
    if error or not isinstance(data, dict):
        return None

    returns: List[Dict] = (data.get("best_flights") or []) + (data.get("other_flights") or [])
    for item in returns:
        segs = item.get("flights") or []
        if not segs:
            continue
        dep = segs[0].get("departure_airport", {})
        arr = segs[-1].get("arrival_airport", {})
        dur_min = item.get("total_duration", 0)
        return {
            "return_airline": segs[0].get("airline", "N/D"),
            "return_departure_airport": dep.get("id", ""),
            "return_departure_time": dep.get("time", ""),
            "return_arrival_airport": arr.get("id", ""),
            "return_arrival_time": arr.get("time", ""),
            "return_duration": f"{dur_min // 60}h {dur_min % 60}m" if dur_min else "N/D",
            "return_stops": len(item.get("layovers", [])),
        }
    return None


def search_flights(
    origin_city: str,
    destination_city: str,
    departure_date: Optional[str] = None,
    return_date: Optional[str] = None,
    passengers: Optional[int] = None,
    include_nearby_airports: bool = False,
    duration_days: Optional[int] = None,
    tool_context: Optional[ToolContext] = None,
) -> Dict[str, Any]:
    """Cerca voli A/R. Date YYYY-MM-DD; più origini separate da virgola (es. 'Bologna, Milano').

    passengers: se omesso, i viaggiatori del viaggio salvato.
    include_nearby_airports=True se l'utente accetta aeroporti vicini alla partenza.
    """
    trip = {}
    if tool_context is not None:
        trip = tool_context.state.get("trip") or {}
    if passengers is None:
        passengers = trip.get("travelers_count") or 1
    passengers = max(1, int(passengers))
    source_period = trip.get("start_date") or departure_date
    if duration_days is None:
        duration_days = trip.get("duration_days")
    duration_days = max(1, int(duration_days or 3))

    # Date: il modello le passa già in formato ISO.
    dep_date = parse_iso_date(source_period)
    if dep_date is None:
        return {"ok": False, "error": f"Data di andata '{source_period}' non valida: usa il formato YYYY-MM-DD."}
    if dep_date < today():
        return {"ok": False, "error": f"La data di andata {dep_date.isoformat()} è nel passato."}
    ret_date = parse_iso_date(return_date)
    if return_date and ret_date is None:
        return {"ok": False, "error": f"Data di ritorno '{return_date}' non valida: usa il formato YYYY-MM-DD."}
    if ret_date is None or ret_date <= dep_date:
        ret_date = dep_date + timedelta(days=max(1, duration_days - 1))
    dep, ret = dep_date.isoformat(), ret_date.isoformat()
    quote_scope = "exact_or_derived_window"

    fixture = flight_search_fixture(
        origin_city=origin_city,
        destination_city=destination_city,
        departure_date=dep,
        return_date=ret,
        duration_days=duration_days,
        passengers=passengers,
    )
    if fixture is not None:
        _store_quote(tool_context, fixture)
        return _searchapi.slim_for_llm(fixture, "flight")

    # Risoluzione IATA
    orig = _to_iata(origin_city)
    dest = _to_iata(destination_city)

    if not orig:
        return {"ok": False, "error": f"Aeroporto non trovato per la città di partenza '{origin_city}'. Usa un codice IATA (es. VRN, MXP, FCO)."}
    if not dest:
        return {"ok": False, "error": f"Aeroporto non trovato per la città di arrivo '{destination_city}'. Usa un codice IATA (es. BCN, IBZ, LIS)."}

    # Espansione aeroporti vicini calcolata dinamicamente via coordinate GPS
    if include_nearby_airports and orig:
        orig = get_nearby_airports(orig, radius_km=140.0, max_count=10)

    # Cache
    origin_signature = ",".join(sorted(orig.split(",")))
    destination_signature = ",".join(sorted(dest.split(",")))
    criteria_key = f"{origin_signature}|{destination_signature}|{dep}|{ret}|{passengers}"
    cache_key = f"{criteria_key}|{quote_scope}|{source_period or ''}"
    cached = _searchapi.cache_get(_CACHE, cache_key)
    if cached:
        _store_quote(tool_context, cached)
        return _searchapi.slim_for_llm(cached, "flight")

    if not SEARCHAPI_KEY:
        return {
            "ok": False,
            "error": "SEARCHAPI_KEY non configurata",
            "error_code": "provider_not_configured",
            "terminal_for_turn": True,
            "instruction": "Configura la chiave voli; non riprovare e non inventare prezzi.",
        }

    # Chiamata API
    params = {
        "engine": "google_flights",
        "departure_id": orig,
        "arrival_id": dest,
        "outbound_date": dep,
        "return_date": ret,
        "flight_type": "round_trip",
        "sort_by": "price",
        "show_cheapest_flights": True,
        "currency": "EUR",
        "hl": "it",
        "gl": "it",
        "adults": passengers,
        "api_key": SEARCHAPI_KEY,
    }

    data, error = _searchapi.search(params, label="Flights", timeout=12.0)
    if error:
        return error


    all_flights: List[Dict] = data.get("best_flights", []) + data.get("other_flights", [])

    if not all_flights:
        return {
            "ok": True,
            "origin": orig,
            "destination": dest,
            "departure_date": dep,
            "return_date": ret,
            "booking_status": "not_booked",
            "booking_note": "Opzioni informative: nessuna prenotazione è stata effettuata.",
            "options": [],
        }

    # Tre opzioni sono sufficienti per il confronto e limitano il contesto LLM.
    options = []
    for item in all_flights[:3]:
        raw_price = item.get("price")
        if raw_price is None:
            continue
        segs = item.get("flights", [])
        if not segs:
            continue

        total_price = float(raw_price)
        per_person = round(total_price / passengers, 2)
        dur_min = item.get("total_duration", 0)

        departure_airport = segs[0].get("departure_airport", {})
        airline_logo = segs[0].get("airline_logo") or item.get("airline_logo")
        flight_link = (
            item.get("link")
            or f"https://www.google.com/travel/flights?q=Flights+from+{orig}+to+{dest}+on+{dep}"
        )

        options.append({
            "airline": segs[0].get("airline", "N/D"),
            "airline_logo": airline_logo,
            "departure_airport": departure_airport.get("id", orig),
            "departure_airport_name": (
                departure_airport.get("name") or departure_airport.get("id", orig)
            ),
            "departure_time": departure_airport.get("time", ""),
            "arrival_time": segs[-1].get("arrival_airport", {}).get("time", ""),
            "duration": f"{dur_min // 60}h {dur_min % 60}m" if dur_min else "N/D",
            "stops": len(item.get("layovers", [])),
            "price_per_person_eur": per_person,
            "price_total_eur": int(total_price),
            "link": flight_link,
            # Token per recuperare gli orari del RITORNO con una 2ª chiamata, solo
            # quando l'utente sceglie questo volo (vedi `fetch_return_flight`).
            # Google Flights non espone il ritorno nella risposta A/R iniziale.
            "departure_token": item.get("departure_token"),
        })

    if not options:
        return {"ok": False, "error": "Risultati ricevuti ma non analizzabili."}

    best = options[0]

    # Price insights (opzionali)
    price_note = None
    insights = data.get("price_insights")
    if insights:
        level_map = {"low": "conveniente ✅", "typical": "nella media", "high": "sopra la media ⚠️"}
        level = level_map.get(insights.get("price_level", ""), "")
        rng = insights.get("typical_price_range", {})
        if rng.get("low_price") and rng.get("high_price"):
            level += f" (range tipico: {rng['low_price']}€–{rng['high_price']}€)"
        price_note = level or None

    # Date alternative più economiche
    alt_dates = [
        f"{a['departure']} / {a['return']}: {round(a['price'] / passengers)}€/persona"
        for a in (data.get("cheaper_alternatives") or [])[:2]
    ]

    result = {
        "ok": True,
        "quote_scope": quote_scope,
        "source_period": source_period,
        "origin": orig,
        "destination": dest,
        "departure_date": dep,
        "return_date": ret,
        "duration_days": duration_days,
        "passengers": passengers,
        "booking_status": "not_booked",
        "booking_note": "Opzioni informative: nessuna prenotazione è stata effettuata.",
        "best_price_per_person_eur": best["price_per_person_eur"],
        "best_price_total_eur": best["price_total_eur"],
        "best_airline": best["airline"],
        "best_departure_airport": best["departure_airport"],
        "best_departure_airport_name": best["departure_airport_name"],
        "price_evaluation": price_note,
        "cheaper_alternatives": alt_dates,
        "options": options,
    }
    retrieved_at = datetime.now(timezone.utc)
    signature = hashlib.sha256(criteria_key.encode("utf-8")).hexdigest()[:16]
    result["search_signature"] = signature
    result["retrieved_at"] = retrieved_at.isoformat()
    result["quote_id"] = f"{signature}-{int(retrieved_at.timestamp())}"
    _searchapi.cache_put(_CACHE, cache_key, result, at=retrieved_at)
    _store_quote(tool_context, result)
    return _searchapi.slim_for_llm(result, "flight")


def search_best_flight(
    origin_city: str,
    destination_city: str,
    departure_date: Optional[str] = None,
    return_date: Optional[str] = None,
    passengers: int = 1,
    duration_days: Optional[int] = None,
) -> Dict[str, Any]:
    """Restituisce solo il miglior volo A/R, per confrontare rapidamente una destinazione."""
    result = search_flights(
        origin_city=origin_city,
        destination_city=destination_city,
        departure_date=departure_date,
        return_date=return_date,
        passengers=passengers,
        duration_days=duration_days,
    )
    if not result.get("ok"):
        return result
    summary = _quote_snapshot(result)
    summary.pop("options", None)
    return {"ok": True, **summary}
