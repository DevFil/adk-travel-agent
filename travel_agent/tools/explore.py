"""Scoperta delle mete con Google Travel Explore (SearchApi.io).

Una ricerca per città di partenza restituisce le mete raggiungibili in volo
nelle date del viaggio con il prezzo A/R più basso: il Destination Advisor
sceglie le candidate tra mete reali invece di proporle a memoria.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from google.adk.tools import ToolContext

from . import _searchapi
from ..dates import parse_iso_date
from .airports import _AIRPORTS_IATA, _to_iata
from .evaluation_fixtures import explore_fixture
from .flights import SEARCHAPI_KEY, get_searchapi_account_usage, searchapi_preflight_error

_CACHE: _searchapi.QuoteCache = {}
# Le mete arrivano ordinate per popolarità: le prime bastano al confronto e limitano il contesto.
MAX_DESTINATIONS = 40
EXPLORE_STATE_KEY = "explored_destinations"


def _compact_destination(item: Dict[str, Any], origin_airport: str) -> Optional[Dict[str, Any]]:
    flight = item.get("flight") or {}
    if not item.get("name") or flight.get("price") is None:
        return None
    return {
        "city": item["name"],
        "country": item.get("country"),
        "airport": flight.get("airport_code") or item.get("primary_airport"),
        "price_per_person_eur": int(round(float(flight["price"]))),
        "airline": flight.get("airline_name"),
        "stops": flight.get("stops"),
        "flight_duration": flight.get("flight_duration"),
        "departure_airport": origin_airport,
    }


def _explore_from(origin_airport: str, time_period: str, area: Optional[str]) -> Dict[str, Any]:
    cache_key = f"{origin_airport}|{time_period}|{area or ''}"
    cached = _searchapi.cache_get(_CACHE, cache_key)
    if cached:
        return cached
    params = {
        "engine": "google_travel_explore",
        "departure_id": origin_airport,
        "time_period": time_period,
        "currency": "EUR",
        "hl": "it",
        "gl": "IT",
        # Prezzo per una persona: il volo esatto per tutti i viaggiatori si cerca dopo la scelta.
        "adults": 1,
        "api_key": SEARCHAPI_KEY,
    }
    if area:
        params["arrival_id"] = area
    data, error = _searchapi.search(params, label="Travel Explore", timeout=90.0)
    if error:
        return error
    destinations = [
        compact
        for item in data.get("destinations") or []
        if (compact := _compact_destination(item, origin_airport)) is not None
    ]
    result = {"ok": True, "destinations": destinations}
    _searchapi.cache_put(_CACHE, cache_key, result)
    return result


def _airport_code(value: str) -> Optional[str]:
    """Codice IATA indicato dal modello; altrimenti il primo aeroporto risolto per la città."""
    code = str(value or "").strip().upper()
    if code in _AIRPORTS_IATA:
        return code
    return (_to_iata(value) or "").split(",")[0] or None


def explore_destinations(
    departure_airports: List[str],
    period: str,
    duration_days: int,
    budget_per_person_eur: Optional[float] = None,
    area_bounding_box: Optional[str] = None,
    tool_context: Optional[ToolContext] = None,
) -> Dict[str, Any]:
    """Elenca mete reali raggiungibili in volo dalle origini nelle date del viaggio, con il prezzo A/R a persona.

    Args:
        departure_airports: Codice IATA dell'aeroporto principale di ogni città di partenza (uno per città).
        period: Data di partenza YYYY-MM-DD.
        duration_days: Durata del viaggio in giorni.
        budget_per_person_eur: Budget per persona: esclude le mete il cui volo lo supera.
        area_bounding_box: Area richiesta dall'utente come due angoli opposti "[[lat,lon],[lat,lon]]"; ometti per tutto il mondo.
    """
    start = parse_iso_date(period)
    if start is None:
        return {"ok": False, "error": f"Data di partenza '{period}' non valida: usa il formato YYYY-MM-DD."}
    if start < datetime.now().date():
        return {"ok": False, "error": f"La data di partenza {start.isoformat()} è nel passato."}
    end = start + timedelta(days=max(1, int(duration_days or 1) - 1))
    time_period = f"{start.isoformat()}..{end.isoformat()}"
    area = (area_bounding_box or "").strip() or None

    fixture = explore_fixture(origins=departure_airports, departure_date=start.isoformat(), return_date=end.isoformat())
    if fixture is not None:
        result = fixture
    else:
        if not SEARCHAPI_KEY:
            return _searchapi.missing_key_error("SEARCHAPI_KEY", "voli")
        blocker = searchapi_preflight_error(get_searchapi_account_usage())
        if blocker:
            return blocker
        # Travel Explore accetta un solo aeroporto di partenza: una ricerca per aeroporto.
        airports = list(dict.fromkeys(code for code in map(_airport_code, departure_airports) if code))
        if not airports:
            return {"ok": False, "error": f"Nessun aeroporto trovato per le partenze {departure_airports}."}

        # Ricerche in parallelo: ognuna richiede 10-25 secondi al provider.
        with ThreadPoolExecutor(max_workers=len(airports)) as pool:
            results = list(pool.map(lambda airport: _explore_from(airport, time_period, area), airports))
        cheapest: Dict[str, Dict[str, Any]] = {}
        errors = []
        for airport, found in zip(airports, results):
            if not found.get("ok"):
                errors.append(f"{airport}: {found.get('error')}")
                continue
            for destination in found["destinations"]:
                current = cheapest.get(destination["city"])
                if current is None or destination["price_per_person_eur"] < current["price_per_person_eur"]:
                    cheapest[destination["city"]] = destination
        if not cheapest and errors:
            return {"ok": False, "error": "; ".join(errors), "instruction": "Non riprovare: proponi tu 2-3 città."}
        result = {"ok": True, "destinations": list(cheapest.values()), "warnings": errors}

    destinations = result["destinations"]
    if budget_per_person_eur is not None:
        destinations = [item for item in destinations if item["price_per_person_eur"] <= budget_per_person_eur]
    result = {
        **result,
        "departure_date": start.isoformat(),
        "return_date": end.isoformat(),
        "source": "google_travel_explore",
        "price_note": "Prezzo A/R più basso a persona indicato da Google Explore; il volo esatto va cercato dopo la scelta.",
        "destinations": destinations[:MAX_DESTINATIONS],
    }
    if tool_context is not None:
        tool_context.state[EXPLORE_STATE_KEY] = result
    return result
