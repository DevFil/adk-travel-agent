"""Tool di ricerca luoghi reali (attrazioni, ristoranti) tramite Google Maps (SearchApi.io)."""

import os
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv

from . import _searchapi
from .evaluation_fixtures import places_fixture
from .weather import _geocode_city

load_dotenv()

_CACHE: _searchapi.QuoteCache = {}


def _parse_local_result(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Riduce un risultato di Google Maps ai campi che servono all'itinerario, senza reinterpretarli."""
    name = item.get("title")
    if not isinstance(name, str) or len(name.strip()) < 3 or name.strip().isdigit():
        return None

    raw_addr = item.get("address") or ""
    neighborhood = None
    parts = [p.strip() for p in raw_addr.split(",") if p.strip()]
    if parts:
        first = parts[0]
        if not any(c.isdigit() for c in first) or len(first.split()) > 1:
            neighborhood = first

    gps = item.get("gps_coordinates") or {}
    return {
        "name": name.strip(),
        "type": item.get("type"),
        "neighborhood": neighborhood,
        "address": raw_addr or None,
        "rating": item.get("rating"),
        "reviews": item.get("reviews"),
        "price": item.get("price"),
        "lat": gps.get("latitude"),
        "lon": gps.get("longitude"),
    }


def search_places(city: str, query: str, dining: Optional[bool] = None) -> Dict[str, Any]:
    """Cerca luoghi reali in una città su Google Maps con la query scritta dal modello.

    `dining` non cambia la ricerca: indica solo quale lista restituisce la fixture di evaluation
    (True = ristoranti, False = visite, None = entrambe).
    """
    query = str(query or "").strip()
    if not query:
        return {"ok": False, "error": "La query di ricerca non può essere vuota."}

    fixture = places_fixture(city, dining)
    if fixture is not None:
        return fixture

    api_key = os.getenv("SEARCHAPI_KEY", "")
    if not api_key:
        return _searchapi.missing_key_error("SEARCHAPI_KEY", "attrazioni e luoghi di interesse")

    geo = _geocode_city(city)
    if not geo:
        return {"ok": False, "error": f"Impossibile geolocalizzare la città '{city}'"}

    query_text = f"{query} a {city}"
    cache_key = f"google_maps|{query_text}"
    data = _searchapi.cache_get(_CACHE, cache_key)
    if not data or "local_results" not in data:
        params = {
            "engine": "google_maps",
            "q": query_text,
            "api_key": api_key,
            "hl": "it",
            "gl": "it",
        }
        data, err = _searchapi.search(params, label="Google Maps Places", timeout=12.0)
        if err:
            return {"ok": False, "error": err.get("error")}
        if not data or not isinstance(data.get("local_results"), list):
            data = {"local_results": []}
        else:
            _searchapi.cache_put(_CACHE, cache_key, data)

    places: List[Dict[str, Any]] = []
    seen_names = set()
    for item in data["local_results"]:
        parsed = _parse_local_result(item)
        if not parsed:
            continue
        simplified = parsed["name"].split(" - ")[0].split(" (")[0].strip().lower()
        if simplified in seen_names:
            continue
        seen_names.add(simplified)
        places.append(parsed)

    return {
        "ok": True,
        "city": geo["name"],
        "country": geo["country"],
        "query": query,
        "places": places,
    }
