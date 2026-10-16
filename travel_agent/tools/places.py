"""Tool di ricerca attrazioni e punti di interesse (POI) tramite Google Maps (SearchApi.io)."""

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Literal, Optional, Tuple
from dotenv import load_dotenv

from . import _searchapi
from .evaluation_fixtures import attractions_fixture
from .weather import _geocode_city

load_dotenv()

SEARCHAPI_KEY = os.getenv("SEARCHAPI_KEY", "")

# Cache breve per evitare ricerche duplicate nello stesso turno/sessione
_CACHE: _searchapi.QuoteCache = {}

# Categorie per il turismo
CATEGORY_MAPPINGS: Dict[str, str] = {
    "cultura": "musei e monumenti storici",
    "panorami_natura": "parchi giardini e punti panoramici",
    "gastronomia": "migliori ristoranti tipici",
    # I ristoranti hanno una categoria dedicata: non devono finire tra i luoghi da visitare
    "citta": "principali attrazioni turistiche e monumenti",
    "all": "principali attrazioni turistiche",
}

# Categorie di ricerca tra cui sceglie il modello (valori ammessi nello schema dei tool).
PlaceCategory = Literal["cultura", "panorami_natura", "gastronomia", "citta"]
# Categorie assegnate alle attrazioni trovate
AttractionCategory = Literal["cultura", "panorami_natura", "monumenti_e_scorci", "gastronomia"]


def _parse_local_result(item: Dict[str, Any], force_category: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Estrae e normalizza un punto di interesse restituito da SearchApi Google Maps."""
    name = item.get("title")
    if not isinstance(name, str) or len(name.strip()) < 3 or name.strip().isdigit():
        return None
    name = name.strip()

    types_list = [item.get("type") or ""]
    if isinstance(item.get("types"), list):
        types_list.extend(item.get("types"))
    types_str = " ".join(t for t in types_list if isinstance(t, str)).lower()

    if force_category == "gastronomia" or any(
        w in types_str
        for w in (
            "ristorante", "trattoria", "osteria", "pizzeria", "cucina",
            "bar", "caffè", "pub", "restaurant", "food", "catering", "steakhouse"
        )
    ):
        cat: AttractionCategory = "gastronomia"
        is_indoor = True
        ticket = 0
        duration = 1.5
    elif any(
        w in types_str
        for w in (
            "parco", "giardino", "panoram", "natura", "spiaggia", "lago",
            "cascata", "riserva", "park", "garden", "viewpoint", "nature", "beach"
        )
    ):
        cat = "panorami_natura"
        is_indoor = False
        ticket = 0
        duration = 2.0
    elif any(
        w in types_str
        for w in (
            "museo", "galleria", "basilica", "chiesa", "cattedrale", "teatro",
            "palazzo", "castello", "archeolog", "museum", "gallery", "art",
            "church", "cathedral", "theatre", "castle", "palace"
        )
    ):
        cat = "cultura"
        is_indoor = True
        ticket = 15.0 if any(m in types_str for m in ("museo", "museum", "galleria", "gallery", "palazzo", "castello")) else (5.0 if any(c in types_str for c in ("basilica", "chiesa", "church", "cattedrale", "cathedral")) else 10.0)
        duration = 2.5
    else:
        cat = "monumenti_e_scorci"
        is_indoor = False
        ticket = 0
        duration = 1.0

    raw_addr = item.get("address") or ""
    neighborhood = "Centro"
    if raw_addr:
        parts = [p.strip() for p in raw_addr.split(",") if p.strip()]
        if parts:
            first = parts[0]
            if not any(c.isdigit() for c in first) or len(first.split()) > 1:
                neighborhood = first

    gps = item.get("gps_coordinates") or {}
    lat = gps.get("latitude")
    lon = gps.get("longitude")

    return {
        "name": name,
        "category": cat,
        "neighborhood": neighborhood,
        "is_indoor": is_indoor,
        "approx_ticket_eur": ticket,
        "recommended_duration_hours": duration,
        "lat": lat,
        "lon": lon,
    }


def search_attractions(city: str, categories: Optional[List[str]] = None) -> Dict[str, Any]:
    """Cerca attrazioni turistiche reali e POI tramite Google Maps (SearchApi.io).

    `categories` contiene chiavi di CATEGORY_MAPPINGS (es. "cultura"); vuoto = tutte.
    """
    unknown = [category for category in categories or [] if category not in CATEGORY_MAPPINGS or category == "all"]
    if unknown:
        valid = ", ".join(key for key in CATEGORY_MAPPINGS if key != "all")
        return {"ok": False, "error": f"Categorie non valide {unknown}: usa {valid}."}

    fixture = attractions_fixture(city, categories)
    if fixture is not None:
        return fixture

    api_key = os.getenv("SEARCHAPI_KEY", "")
    if not api_key:
        return _searchapi.missing_key_error("SEARCHAPI_KEY", "attrazioni e luoghi di interesse")

    geo = _geocode_city(city)
    if not geo:
        return {"ok": False, "error": f"Impossibile geolocalizzare la città '{city}'"}

    selected = list(dict.fromkeys(categories or []))

    # Determina le ricerche da effettuare su Google Maps
    queries: List[Tuple[str, Optional[str]]] = []
    if selected == ["gastronomia"]:
        queries.append((f"migliori ristoranti tipici a {city}", "gastronomia"))
    elif "gastronomia" in selected:
        queries.append((f"principali attrazioni e luoghi di interesse a {city}", None))
        queries.append((f"migliori ristoranti tipici a {city}", "gastronomia"))
    elif selected == ["cultura"]:
        queries.append((f"principali musei e monumenti storici a {city}", "cultura"))
    elif selected == ["panorami_natura"]:
        queries.append((f"parchi e punti panoramici a {city}", "panorami_natura"))
    else:
        # Default / citta / categorie multiple: ricerca attrazioni principali + selezione dining
        queries.append((f"principali attrazioni turistiche a {city}", None))
        queries.append((f"migliori ristoranti tipici a {city}", "gastronomia"))

    def _fetch_query(query_text: str) -> Tuple[Optional[List[Dict[str, Any]]], Optional[str]]:
        cache_key = f"google_maps|{query_text}"
        cached = _searchapi.cache_get(_CACHE, cache_key)
        if cached and "local_results" in cached:
            return cached["local_results"], None
        params = {
            "engine": "google_maps",
            "q": query_text,
            "api_key": api_key,
            "hl": "it",
            "gl": "it",
        }
        data, err = _searchapi.search(params, label="Google Maps Places", timeout=12.0)
        if err:
            return None, err.get("error")
        if not data or not isinstance(data.get("local_results"), list):
            return [], None
        _searchapi.cache_put(_CACHE, cache_key, data)
        return data["local_results"], None

    raw_results_with_cat: List[Tuple[Dict[str, Any], Optional[str]]] = []
    last_error: Optional[str] = None

    if len(queries) == 1:
        res_list, err = _fetch_query(queries[0][0])
        if err:
            last_error = err
        elif res_list:
            for item in res_list:
                raw_results_with_cat.append((item, queries[0][1]))
    else:
        with ThreadPoolExecutor(max_workers=min(len(queries), 3)) as executor:
            futures = [executor.submit(_fetch_query, q[0]) for q in queries]
            for (q_text, force_cat), fut in zip(queries, futures):
                try:
                    res_list, err = fut.result()
                    if err:
                        last_error = err
                    elif res_list:
                        for item in res_list:
                            raw_results_with_cat.append((item, force_cat))
                except Exception as exc:
                    last_error = f"Errore Google Maps: {exc}"

    if not raw_results_with_cat and last_error:
        return {"ok": False, "error": last_error}

    attractions_list: List[Dict[str, Any]] = []
    seen_names = set()

    for item, force_cat in raw_results_with_cat:
        parsed = _parse_local_result(item, force_category=force_cat)
        if not parsed:
            continue
        simplified = parsed["name"].split(" - ")[0].split(" (")[0].strip().lower()
        if simplified in seen_names:
            continue
        seen_names.add(simplified)
        attractions_list.append(parsed)

    visit_places = [
        attraction
        for attraction in attractions_list
        if attraction.get("category") != "gastronomia"
    ]
    dining_places = [
        attraction
        for attraction in attractions_list
        if attraction.get("category") == "gastronomia"
    ]

    if visit_places:
        # Fino a 14 attrazioni diurne e 7 ristoranti per la sera
        final_attractions = visit_places[:14] + dining_places[:7]
    else:
        final_attractions = dining_places[:7]

    return {
        "ok": True,
        "city": geo["name"],
        "country": geo["country"],
        "attractions": final_attractions,
    }
