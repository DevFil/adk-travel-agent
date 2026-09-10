"""Tool di ricerca attrazioni e punti di interesse (POI) tramite Geoapify Places API."""

import os
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
import httpx

load_dotenv()

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
GEOAPIFY_PLACES_URL = "https://api.geoapify.com/v2/places"

# Categorie Geoapify per il turismo
CATEGORY_MAPPINGS: Dict[str, str] = {
    "cultura": "entertainment.museum,heritage.unesco,building.historic,tourism.sights.place_of_worship",
    "panorami_natura": "leisure.park,natural,tourism.sights.viewpoint",
    "gastronomia": "catering.restaurant,commercial.food_and_drink",
    "all": "entertainment.museum,heritage.unesco,building.historic,tourism.sights.place_of_worship,leisure.park",
}

# Parole da escludere per evitare piccole targhe, cippi o monumenti minori
EXCLUDED_KEYWORDS = [
    "targa", "lapide", "cippo", "plaque", "statua equestre", "memoriale ai caduti",
    "pa_", "02-", "01-", "monseigneur", "caporal", "docteur", "docteur "
]


def _geocode_city(city: str) -> Optional[Dict[str, Any]]:
    """Risolve il nome della città in coordinate geografiche (lat/lon)."""
    city = city.strip()
    if not city:
        return None
    try:
        resp = httpx.get(
            GEOCODING_URL,
            params={"name": city, "count": 1, "language": "it", "format": "json"},
            timeout=7.0,
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])
        if not results:
            return None
        first = results[0]
        return {
            "name": first.get("name"),
            "latitude": float(first["latitude"]),
            "longitude": float(first["longitude"]),
            "country": first.get("country", ""),
        }
    except Exception:
        return None


def search_attractions(city: str, category: Optional[str] = None) -> Dict[str, Any]:
    """Cerca attrazioni turistiche, monumenti, musei e punti di interesse reali per una città.

    Interroga l'API di Geoapify Places in tempo reale per recuperare i POI geolocalizzati
    suddivisi per quartiere, con indicazione di attività al chiuso o all'aperto.

    Args:
        city: Nome della città (es. 'Verona', 'Barcellona', 'Parigi', 'Amsterdam', 'Roma').
        category: Filtro opzionale: 'cultura', 'panorami_natura', 'gastronomia' (o None per tutte).
    """
    api_key = os.getenv("GEOAPIFY_API_KEY", "943de514460649f4b3e436681bc060e8")
    geo = _geocode_city(city)
    if not geo:
        return {"ok": False, "error": f"Impossibile geolocalizzare la città '{city}'"}

    lat, lon = geo["latitude"], geo["longitude"]

    # Seleziona le categorie da richiedere all'API Geoapify
    cat_key = "all"
    if category:
        c_lower = category.strip().lower()
        if "cult" in c_lower or "muse" in c_lower or "art" in c_lower:
            cat_key = "cultura"
        elif "panoram" in c_lower or "natur" in c_lower or "parc" in c_lower or "mar" in c_lower:
            cat_key = "panorami_natura"
        elif "cib" in c_lower or "gastr" in c_lower or "mangiar" in c_lower:
            cat_key = "gastronomia"

    geoapify_categories = CATEGORY_MAPPINGS.get(cat_key, CATEGORY_MAPPINGS["all"])

    try:
        resp = httpx.get(
            GEOAPIFY_PLACES_URL,
            params={
                "categories": geoapify_categories,
                "filter": f"circle:{lon},{lat},8000",  # Raggio di 8 km dal centro
                "bias": f"proximity:{lon},{lat}",
                "limit": 25,
                "apiKey": api_key,
            },
            timeout=10.0,
        )
        resp.raise_for_status()
        data = resp.json()
        features = data.get("features", [])

        attractions_list: List[Dict[str, Any]] = []
        seen_names = set()

        for feat in features:
            props = feat.get("properties", {})
            name = props.get("name")
            if not name or len(name) < 4:
                continue

            name_lower = name.lower()
            if any(bad in name_lower for bad in EXCLUDED_KEYWORDS):
                continue

            # Deduplica nomi simili
            simplified = name.split(" - ")[0].split(" (")[0].strip().lower()
            if simplified in seen_names:
                continue
            seen_names.add(simplified)

            categories = props.get("categories", [])
            is_indoor = any(c in str(categories) for c in ["museum", "building", "place_of_worship", "theatre"])

            # Categoria standardizzata in italiano
            if any("museum" in c or "place_of_worship" in c or "heritage" in c for c in categories):
                item_cat = "cultura"
            elif any("park" in c or "natural" in c or "viewpoint" in c for c in categories):
                item_cat = "panorami_natura"
            elif any("restaurant" in c or "food" in c for c in categories):
                item_cat = "gastronomia"
            else:
                item_cat = "monumenti_e_scorci"

            neighborhood = props.get("suburb") or props.get("quarter") or props.get("district") or "Centro"
            address = props.get("formatted") or props.get("address_line2") or ""

            # Stima indicativa costo biglietto e durata
            ticket_cost = 15.0 if ("museum" in str(categories) or "heritage" in str(categories)) else (
                5.0 if "place_of_worship" in str(categories) else 0.0
            )
            duration_hours = 2.5 if is_indoor else 1.5

            attractions_list.append({
                "name": name,
                "category": item_cat,
                "neighborhood": neighborhood,
                "address": address,
                "is_indoor": is_indoor,
                "approx_ticket_eur": ticket_cost,
                "recommended_duration_hours": duration_hours,
            })

            if len(attractions_list) >= 12:
                break

        return {
            "ok": True,
            "city": geo["name"],
            "country": geo["country"],
            "source": "Geoapify Places API",
            "total_found": len(attractions_list),
            "attractions": attractions_list,
            "indoor_count": sum(1 for a in attractions_list if a["is_indoor"]),
            "outdoor_count": sum(1 for a in attractions_list if not a["is_indoor"]),
            "message": f"Trovate {len(attractions_list)} attrazioni reali a {geo['name']} tramite Geoapify Places API.",
        }

    except Exception as e:
        return {"ok": False, "error": f"Errore durante l'interrogazione dell'API Geoapify Places: {str(e)}"}
