"""Tool di ricerca attrazioni e punti di interesse (POI) tramite Geoapify Places API."""

import os
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
import httpx

from .weather import _geocode_city

load_dotenv()

GEOAPIFY_PLACES_URL = "https://api.geoapify.com/v2/places"

# Categorie Geoapify per il turismo
CATEGORY_MAPPINGS: Dict[str, str] = {
    "cultura": "heritage,entertainment.museum,building.historic,tourism.sights.place_of_worship",
    "panorami_natura": "leisure.park,tourism.attraction.viewpoint,natural",
    "gastronomia": "catering.restaurant",
    # I ristoranti hanno una categoria dedicata: non devono finire tra i luoghi da visitare
    "citta": "building.historic,tourism.sights,leisure.park",
    "all": "heritage,entertainment.museum,building.historic,tourism.sights.place_of_worship,leisure.park,tourism.attraction.viewpoint",
}

# Parole da escludere per evitare piccole targhe, lapidi, memoriali minori o servizi secondari
EXCLUDED_KEYWORDS = [
    "targa", "lapide", "cippo", "plaque", "statua equestre", "memoriale ai caduti",
    "pa_", "02-", "01-", "monseigneur", "caporal", "docteur", "docteur ",
    "miret must", "farre rebola", "corkidhi", "layret", "lessing", "memorial",
    "biblioteca", "library", "farmacia", "pharmacy", "consolato", "ambasciata",
]


def search_attractions(city: str, categories: Optional[List[str]] = None) -> Dict[str, Any]:
    """Cerca attrazioni turistiche reali e POI tramite Geoapify Places API."""
    api_key = os.getenv("GEOAPIFY_API_KEY", "")
    if not api_key:
        return {"ok": False, "error": "GEOAPIFY_API_KEY non configurata"}
    geo = _geocode_city(city)
    if not geo:
        return {"ok": False, "error": f"Impossibile geolocalizzare la città '{city}'"}

    lat, lon = geo["latitude"], geo["longitude"]

    selected = []
    for category in categories or []:
        c_lower = category.strip().lower()
        if any(term in c_lower for term in ("cult", "muse", "art")):
            selected.append("cultura")
        elif any(term in c_lower for term in ("panoram", "natur", "parc", "mar")):
            selected.append("panorami_natura")
        elif any(term in c_lower for term in ("cib", "food", "gastr", "ristor", "mangiar")):
            selected.append("gastronomia")
        elif any(
            term in c_lower
            for term in ("citt", "quartier", "architett", "vita locale", "urban", "street")
        ):
            selected.append("citta")
    selected = list(dict.fromkeys(selected)) or ["all"]
    geoapify_categories = ",".join(CATEGORY_MAPPINGS[key] for key in selected if key in CATEGORY_MAPPINGS)

    raw_features: List[Dict[str, Any]] = []

    try:
        # Se la ricerca comprende attrazioni/visite (non solo cibo), interroga prima 'heritage'
        # che restituisce i monumenti di massimo rilievo storico e mondiale (UNESCO, palazzi storici, basiliche)
        if selected != ["gastronomia"]:
            try:
                resp_her = httpx.get(
                    GEOAPIFY_PLACES_URL,
                    params={
                        "categories": "heritage",
                        "filter": f"circle:{lon},{lat},10000",
                        "limit": 15,
                        "apiKey": api_key,
                    },
                    timeout=8.0,
                )
                if resp_her.status_code == 200:
                    raw_features.extend(resp_her.json().get("features", []))
            except Exception:
                pass

        # Interroga le categorie specifiche o generali richieste
        resp = httpx.get(
            GEOAPIFY_PLACES_URL,
            params={
                "categories": geoapify_categories,
                "filter": f"circle:{lon},{lat},8000",
                "bias": f"proximity:{lon},{lat}",
                "limit": 30,
                "apiKey": api_key,
            },
            timeout=10.0,
        )
        resp.raise_for_status()
        raw_features.extend(resp.json().get("features", []))

    except httpx.HTTPStatusError as e:
        if not raw_features:
            return {"ok": False, "error": f"Geoapify Places ha risposto HTTP {e.response.status_code}"}
    except Exception as e:
        if not raw_features:
            return {"ok": False, "error": f"Errore Geoapify Places ({e.__class__.__name__})"}

    attractions_list: List[Dict[str, Any]] = []
    seen_names = set()

    for feat in raw_features:
        props = feat.get("properties", {})
        name = props.get("name")
        if not name or len(name) < 4:
            continue

        name_lower = name.lower()
        categories_feat = props.get("categories", [])
        categories_str = str(categories_feat).lower()

        # Esclude lapidi, memoriali minori e opere d'arte da strada (murales/statue secondarie)
        if (
            any(bad in name_lower for bad in EXCLUDED_KEYWORDS)
            or "memorial" in categories_str
            or "artwork" in categories_str
        ):
            continue

        simplified = name.split(" - ")[0].split(" (")[0].strip().lower()
        if simplified in seen_names:
            continue
        seen_names.add(simplified)

        is_indoor = any(c in categories_str for c in ["museum", "building", "place_of_worship", "theatre"])

        if any("restaurant" in c or "food" in c for c in categories_feat):
            item_cat = "gastronomia"
        elif any("museum" in c or "place_of_worship" in c or "heritage" in c for c in categories_feat):
            if any(sq in name_lower for sq in ("piazza", "square", "plaza", "parc", "park", "jardin", "giardino")):
                item_cat = "monumenti_e_scorci"
                is_indoor = False
            else:
                item_cat = "cultura"
        elif any("park" in c or "natural" in c or "viewpoint" in c for c in categories_feat):
            item_cat = "panorami_natura"
            is_indoor = False
        else:
            item_cat = "monumenti_e_scorci"

        neighborhood = props.get("suburb") or props.get("quarter") or props.get("district") or "Centro"
        ticket_cost = (
            15.0 if ("museum" in categories_str or ("heritage" in categories_str and is_indoor))
            else (5.0 if "place_of_worship" in categories_str else 0.0)
        )
        duration_hours = 2.5 if is_indoor else 1.5

        attractions_list.append({
            "name": name,
            "category": item_cat,
            "neighborhood": neighborhood,
            "is_indoor": is_indoor,
            "approx_ticket_eur": ticket_cost,
            "recommended_duration_hours": duration_hours,
        })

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
        attractions_list = visit_places[:14] + dining_places[:2]
    else:
        attractions_list = dining_places[:2]

    return {
        "ok": True,
        "city": geo["name"],
        "country": geo["country"],
        "attractions": attractions_list,
    }
