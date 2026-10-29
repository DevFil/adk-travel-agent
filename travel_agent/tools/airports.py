"""Risoluzione di città e codici in aeroporti IATA (database airportsdata + geocoding)."""

import math
import re
from typing import List, Optional

import airportsdata

from .weather import _geocode_city

_AIRPORTS_IATA = airportsdata.load("IATA")


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calcola la distanza geodesica in km tra due coordinate geografiche."""
    r = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return r * c


def get_nearby_airports(iata_codes: str, radius_km: float = 140.0, max_count: int = 10) -> str:
    """Espande ogni aeroporto iniziale senza perdere le altre città di partenza."""
    seeds = list(
        dict.fromkeys(
            code.strip().upper()
            for code in str(iata_codes).split(",")
            if code.strip().upper() in _AIRPORTS_IATA
        )
    )
    if not seeds:
        return iata_codes

    ranked: List[tuple[str, float]] = []
    for seed_index, seed in enumerate(seeds):
        info = _AIRPORTS_IATA.get(seed)
        if not info or not info.get("lat") or not info.get("lon"):
            continue
        origin_lat, origin_lon = info["lat"], info["lon"]
        for code, data in _AIRPORTS_IATA.items():
            if not data.get("lat") or not data.get("lon"):
                continue
            dist = _haversine_km(origin_lat, origin_lon, data["lat"], data["lon"])
            if dist > radius_km:
                continue
            name = (data.get("name") or "").lower()
            if "air base" in name or "heliport" in name:
                continue
            score = dist + seed_index * 0.001
            if "international" in name or "airport" in name:
                score -= 20
            ranked.append((code, score))


    result = list(seeds)
    for code, _ in sorted(ranked, key=lambda item: item[1]):
        if code not in result:
            result.append(code)
        if len(result) >= max(max_count, len(seeds)):
            break
    return ",".join(result)


def _resolve_single_iata(city_str: str) -> Optional[str]:
    """Risolve dinamicamente qualsiasi toponimo o codice nel database IATA globale senza liste hardcoded."""
    s = city_str.strip()
    if not s:
        return None

    # 1. Se è già un codice IATA di 3 lettere valido nel database
    up = s.upper()
    if up in _AIRPORTS_IATA:
        return up

    # 2. Serie di codici IATA separati da virgola (es. VRN,BGY)
    if re.fullmatch(r"[A-Za-z]{3}(,[A-Za-z]{3})+", s.replace(" ", "")):
        return s.replace(" ", "").upper()

    # 3. Risoluzione geospaziale universale (supporta qualsiasi lingua, frazione o città senza aeroporto)
    geo = _geocode_city(s)
    if not geo:
        return None

    target_lat = geo["latitude"]
    target_lon = geo["longitude"]
    target_cc = (geo.get("country_code") or "").upper()

    candidates = []
    for code, data in _AIRPORTS_IATA.items():
        if data.get("lat") and data.get("lon"):
            dist = _haversine_km(target_lat, target_lon, data["lat"], data["lon"])
            if dist <= 150:
                name = (data.get("name") or "").lower()
                cc = (data.get("country") or "").upper()
                if "air base" in name or "heliport" in name:
                    continue

                score = dist
                if target_cc and cc == target_cc:
                    score -= 30  # priorità stesso paese
                if "international" in name or "airport" in name:
                    score -= 25
                candidates.append((code, dist, score))

    if not candidates:
        for code, data in _AIRPORTS_IATA.items():
            if data.get("lat") and data.get("lon"):
                dist = _haversine_km(target_lat, target_lon, data["lat"], data["lon"])
                if dist <= 300:
                    candidates.append((code, dist, dist))

    if candidates:
        candidates.sort(key=lambda x: x[2])
        return ",".join([c[0] for c in candidates[:3]])

    return None


def _to_iata(city: str) -> Optional[str]:
    """Converte città o codici separati da virgola (es. 'Bologna, Milano') nei codici IATA per SearchApi."""
    parts = [part.strip() for part in str(city or "").split(",") if part.strip()]
    resolved: List[str] = []
    for part in parts:
        for code in (_resolve_single_iata(part) or "").split(","):
            if code and code not in resolved:
                resolved.append(code)
    return ",".join(resolved) or None


def get_country_code(place: str) -> Optional[str]:
    """Codice paese ISO2 maiuscolo della località (o None). Usa il DB IATA per i
    codici aeroporto e il geocoding (con cache) per i nomi di città. Serve a
    disambiguare le ricerche testuali: 'Barcelona' va geolocalizzata in Spagna, non
    in Italia solo perché l'utente parte da lì."""
    s = str(place or "").strip()
    if not s:
        return None
    up = s.upper()
    if up in _AIRPORTS_IATA:
        return (_AIRPORTS_IATA[up].get("country") or "").upper() or None
    try:
        geo = _geocode_city(s)
    except Exception:
        return None
    if geo:
        return (geo.get("country_code") or "").upper() or None
    return None
