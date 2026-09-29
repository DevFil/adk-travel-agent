"""Tool meteo e stagionalità climatica tramite Open-Meteo API (senza API key)."""

from datetime import datetime
from typing import Any, Dict, List, Optional
import httpx

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

# Mappatura codici meteo WMO standard
WEATHER_CODES: Dict[int, str] = {
    0: "Sereno",
    1: "Prevalentemente sereno",
    2: "Parzialmente nuvoloso",
    3: "Coperto",
    45: "Nebbia",
    48: "Nebbia con brina",
    51: "Pioggerella leggera",
    53: "Pioggerella moderata",
    55: "Pioggerella intensa",
    61: "Pioggia debole",
    63: "Pioggia moderata",
    65: "Pioggia forte",
    71: "Neve debole",
    73: "Neve moderata",
    75: "Neve intensa",
    80: "Rovesci di pioggia deboli",
    81: "Rovesci di pioggia moderati",
    82: "Rovesci violenti",
    95: "Temporale",
    96: "Temporale con grandine",
    99: "Temporale violento con grandine",
}

MONTH_MAP: Dict[str, int] = {
    "gennaio": 1, "febbraio": 2, "marzo": 3, "aprile": 4,
    "maggio": 5, "giugno": 6, "luglio": 7, "agosto": 8,
    "settembre": 9, "ottobre": 10, "novembre": 11, "dicembre": 12,
}


_GEO_CACHE: Dict[str, Optional[Dict[str, Any]]] = {}
_CLIMATE_CACHE: Dict[str, Dict[str, Any]] = {}
_FORECAST_CACHE: Dict[str, Dict[str, Any]] = {}


def _geocode_city(city: str) -> Optional[Dict[str, Any]]:
    """Risolve nome città in coordinate geografiche (con cache in memoria)."""
    city_clean = city.strip()
    if not city_clean:
        return None

    key = city_clean.lower()
    if key in _GEO_CACHE:
        return _GEO_CACHE[key]

    try:
        resp = httpx.get(
            GEOCODING_URL,
            params={"name": city_clean, "count": 1, "language": "it", "format": "json"},
            timeout=7.0,
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])
        if not results:
            _GEO_CACHE[key] = None
            return None
        first = results[0]
        res = {
            "name": first.get("name"),
            "latitude": float(first["latitude"]),
            "longitude": float(first["longitude"]),
            "country": first.get("country", ""),
            "country_code": first.get("country_code", ""),
        }
        _GEO_CACHE[key] = res
        return res
    except Exception:
        return None



def get_weather_forecast(city: str, days: int = 5) -> Dict[str, Any]:
    """Recupera da 1 a 7 giorni di previsioni meteo per una città."""
    days = max(1, min(days, 7))
    geo = _geocode_city(city)
    if not geo:
        return {"ok": False, "error": f"Impossibile geolocalizzare la città '{city}'"}

    try:
        resp = httpx.get(
            FORECAST_URL,
            params={
                "latitude": geo["latitude"],
                "longitude": geo["longitude"],
                "daily": (
                    "temperature_2m_max,temperature_2m_min,"
                    "precipitation_sum,precipitation_probability_max,weather_code"
                ),
                "timezone": "auto",
                "forecast_days": days,
            },
            timeout=8.0,
        )
        resp.raise_for_status()
        data = resp.json()
        daily = data.get("daily", {})

        forecast_list: List[Dict[str, Any]] = []
        has_rainy_days = False

        for date_str, t_max, t_min, precip_mm, precip_prob, code in zip(
            daily.get("time", []),
            daily.get("temperature_2m_max", []),
            daily.get("temperature_2m_min", []),
            daily.get("precipitation_sum", []),
            daily.get("precipitation_probability_max", []),
            daily.get("weather_code", []),
        ):
            condition = WEATHER_CODES.get(int(code), f"Codice WMO {code}")
            prob = int(precip_prob) if precip_prob is not None else 0
            rain_expected = prob >= 40 or (precip_mm is not None and precip_mm >= 1.0)
            if rain_expected:
                has_rainy_days = True

            forecast_list.append({
                "date": date_str,
                "temp_max_c": round(float(t_max), 1) if t_max is not None else None,
                "temp_min_c": round(float(t_min), 1) if t_min is not None else None,
                "condition": condition,
                "precipitation_probability_percent": prob,
                "rain_mm": round(float(precip_mm), 1) if precip_mm is not None else 0.0,
                "indoor_recommended": rain_expected,
            })

        return {
            "ok": True,
            "city": geo["name"],
            "country": geo["country"],
            "forecast": forecast_list,
            "has_rainy_days": has_rainy_days,
        }
    except Exception as e:
        return {"ok": False, "error": f"Errore nel recupero previsioni: {str(e)}"}


def get_climate_seasonality(city: str, month: str | int) -> Dict[str, Any]:
    """Restituisce temperature e pioggia medie storiche per città e mese."""
    month_num: Optional[int] = None
    if isinstance(month, int):
        month_num = month
    elif isinstance(month, str):
        cleaned = month.strip().lower()
        if cleaned.isdigit():
            month_num = int(cleaned)
        else:
            month_num = MONTH_MAP.get(cleaned)

    if not month_num or not (1 <= month_num <= 12):
        return {"ok": False, "error": f"Mese '{month}' non recognized (usa es. 'maggio' o numero 1-12)"}

    cache_key = f"{city.strip().lower()}:{month_num}"
    if cache_key in _CLIMATE_CACHE:
        return _CLIMATE_CACHE[cache_key]

    geo = _geocode_city(city)
    if not geo:
        return {"ok": False, "error": f"Impossibile geolocalizzare la città '{city}'"}

    # Usiamo l'archivio climatico di riferimento (anno solare precedente completo)
    ref_year = datetime.now().year - 1
    start_date = f"{ref_year}-{month_num:02d}-01"
    # Numero giorni indicativo
    days_in_month = 31 if month_num in (1, 3, 5, 7, 8, 10, 12) else (30 if month_num != 2 else 28)
    end_date = f"{ref_year}-{month_num:02d}-{days_in_month:02d}"

    try:
        resp = httpx.get(
            ARCHIVE_URL,
            params={
                "latitude": geo["latitude"],
                "longitude": geo["longitude"],
                "start_date": start_date,
                "end_date": end_date,
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
                "timezone": "auto",
            },
            timeout=8.0,
        )
        resp.raise_for_status()
        data = resp.json()
        daily = data.get("daily", {})

        temps_max = [t for t in daily.get("temperature_2m_max", []) if t is not None]
        temps_min = [t for t in daily.get("temperature_2m_min", []) if t is not None]
        precip = [p for p in daily.get("precipitation_sum", []) if p is not None]

        if not temps_max:
            return {"ok": False, "error": "Dati storici non disponibili per la città selezionata"}

        avg_max = round(sum(temps_max) / len(temps_max), 1)
        avg_min = round(sum(temps_min) / len(temps_min), 1)
        rainy_days = sum(1 for p in precip if p >= 1.0)
        total_rain_mm = round(sum(precip), 1)

        # Valutazione sintetica del comfort climatico
        climate_tag = "Mite e piacevole"
        if avg_max >= 28:
            climate_tag = "Molto caldo / estivo"
        elif avg_max <= 10:
            climate_tag = "Freddo / invernale"
        elif rainy_days >= 15:
            climate_tag = "Spesso piovoso / umido"

        month_names_it = [
            "Gennaio", "Febbraio", "Marzo", "Aprile", "Maggio", "Giugno",
            "Luglio", "Agosto", "Settembre", "Ottobre", "Novembre", "Dicembre"
        ]

        result = {
            "ok": True,
            "city": geo["name"],
            "country": geo["country"],
            "month": month_names_it[month_num - 1],
            "average_max_temp_c": avg_max,
            "average_min_temp_c": avg_min,
            "average_rainy_days": rainy_days,
            "total_precipitation_mm": total_rain_mm,
            "climate_category": climate_tag,
        }
        _CLIMATE_CACHE[cache_key] = result
        return result
    except Exception as e:
        return {"ok": False, "error": f"Errore nel recupero dati climatici: {str(e)}"}
