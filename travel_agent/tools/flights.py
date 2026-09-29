"""Tool per la ricerca voli in tempo reale tramite Google Flights (SearchApi.io)."""

import os
import re
import hashlib
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import httpx
from dotenv import load_dotenv
from google.adk.tools import ToolContext

load_dotenv()

SEARCHAPI_KEY = os.getenv("SEARCHAPI_KEY", "")
SEARCHAPI_URL = "https://www.searchapi.io/api/v1/search"
SEARCHAPI_ACCOUNT_URL = "https://www.searchapi.io/api/v1/me"

# Cache breve: i prezzi dei voli cambiano rapidamente e non devono restare validi
# per tutta la vita del processo.
_CACHE_TTL_SECONDS = 15 * 60
_CACHE: Dict[str, tuple[datetime, Dict[str, Any]]] = {}
_ACCOUNT_CACHE_TTL_SECONDS = 60
_ACCOUNT_USAGE_CACHE: Optional[tuple[datetime, Dict[str, Any]]] = None

import math
import airportsdata
from .weather import _geocode_city

# Caricamento del database globale IATA (7800+ aeroporti mondiali)
_AIRPORTS_IATA = airportsdata.load("IATA")


def _provider_http_error(response: Any) -> str:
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


def _provider_error_code(status_code: Optional[int]) -> str:
    if status_code == 429:
        return "provider_quota_or_rate_limit"
    if status_code in (401, 403):
        return "provider_authentication"
    if status_code is not None and 400 <= status_code < 500:
        return "provider_invalid_request"
    return "provider_unavailable"


def get_searchapi_account_usage(force_refresh: bool = False) -> Dict[str, Any]:
    """Legge i limiti account SearchApi una volta al minuto, senza consumare ricerche."""
    global _ACCOUNT_USAGE_CACHE

    now = datetime.now(timezone.utc)
    if not force_refresh and _ACCOUNT_USAGE_CACHE:
        cached_at, cached_result = _ACCOUNT_USAGE_CACHE
        if (now - cached_at).total_seconds() <= _ACCOUNT_CACHE_TTL_SECONDS:
            return deepcopy(cached_result)

    if not SEARCHAPI_KEY:
        return {
            "ok": False,
            "error_code": "provider_not_configured",
            "error": "SEARCHAPI_KEY non configurata",
        }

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
            "error_code": _provider_error_code(response.status_code),
            "error": _provider_http_error(response),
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

    # Le origini esplicite vengono sempre conservate. Gli aeroporti aggiuntivi
    # riempiono soltanto i posti rimanenti.
    result = list(seeds)
    for code, _ in sorted(ranked, key=lambda item: item[1]):
        if code not in result:
            result.append(code)
        if len(result) >= max(max_count, len(seeds)):
            break
    return ",".join(result)


MONTH_IT: Dict[str, int] = {
    "gennaio": 1, "febbraio": 2, "marzo": 3, "aprile": 4,
    "maggio": 5, "giugno": 6, "luglio": 7, "agosto": 8,
    "settembre": 9, "ottobre": 10, "novembre": 11, "dicembre": 12,
}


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
    """Converte un nome di città o gruppo di codici nel codice IATA atteso da SearchApi.

    Supporta separatori multipli (es. 'Bologna, Milano', 'Bologna o Milano', 'Verona/Bergamo').
    """
    if not city:
        return None
    s = str(city).strip()
    if not s:
        return None

    # Normalizza separatori comuni (" o ", " e ", " or ", " and ", "/", ",")
    delimiters = [",", "/", " e ", " o ", " and ", " or ", " - "]
    pattern = "|".join(re.escape(d) for d in delimiters)
    parts = [p.strip() for p in re.split(pattern, s, flags=re.IGNORECASE) if p.strip()]

    if len(parts) > 1:
        resolved_list: List[str] = []
        for part in parts:
            res = _resolve_single_iata(part)
            if res:
                resolved_list.extend(res.split(","))
        if resolved_list:
            seen = set()
            unique_res = [x for x in resolved_list if not (x in seen or seen.add(x))]
            return ",".join(unique_res)

    return _resolve_single_iata(s)



def _format_date_with_source(
    date_str: Optional[str],
    default_days: int = 45,
) -> tuple[str, str]:
    """Normalizza una data e dichiara se deriva da data, mese o fallback."""
    today = datetime.now().date()

    if date_str:
        clean = str(date_str).strip().lower()

        # formato YYYY-MM-DD
        m = re.search(r"\d{4}-\d{2}-\d{2}", clean)
        if m:
            try:
                d = datetime.strptime(m.group(), "%Y-%m-%d").date()
                if d <= today:
                    year = today.year if (d.month > today.month or (d.month == today.month and d.day > today.day)) else today.year + 1
                    d = d.replace(year=year)
                return d.strftime("%Y-%m-%d"), "explicit_date"
            except ValueError:
                pass

        # nome del mese in italiano
        for name, num in MONTH_IT.items():
            if name in clean:
                explicit_year = re.search(r"\b(20\d{2})\b", clean)
                year = (
                    int(explicit_year.group(1))
                    if explicit_year
                    else (today.year if num > today.month else today.year + 1)
                )
                representative_day = 15
                if "inizio" in clean or "prima settimana" in clean:
                    representative_day = 3
                elif "fine" in clean or "ultima settimana" in clean:
                    representative_day = 24
                candidate = datetime(year, num, representative_day).date()
                if candidate <= today:
                    candidate = candidate.replace(year=today.year + 1)
                return candidate.strftime("%Y-%m-%d"), "representative_month_date"

    return (today + timedelta(days=default_days)).strftime("%Y-%m-%d"), "default_date"


def _format_date(date_str: Optional[str], default_days: int = 45) -> str:
    """Compatibilità interna: restituisce soltanto la data normalizzata."""
    return _format_date_with_source(date_str, default_days)[0]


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


def search_flights(
    origin_city: str,
    destination_city: str,
    departure_date: Optional[str] = None,
    return_date: Optional[str] = None,
    passengers: int = 1,
    include_nearby_airports: bool = False,
    duration_days: Optional[int] = None,
    tool_context: Optional[ToolContext] = None,
) -> Dict[str, Any]:
    """Cerca voli A/R; completa periodo/durata dallo stato e marca le date campione."""
    passengers = max(1, int(passengers))

    trip = {}
    if tool_context is not None:
        trip = tool_context.state.get("trip") or {}
    source_period = trip.get("start_date") or departure_date
    if duration_days is None:
        duration_days = trip.get("duration_days")
    duration_days = max(1, int(duration_days or 3))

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


    # Date
    dep, departure_source = _format_date_with_source(source_period, default_days=45)
    dep_dt = datetime.strptime(dep, "%Y-%m-%d")
    if return_date:
        ret, _ = _format_date_with_source(return_date, default_days=45 + duration_days - 1)
        if datetime.strptime(ret, "%Y-%m-%d") <= dep_dt:
            ret = (dep_dt + timedelta(days=max(1, duration_days - 1))).strftime("%Y-%m-%d")
    else:
        ret = (dep_dt + timedelta(days=max(1, duration_days - 1))).strftime("%Y-%m-%d")

    quote_scope = {
        "explicit_date": "exact_or_derived_window",
        "representative_month_date": "representative_period",
        "default_date": "default_window",
    }[departure_source]

    # Cache
    origin_signature = ",".join(sorted(orig.split(",")))
    destination_signature = ",".join(sorted(dest.split(",")))
    criteria_key = f"{origin_signature}|{destination_signature}|{dep}|{ret}|{passengers}"
    cache_key = f"{criteria_key}|{quote_scope}|{source_period or ''}"
    cached = _CACHE.get(cache_key)
    if cached:
        cached_at, cached_result = cached
        if (datetime.now(timezone.utc) - cached_at).total_seconds() <= _CACHE_TTL_SECONDS:
            result = deepcopy(cached_result)
            _store_quote(tool_context, result)
            return result
        _CACHE.pop(cache_key, None)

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

    # Chiamata API con retry automatico trasparente (max 2 tentativi, timeout 12s)
    data = None
    last_err_msg = None
    last_status_code: Optional[int] = None
    for attempt in range(2):
        try:
            resp = httpx.get(SEARCHAPI_URL, params=params, timeout=12.0)
            last_status_code = resp.status_code
            if resp.status_code == 200:
                data = resp.json()
                if not isinstance(data, dict):
                    data = None
                    last_err_msg = "Risposta SearchApi Flights non valida (formato inatteso)"
                    continue
                if "error" in data:
                    last_err_msg = str(data.get("error") or "Errore API SearchApi")
                    break
                else:
                    break
            else:
                last_err_msg = _provider_http_error(resp)
                # Un secondo tentativo immediato non risolve autenticazione,
                # quota o rate limit e favorisce loop del modello.
                if 400 <= resp.status_code < 500:
                    break
        except Exception as e:
            last_err_msg = f"Errore di rete ({e.__class__.__name__}): {e}"

    if data is None or "error" in data:
        terminal = last_status_code is not None and 400 <= last_status_code < 500
        return {
            "ok": False,
            "error": last_err_msg or "Impossibile recuperare i voli da SearchApi",
            "error_code": _provider_error_code(last_status_code),
            "terminal_for_turn": terminal,
            "instruction": (
                "Non riprovare in questo turno. Riporta esattamente l'errore del provider; "
                "non definirlo temporaneo e non inventare prezzi."
                if terminal
                else "Segnala l'errore senza inventare prezzi."
            ),
        }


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
        options.append({
            "airline": segs[0].get("airline", "N/D"),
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
    _CACHE[cache_key] = (retrieved_at, deepcopy(result))
    _store_quote(tool_context, result)
    return result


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
    return {
        key: result.get(key)
        for key in (
            "ok",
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
        )
    }
