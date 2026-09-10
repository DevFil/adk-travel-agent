"""Tool per la ricerca voli in tempo reale tramite Google Flights (SearchApi.io)."""

import os
import re
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import httpx
from dotenv import load_dotenv

load_dotenv()

SEARCHAPI_KEY = os.getenv("SEARCHAPI_KEY", "")
SEARCHAPI_URL = "https://www.searchapi.io/api/v1/search"

# cache in memoria
_CACHE: Dict[str, Dict[str, Any]] = {}

#areoporti vicini usati quando l'utente dice "areoporti verona o vicini"
#hardcoded per ora, cercando soluzioni alternative
NEARBY_AIRPORTS: Dict[str, List[str]] = {
    "VRN": ["VRN", "BGY", "VCE", "BLQ"],
    "MIL": ["MXP", "BGY", "LIN"],
    "BGY": ["BGY", "MXP", "LIN"],
    "VCE": ["VCE", "TSF", "VRN"],
    "BLQ": ["BLQ", "VRN", "FLR"],
    "ROM": ["FCO", "CIA"],
    "NAP": ["NAP", "BRI"],
}

# casi dove il nome italiano non è un codice IATA direttamente riconoscibile da Google Flights

CITY_IATA: Dict[str, str] = {
    # Nord Italia
    "verona": "VRN",
    "bergamo": "BGY",
    "orio al serio": "BGY",
    "venezia": "VCE",
    "mestre": "VCE",
    "treviso": "TSF",
    "milano": "MIL",
    "malpensa": "MXP",
    "linate": "LIN",
    "bologna": "BLQ",
    "torino": "TRN",
    "genova": "GOA",
    "trieste": "TRS",
    # Centro Italia
    "roma": "ROM",
    "fiumicino": "FCO",
    "ciampino": "CIA",
    "firenze": "FLR",
    "pisa": "PSA",
    "ancona": "AOI",
    "pescara": "PSR",
    "perugia": "PEG",
    # Sud Italia e Isole
    "napoli": "NAP",
    "bari": "BRI",
    "brindisi": "BDS",
    "lamezia terme": "SUF",
    "lamezia": "SUF",
    "catania": "CTA",
    "palermo": "PMO",
    "trapani": "TPS",
    "cagliari": "CAG",
    "olbia": "OLB",
    "alghero": "AHO",
    "rimini": "RMI",
    # Spagna
    "barcellona": "BCN",
    "madrid": "MAD",
    "siviglia": "SVQ",
    "maiorca": "PMI",
    "palma di maiorca": "PMI",
    "ibiza": "IBZ",
    "minorca": "MAH",
    "tenerife": "TFS",
    "gran canaria": "LPA",
    "fuerteventura": "FUE",
    "lanzarote": "ACE",
    "alicante": "ALC",
    # Portogallo
    "lisbona": "LIS",
    "porto": "OPO",
    "madeira": "FNC",
    "funchal": "FNC",
    # Francia
    "parigi": "CDG",
    "nizza": "NCE",
    "lione": "LYS",
    "marsiglia": "MRS",
    "tolosa": "TLS",
    # Nord Europa
    "londra": "LON",
    "edimburgo": "EDI",
    "dublino": "DUB",
    "berlino": "BER",
    "monaco di baviera": "MUC",
    "monaco": "MUC",
    "francoforte": "FRA",
    "amburgo": "HAM",
    "vienna": "VIE",
    "zurigo": "ZRH",
    "ginevra": "GVA",
    "amsterdam": "AMS",
    "bruxelles": "BRU",
    "copenaghen": "CPH",
    "stoccolma": "ARN",
    # Europa Est / Sud-Est
    "praga": "PRG",
    "budapest": "BUD",
    "varsavia": "WAW",
    "cracovia": "KRK",
    "bucarest": "OTP",
    "zagabria": "ZAG",
    "spalato": "SPU",
    "dubrovnik": "DBV",
    "atene": "ATH",
    "santorini": "JTR",
    "mykonos": "JMK",
    "creta": "HER",
    "rodi": "RHO",
    "salonicco": "SKG",
    "larnaca": "LCA",
    # Extra-Europa più richieste
    "istanbul": "IST",
    "dubai": "DXB",
    "sharm el sheikh": "SSH",
    "marrakech": "RAK",
    "new york": "JFK",
    "los angeles": "LAX",
    "tokyo": "NRT",
    "bangkok": "BKK",
    "singapore": "SIN",
}

MONTH_IT: Dict[str, int] = {
    "gennaio": 1, "febbraio": 2, "marzo": 3, "aprile": 4,
    "maggio": 5, "giugno": 6, "luglio": 7, "agosto": 8,
    "settembre": 9, "ottobre": 10, "novembre": 11, "dicembre": 12,
}


def _to_iata(city: str) -> Optional[str]:
    """Converte un nome di città o gruppo di codici nel codice IATA atteso da SearchApi."""
    s = city.strip()


    if re.fullmatch(r"[A-Za-z]{3}", s):
        return s.upper()

    if re.fullmatch(r"[A-Za-z]{3}(,[A-Za-z]{3})+", s.replace(" ", "")):
        return s.replace(" ", "").upper()

    key = s.lower()

    if key in CITY_IATA:
        return CITY_IATA[key]

    for name, code in CITY_IATA.items():
        if len(name) >= 5 and (name in key or key in name):
            return code

    return None


def _format_date(date_str: Optional[str], default_days: int = 45) -> str:
    """Normalizza una data in YYYY-MM-DD, sempre nel futuro."""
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
                return d.strftime("%Y-%m-%d")
            except ValueError:
                pass

        # nome del mese in italiano
        for name, num in MONTH_IT.items():
            if name in clean:
                year = today.year if num > today.month else today.year + 1
                return datetime(year, num, 15).strftime("%Y-%m-%d")

    return (today + timedelta(days=default_days)).strftime("%Y-%m-%d")


def search_flights(
    origin_city: str,
    destination_city: str,
    departure_date: Optional[str] = None,
    return_date: Optional[str] = None,
    passengers: int = 1,
    include_nearby_airports: bool = False,
) -> Dict[str, Any]:
    """Cerca voli A/R in tempo reale tramite Google Flights (SearchApi.io).

    Restituisce tariffe in EUR, compagnie (incluse low-cost: Ryanair, EasyJet, Vueling),
    orari, durata, numero di scali e valutazione del prezzo rispetto alla media storica.

    IMPORTANTE per ricerche multi-aeroporto: invece di chiamare questo tool più volte,
    passa i codici separati da virgola (es. origin_city="VRN,BGY,VCE") oppure usa
    include_nearby_airports=True — il tool esegue UNA SOLA chiamata API per tutti.

    Args:
        origin_city: Città o codice IATA di partenza (es. 'Verona', 'VRN', 'Milano').
        destination_city: Città o codice IATA di arrivo (es. 'Barcellona', 'BCN', 'Ibiza').
        departure_date: Data partenza 'YYYY-MM-DD', nome mese italiano, o None (default: +45 giorni).
        return_date: Data ritorno 'YYYY-MM-DD' o None (default: +4 giorni dalla partenza).
        passengers: Numero di passeggeri (default: 1). Il prezzo restituito è SEMPRE per persona.
        include_nearby_airports: Se True, allarga la ricerca agli aeroporti vicini all'origine.
    """
    passengers = max(1, int(passengers))

    # Risoluzione IATA
    orig = _to_iata(origin_city)
    dest = _to_iata(destination_city)

    if not orig:
        return {"ok": False, "error": f"Aeroporto non trovato per la città di partenza '{origin_city}'. Usa un codice IATA (es. VRN, MXP, FCO)."}
    if not dest:
        return {"ok": False, "error": f"Aeroporto non trovato per la città di arrivo '{destination_city}'. Usa un codice IATA (es. BCN, IBZ, LIS)."}

    # Espansione aeroporti vicini (una sola chiamata, più aeroporti)
    if include_nearby_airports:
        base = orig.split(",")[0]
        if base in NEARBY_AIRPORTS:
            orig = ",".join(NEARBY_AIRPORTS[base])

    # Date
    dep = _format_date(departure_date, default_days=45)
    dep_dt = datetime.strptime(dep, "%Y-%m-%d")
    if return_date:
        ret = _format_date(return_date, default_days=49)
        if datetime.strptime(ret, "%Y-%m-%d") <= dep_dt:
            ret = (dep_dt + timedelta(days=4)).strftime("%Y-%m-%d")
    else:
        ret = (dep_dt + timedelta(days=4)).strftime("%Y-%m-%d")

    # Cache
    cache_key = f"{orig}|{dest}|{dep}|{ret}|{passengers}"
    if cache_key in _CACHE:
        return _CACHE[cache_key]

    # Chiamata API
    params = {
        "engine": "google_flights",
        "departure_id": orig,
        "arrival_id": dest,
        "outbound_date": dep,
        "return_date": ret,
        "flight_type": "round_trip",
        "currency": "EUR",
        "hl": "it",
        "gl": "it",
        "adults": passengers,
        "api_key": SEARCHAPI_KEY,
    }

    try:
        resp = httpx.get(SEARCHAPI_URL, params=params, timeout=25.0)
        data = resp.json()
    except Exception as e:
        return {"ok": False, "error": f"Errore di rete durante la ricerca voli: {e}"}

    if resp.status_code != 200 or "error" in data:
        return {"ok": False, "error": data.get("error", f"HTTP {resp.status_code}")}

    all_flights: List[Dict] = data.get("best_flights", []) + data.get("other_flights", [])

    if not all_flights:
        return {
            "ok": True,
            "source": "Google Flights via SearchApi.io",
            "origin": orig,
            "destination": dest,
            "departure_date": dep,
            "return_date": ret,
            "total_flights_found": 0,
            "options": [],
            "message": f"Nessun volo trovato tra {orig} e {dest} per le date {dep} / {ret}.",
        }

    # Parsing delle prime 5 opzioni
    options = []
    for item in all_flights[:5]:
        raw_price = item.get("price")
        if raw_price is None:
            continue
        segs = item.get("flights", [])
        if not segs:
            continue

        total_price = float(raw_price)
        per_person = round(total_price / passengers, 2)
        dur_min = item.get("total_duration", 0)

        options.append({
            "airline": segs[0].get("airline", "N/D"),
            "departure_airport": segs[0].get("departure_airport", {}).get("id", orig),
            "departure_time": segs[0].get("departure_airport", {}).get("time", ""),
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

    # Messaggio sintetico
    price_str = f"{best['price_per_person_eur']}€/persona" + (
        f" ({best['price_total_eur']}€ totali per {passengers} passeggeri)" if passengers > 1 else ""
    )
    msg = (
        f"Trovati {len(all_flights)} voli {orig} → {dest} "
        f"({dep} / {ret}). "
        f"Miglior opzione: {best['airline']} da {best['departure_airport']}, "
        f"{price_str}, {best['duration']}, {best['stops']} scal{'o' if best['stops'] == 1 else 'i'}."
    )
    if price_note:
        msg += f" Prezzo {price_note}."
    if alt_dates:
        msg += f" Date alternative: {'; '.join(alt_dates)}."

    result = {
        "ok": True,
        "source": "Google Flights",
        "origin": orig,
        "destination": dest,
        "departure_date": dep,
        "return_date": ret,
        "passengers": passengers,
        "best_price_per_person_eur": best["price_per_person_eur"],
        "best_price_total_eur": best["price_total_eur"],
        "best_airline": best["airline"],
        "best_departure_airport": best["departure_airport"],
        "price_evaluation": price_note,
        "cheaper_alternatives": alt_dates,
        "total_flights_found": len(all_flights),
        "options": options,
        "message": msg,
    }
    _CACHE[cache_key] = result
    return result
