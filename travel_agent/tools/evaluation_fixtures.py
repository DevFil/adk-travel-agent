"""Risultati deterministici dei provider usati esclusivamente nelle evaluation.

Le fixture non simulano prenotazioni: sostituiscono soltanto quotazioni esterne
mutevoli, così il benchmark confronta la scelta e gli argomenti dei tool nelle
stesse condizioni per ogni modello.
"""

from __future__ import annotations

from datetime import date, timedelta
import os
from typing import Any, Dict, Optional

from ..dates import parse_iso_date


def evaluation_fixtures_enabled() -> bool:
    return os.getenv("TRAVEL_AGENT_EVAL_FIXTURES", "").strip().casefold() in {
        "1",
        "true",
        "yes",
    }


def _to_date(value: Optional[str]) -> date:
    """Data ISO usata dalle fixture (default: la data della golden trajectory)."""
    return parse_iso_date(value) or date(2026, 11, 15)


def flight_search_fixture(
    *,
    origin_city: str,
    destination_city: str,
    departure_date: Optional[str],
    return_date: Optional[str],
    duration_days: int,
    passengers: int,
) -> Optional[Dict[str, Any]]:
    if not evaluation_fixtures_enabled():
        return None

    departure = _to_date(departure_date)
    returning = (
        _to_date(return_date)
        if return_date
        else departure + timedelta(days=max(1, duration_days - 1))
    )
    total = 180 * passengers

    origin_name = str(origin_city or "Roma").split(",")[0].strip() or "Roma"
    destination_name = str(destination_city or "Parigi").strip() or "Parigi"
    is_golden_origin = origin_name.casefold() in {"roma", "rome", "fco"}
    origin_code = "FCO" if is_golden_origin else origin_name[:3].upper()
    origin_airport = "Roma Fiumicino" if is_golden_origin else f"Aeroporto di {origin_name}"
    destination_code = (
        "CDG" if destination_name.casefold() in {"parigi", "paris", "cdg"} else destination_name[:3].upper()
    )
    option = {
        "airline": "ITA Airways",
        "departure_airport": origin_code,
        "departure_airport_name": origin_airport,
        "departure_time": "08:10",
        "arrival_time": "10:25",
        "duration": "2h 15m",
        "stops": 0,
        "price_per_person_eur": 180,
        "price_total_eur": total,
        "link": "https://example.invalid/evaluation/flight",
    }
    return {
        "ok": True,
        "fixture": True,
        "quote_id": "eval-flight-roma-parigi-20261115",
        "search_signature": "eval-roma-parigi",
        "retrieved_at": "2026-10-02T12:00:00+00:00",
        "quote_scope": "exact_or_derived_window",
        "source_period": departure.isoformat(),
        "origin": origin_code,
        "destination": destination_code,
        "departure_date": departure.isoformat(),
        "return_date": returning.isoformat(),
        "duration_days": duration_days,
        "passengers": passengers,
        "booking_status": "not_booked",
        "booking_note": "Opzione informativa: nessuna prenotazione è stata effettuata.",
        "best_price_per_person_eur": 180,
        "best_price_total_eur": total,
        "best_airline": "ITA Airways",
        "best_departure_airport": origin_code,
        "best_departure_airport_name": origin_airport,
        "price_evaluation": "quotazione deterministica di evaluation",
        "cheaper_alternatives": [],
        "options": [option],
        "requested_origin_city": origin_city,
        "requested_destination_city": destination_city,
    }


# Mete per cui la fixture simula un provider senza hotel disponibili.
_NO_HOTEL_DESTINATIONS = {"longyearbyen"}


def hotel_search_fixture(
    *,
    destination: str,
    check_in_date: Optional[str],
    check_out_date: Optional[str],
    duration_days: int,
    adults: int,
    hotel_class: Optional[str],
) -> Optional[Dict[str, Any]]:
    if not evaluation_fixtures_enabled():
        return None

    check_in = _to_date(check_in_date)
    check_out = (
        _to_date(check_out_date)
        if check_out_date
        else check_in + timedelta(days=max(1, duration_days - 1))
    )
    nights = (check_out - check_in).days
    if destination.strip().casefold() in _NO_HOTEL_DESTINATIONS:
        # Stessa risposta del tool reale quando il provider non restituisce hotel.
        return {
            "ok": False,
            "fixture": True,
            "error_code": "no_hotel_results",
            "error": "Il provider non ha restituito hotel con prezzi analizzabili per i criteri richiesti.",
            "terminal_for_turn": True,
            "instruction": "Non riprovare con filtri diversi nello stesso turno; comunica l'assenza di risultati.",
            "destination": destination,
            "check_in_date": check_in.isoformat(),
            "check_out_date": check_out.isoformat(),
            "nights": nights,
            "adults": adults,
            "options": [],
            "booking_status": "not_booked",
        }
    total = 100 * nights
    option = {
        "name": "Hotel Lumiere",
        "city": destination,
        "country": "Francia" if destination.casefold() in {"parigi", "paris"} else None,
        "hotel_class": 3,
        "rating": 8.6,
        "reviews": 842,
        "price_per_night_eur": 100,
        "price_total_eur": total,
        "price_tax_status": "taxes_included_or_provider_total",
        "has_free_cancellation": True,
        "link": "https://example.invalid/evaluation/hotel",
    }
    return {
        "ok": True,
        "fixture": True,
        "provider": "evaluation_fixture",
        "quote_id": "eval-hotel-parigi-20261115",
        "search_signature": "eval-hotel-parigi",
        "retrieved_at": "2026-10-02T12:00:00+00:00",
        "quote_scope": "exact_or_derived_window",
        "source_period": check_in.isoformat(),
        "destination": destination,
        "check_in_date": check_in.isoformat(),
        "check_out_date": check_out.isoformat(),
        "duration_days": duration_days,
        "nights": nights,
        "adults": adults,
        "hotel_class": hotel_class,
        "currency": "EUR",
        "booking_status": "not_booked",
        "booking_note": "Opzione informativa: nessuna prenotazione è stata effettuata.",
        "best_hotel": "Hotel Lumiere",
        "best_price_per_night_eur": 100,
        "best_price_total_eur": total,
        "options": [option],
        "price_note": "Quotazione deterministica di evaluation.",
    }


_FIXTURE_VISITS = [
    ("Museo Civico", "Museo", "Centro storico"),
    ("Cattedrale Maggiore", "Cattedrale", "Centro storico"),
    ("Parco del Belvedere", "Parco", "Collina"),
    ("Palazzo Reale", "Palazzo", "Quartiere Reale"),
    ("Mercato Coperto", "Mercato", "Quartiere del Porto"),
    ("Galleria d'Arte Moderna", "Galleria d'arte", "Quartiere delle Arti"),
    ("Giardino Botanico", "Giardino botanico", "Collina"),
    ("Torre Panoramica", "Punto panoramico", "Centro storico"),
]
_FIXTURE_DINING = [
    ("Trattoria del Porto", "Trattoria", "Quartiere del Porto"),
    ("Osteria Centrale", "Osteria", "Centro storico"),
]


def places_fixture(city: str, dining: Optional[bool] = None) -> Optional[Dict[str, Any]]:
    """Stessi luoghi per ogni modello, qualunque query scriva: visite, ristoranti o entrambi."""
    if not evaluation_fixtures_enabled():
        return None
    rows = {True: _FIXTURE_DINING, False: _FIXTURE_VISITS}.get(dining, _FIXTURE_VISITS + _FIXTURE_DINING)
    places = [
        {
            "name": name,
            "type": place_type,
            "neighborhood": area,
            "address": None,
            "rating": None,
            "reviews": None,
            "price": None,
            "lat": None,
            "lon": None,
        }
        for name, place_type, area in rows
    ]
    return {"ok": True, "fixture": True, "city": city, "country": "N/D", "places": places}


def climate_fixture(city: str, month: int) -> Optional[Dict[str, Any]]:
    if not evaluation_fixtures_enabled():
        return None
    return {
        "ok": True,
        "fixture": True,
        "city": city,
        "country": "N/D",
        "month": month,
        "average_max_temp_c": 18.0,
        "average_min_temp_c": 10.0,
        "average_rainy_days": 5,
        "total_rain_mm": 40.0,
        "climate_category": "Mite",
    }


def searchapi_usage_fixture() -> Optional[Dict[str, Any]]:
    """In evaluation nessuna chiamata all'Account API: crediti sempre disponibili."""
    if not evaluation_fixtures_enabled():
        return None
    return {"ok": True, "fixture": True, "remaining_credits": 100, "searches_this_hour": 0, "hourly_rate_limit": 100}


_FIXTURE_EXPLORE = [
    ("Lisbona", "Portogallo", "LIS", 120.0, "TAP Air Portugal", 0),
    ("Valencia", "Spagna", "VLC", 90.0, "Ryanair", 0),
    ("Atene", "Grecia", "ATH", 150.0, "Aegean Airlines", 0),
    ("Parigi", "Francia", "CDG", 110.0, "ITA Airways", 0),
]


def explore_fixture(*, origins: list, departure_date: str, return_date: str) -> Optional[Dict[str, Any]]:
    """Mete fisse di Google Travel Explore, senza chiamate di rete."""
    del departure_date, return_date
    if not evaluation_fixtures_enabled():
        return None
    origin = str((origins or ["Milano"])[0])
    return {
        "ok": True,
        "fixture": True,
        "destinations": [
            {
                "city": city,
                "country": country,
                "airport": airport,
                "price_per_person_eur": price,
                "airline": airline,
                "stops": stops,
                "flight_duration": "2hr 30min",
                "departure_airport": origin[:3].upper(),
            }
            for city, country, airport, price, airline, stops in _FIXTURE_EXPLORE
        ],
        "warnings": [],
    }
