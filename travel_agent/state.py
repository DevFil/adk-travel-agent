"""Stato persistente e compatto del viaggio per Google ADK."""

from copy import deepcopy
import json
import unicodedata
from typing import Any, Dict, List, Mapping, Optional

from google.adk.tools import ToolContext

from .dates import parse_iso_date


INITIAL_TRIP_STATE: Dict[str, Any] = {
    "origins": [],
    "destination": None,
    "start_date": None,
    "duration_days": None,
    "budget_per_person_eur": None,
    "travelers_count": 1,
    "interests": [],
    "hotel_class": None,
    "status": "DISCOVERY",
}


CLIENT_RENDERS_TRIP_DATA = "client_renders_trip_data"


def _clean_list(values: Optional[List[str]]) -> List[str]:
    if not values:
        return []
    return list(dict.fromkeys(str(value).strip() for value in values if str(value).strip()))


def _destination_key(value: Any) -> str:
    normalized = unicodedata.normalize("NFKD", str(value or "").strip().casefold())
    return "".join(char for char in normalized if not unicodedata.combining(char))


def _selected_destination_quote(state: Mapping[str, Any], destination: str) -> Optional[Dict[str, Any]]:
    advice = state.get("destination_advice")
    if not isinstance(advice, dict):
        return None
    selected = _destination_key(destination)
    for option in advice.get("options") or []:
        if isinstance(option, dict) and _destination_key(option.get("city")) == selected:
            quote = option.get("flight_quote")
            return deepcopy(quote) if isinstance(quote, dict) else None
    return None


def _migrate_trip(raw_trip: Mapping[str, Any]) -> Dict[str, Any]:
    """Converte in memoria gli stati creati dalla versione precedente."""
    trip = deepcopy(INITIAL_TRIP_STATE)
    trip.update({key: value for key, value in raw_trip.items() if key in trip})

    legacy_origin = raw_trip.get("origin")
    if not trip["origins"] and legacy_origin:
        trip["origins"] = [legacy_origin]
    trip["origins"] = _clean_list(trip["origins"])

    if trip["budget_per_person_eur"] is None and raw_trip.get("budget_eur") is not None:
        trip["budget_per_person_eur"] = raw_trip["budget_eur"]
    trip["interests"] = _clean_list(trip.get("interests"))
    return trip


def get_trip_state(tool_context: ToolContext) -> Dict[str, Any]:
    """Recupera lo stato e migra automaticamente il vecchio formato."""
    trip = _migrate_trip(tool_context.state.get("trip", {}))
    tool_context.state["trip"] = trip
    return trip


def _missing_fields(trip: Mapping[str, Any]) -> List[str]:
    fields = (
        ("destination", "destinazione"),
        ("origins", "città di partenza"),
        ("start_date", "periodo o data di partenza"),
        ("duration_days", "durata in giorni"),
        ("budget_per_person_eur", "budget per persona"),
    )
    return [label for key, label in fields if not trip.get(key)]


def update_trip_details(
    origins: Optional[List[str]] = None,
    destination: Optional[str] = None,
    start_date: Optional[str] = None,
    duration_days: Optional[int] = None,
    budget_per_person_eur: Optional[float] = None,
    travelers_count: Optional[int] = None,
    interests: Optional[List[str]] = None,
    hotel_class: Optional[str] = None,
    tool_context: Optional[ToolContext] = None,
) -> Dict[str, Any]:
    """Salva i vincoli espliciti dell'utente.

    Args:
        origins: Tutte le città di partenza indicate.
        destination: Meta confermata dall'utente.
        start_date: Data di partenza YYYY-MM-DD.
        duration_days: Durata in giorni.
        budget_per_person_eur: Budget massimo per singolo viaggiatore.
        travelers_count: Numero di viaggiatori.
        interests: Preferenze e stile del viaggio.
        hotel_class: Classe o filtro stelle dell'hotel (es. '3,4,5' o '3').
    """
    if tool_context is None:
        return {"ok": False, "error": "ToolContext non disponibile"}

    if start_date is not None and parse_iso_date(start_date) is None:
        return {"ok": False, "error": f"start_date '{start_date}' non valida: usa il formato YYYY-MM-DD."}
    for name, value in (("origins", origins), ("interests", interests)):
        if isinstance(value, str):
            return {"ok": False, "error": f"{name} deve essere una lista JSON di stringhe, es. [\"Verona\"], non una stringa."}

    trip = get_trip_state(tool_context)
    updated: Dict[str, Any] = {}

    if origins is not None:
        clean_origins = _clean_list(origins)
        trip["origins"] = clean_origins
        updated["origins"] = clean_origins
    if destination is not None:
        clean_destination = destination.strip()
        trip["destination"] = clean_destination or None
        updated["destination"] = trip["destination"]
        selected_quote = _selected_destination_quote(tool_context.state, clean_destination)
        if selected_quote:
            current_quote = tool_context.state.get("last_flight_quote")
            if isinstance(current_quote, dict) and current_quote.get("quote_id") != selected_quote.get("quote_id"):
                tool_context.state["previous_flight_quote"] = current_quote
            tool_context.state["last_flight_quote"] = selected_quote
    if start_date is not None:
        trip["start_date"] = start_date.strip()
        updated["start_date"] = trip["start_date"]
    if duration_days is not None:
        trip["duration_days"] = duration_days
        updated["duration_days"] = duration_days
    if budget_per_person_eur is not None:
        trip["budget_per_person_eur"] = budget_per_person_eur
        updated["budget_per_person_eur"] = budget_per_person_eur
    if travelers_count is not None:
        trip["travelers_count"] = travelers_count
        updated["travelers_count"] = travelers_count
    if interests is not None:
        trip["interests"] = _clean_list([*(trip.get("interests") or []), *interests])
        updated["interests"] = trip["interests"]
    if hotel_class is not None:
        clean_hotel_class = str(hotel_class).strip() or None
        trip["hotel_class"] = clean_hotel_class
        updated["hotel_class"] = clean_hotel_class

    if trip.get("destination"):
        trip["status"] = "LOGISTICS_PLANNING"
    elif tool_context.state.get("destination_advice"):
        trip["status"] = "DESTINATION_CHOICE"
    else:
        trip["status"] = "DISCOVERY"
    tool_context.state["trip"] = trip

    return {"ok": True, "updated": updated, "missing": _missing_fields(trip)}


def _quote_options(quote: Mapping[str, Any], kind: str) -> List[Dict[str, Any]]:
    """Opzioni numerate di una quotazione, nello stesso ordine del riquadro mostrato all'utente."""
    options = [opt for opt in quote.get("options") or [] if isinstance(opt, dict)]
    if options:
        return options
    fallback = (
        {
            "airline": quote.get("best_airline"),
            "departure_airport": quote.get("best_departure_airport"),
            "departure_airport_name": quote.get("best_departure_airport_name"),
            "price_per_person_eur": quote.get("best_price_per_person_eur"),
            "price_total_eur": quote.get("best_price_total_eur"),
        }
        if kind == "flight"
        else {
            "name": quote.get("best_hotel"),
            "price_per_night_eur": quote.get("best_price_per_night_eur"),
            "price_total_eur": quote.get("best_price_total_eur"),
        }
    )
    fallback = {key: value for key, value in fallback.items() if value is not None}
    return [fallback] if fallback else []


def select_trip_options(
    flight_option: Optional[int] = None,
    hotel_option: Optional[int] = None,
    tool_context: Optional[ToolContext] = None,
) -> Dict[str, Any]:
    """Registra volo e/o hotel scelti dall'utente (selezionati, non prenotati).

    Args:
        flight_option: Numero (da 1) del volo scelto nel riquadro.
        hotel_option: Numero (da 1) dell'hotel scelto nel riquadro.
    """
    if tool_context is None:
        return {"ok": False, "error": "ToolContext non disponibile"}

    state = tool_context.state
    selected: Dict[str, Any] = {}
    errors: List[str] = []
    for kind, number, quote_key, state_key in (
        ("flight", flight_option, "last_flight_quote", "selected_flight_option"),
        ("hotel", hotel_option, "last_hotel_quote", "selected_hotel_option"),
    ):
        if number is None:
            continue
        label = "volo" if kind == "flight" else "hotel"
        quote = state.get(quote_key)
        options = _quote_options(quote, kind) if isinstance(quote, dict) else []
        if not options:
            errors.append(f"Nessuna ricerca {label} disponibile: esegui prima la ricerca.")
            continue
        if not 1 <= int(number) <= len(options):
            errors.append(f"Opzione {label} {number} inesistente: scegli un numero da 1 a {len(options)}.")
            continue
        option = {key: value for key, value in options[int(number) - 1].items() if value is not None}
        if kind == "flight":
            # Il token dell'andata scelta serve solo a recuperare gli orari del
            # ritorno (una chiamata extra): non va salvato né mostrato all'LLM.
            departure_token = option.pop("departure_token", None)
            if departure_token:
                from .tools.flights import fetch_return_flight
                return_leg = fetch_return_flight(quote, departure_token)
                if return_leg:
                    option.update(return_leg)
        state[state_key] = {
            "selection_status": "selected_not_booked",
            "quote_id": quote.get("quote_id"),
            "selected_option": option,
        }
        selected[kind] = option

    report_ready = bool(state.get("selected_flight_option") and state.get("selected_hotel_option"))
    state["report_ready"] = report_ready
    result: Dict[str, Any] = {"ok": bool(selected) and not errors, "selected": selected, "report_ready": report_ready}
    if errors:
        result["errors"] = errors
    if not selected and not errors:
        result["error"] = "Indica il numero dell'opzione di volo e/o hotel scelta."
    return result


def _compact_quote_for_prompt(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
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
        "best_airline",
        "best_departure_airport",
        "best_departure_airport_name",
        "cheaper_alternatives",
    )
    return {key: value.get(key) for key in keys if value.get(key) is not None}


def _compact_hotel_quote_for_prompt(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    keys = (
        "quote_id",
        "search_signature",
        "retrieved_at",
        "quote_scope",
        "source_period",
        "destination",
        "check_in_date",
        "check_out_date",
        "nights",
        "adults",
        "hotel_class",
        "best_hotel",
        "best_price_per_night_eur",
        "best_price_total_eur",
        "options",
    )
    return {key: value.get(key) for key in keys if value.get(key) is not None}


def _compact_itinerary_for_prompt(itinerary: Any) -> Dict[str, Any]:
    """Itinerario ridotto alle sole fasce giornaliere (senza note, costi e attrazioni)."""
    days = itinerary.get("days") if isinstance(itinerary, dict) else None
    if not isinstance(days, list) or not all(isinstance(day, dict) for day in days):
        return {
            "destination": itinerary.get("destination") if isinstance(itinerary, dict) else None,
            "note": "Piano completo omesso dal prompt per contenere i token.",
        }
    return {
        "destination": itinerary.get("destination"),
        "days": [
            {
                "day": day.get("day"),
                **{slot: str(day.get(slot) or "")[:160] for slot in ("morning", "afternoon", "evening")},
            }
            for day in days[:14]
        ],
    }


def compact_state_for_prompt(state: Mapping[str, Any]) -> str:
    """Serializza solo lo stato utile al coordinatore, con un limite prudente."""
    snapshot: Dict[str, Any] = {"trip": _migrate_trip(state.get("trip", {}))}
    for key in (
        "destination_advice",
        "itinerary_plan",
        "last_flight_quote",
        "previous_flight_quote",
        "last_hotel_quote",
        "previous_hotel_quote",
        "selected_flight_option",
        "selected_hotel_option",
        "report_ready",
    ):
        value = state.get(key)
        if value:
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except json.JSONDecodeError:
                    value = value[:4000]
            if key in ("last_flight_quote", "previous_flight_quote"):
                value = _compact_quote_for_prompt(value)
            elif key in ("last_hotel_quote", "previous_hotel_quote"):
                value = _compact_hotel_quote_for_prompt(value)
            elif key == "itinerary_plan" and isinstance(value, dict):
                # Le attrazioni grezze (coordinate, durate) servono solo alla mappa della UI.
                value = {k: v for k, v in value.items() if k != "attractions"}
            snapshot[key] = value

    if snapshot.get("itinerary_plan"):
        snapshot["trip"]["status"] = "COMPLETED"
    elif snapshot.get("report_ready"):
        snapshot["trip"]["status"] = "READY_FOR_REPORT"
    elif snapshot.get("destination_advice") and not snapshot["trip"].get("destination"):
        snapshot["trip"]["status"] = "DESTINATION_CHOICE"

    serialized = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"), default=str)
    # Si sfoltiscono prima i consigli sulle mete, poi (se serve ancora) l'itinerario.
    if len(serialized) > 6000 and snapshot.get("destination_advice"):
        advice = snapshot["destination_advice"]
        if isinstance(advice, dict):
            snapshot["destination_advice"] = {
                "options": [
                    {key: option.get(key) for key in ("city", "country", "iata", "budget_fit")}
                    for option in advice.get("options", [])[:3]
                    if isinstance(option, dict)
                ],
                "recommended_city": advice.get("recommended_city"),
                "recommendation_reason": advice.get("recommendation_reason"),
            }
        else:
            snapshot["destination_advice"] = str(advice)[:1500]
        serialized = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"), default=str)
    if len(serialized) > 6000:
        itinerary = snapshot.get("itinerary_plan")
        if itinerary:
            # Prima si tengono solo le fasce dei giorni: il report finale deve riportare
            # il piano aggiornato, comprese le modifiche fatte con l'Itinerary Planner.
            snapshot["itinerary_plan"] = _compact_itinerary_for_prompt(itinerary)
            serialized = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"), default=str)
        if itinerary and len(serialized) > 6000:
            snapshot["itinerary_plan"] = {
                "destination": itinerary.get("destination") if isinstance(itinerary, dict) else None,
                "note": "Piano completo omesso dal prompt per contenere i token.",
            }
        serialized = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"), default=str)
    if len(serialized) > 6000:
        serialized = json.dumps(
            {
                "trip": snapshot["trip"],
                "last_flight_quote": snapshot.get("last_flight_quote"),
                "previous_flight_quote": snapshot.get("previous_flight_quote"),
                "last_hotel_quote": snapshot.get("last_hotel_quote"),
                "previous_hotel_quote": snapshot.get("previous_hotel_quote"),
                "selected_flight_option": snapshot.get("selected_flight_option"),
                "selected_hotel_option": snapshot.get("selected_hotel_option"),
                "report_ready": snapshot.get("report_ready"),
                "note": "Risultati estesi omessi per contenere i token.",
            },
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )
    return serialized
