"""Stato persistente e compatto del viaggio per Google ADK."""

from copy import deepcopy
import json
import re
import unicodedata
from typing import Any, Dict, List, Mapping, Optional

from google.adk.tools import ToolContext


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

_PLACEHOLDER_DESTINATIONS = (
    "da definire",
    "non definita",
    "da scegliere",
    "qualsiasi",
    "europa",
)

_MONTH_PATTERN = (
    "gennaio|febbraio|marzo|aprile|maggio|giugno|luglio|agosto|"
    "settembre|ottobre|novembre|dicembre"
)


def _extract_origins(text: str) -> List[str]:
    """Estrae città esplicitamente introdotte da 'partenza/partiamo da'."""
    match = re.search(
        r"\b(?:con\s+)?(?:partenza|partendo|partiamo|partire)\s+da\s+([^.!?;\n]+)",
        text,
        re.IGNORECASE,
    )
    if not match:
        return []

    raw = match.group(1).strip()
    raw = re.split(
        r",\s*(?=(?:cerco|voglio|budget|destinazione|meta|durata|periodo)\b)",
        raw,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    raw = re.split(
        rf"\s+(?:a|in)\s+(?:(?:inizio|met[aà]|fine)\s+)?(?:{_MONTH_PATTERN})\b",
        raw,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    return _clean_list(
        re.split(r"\s+(?:o|oppure)\s+|/|,", raw, flags=re.IGNORECASE)
    )


def _clean_list(values: Optional[List[str]]) -> List[str]:
    if not values:
        return []
    return list(dict.fromkeys(str(value).strip() for value in values if str(value).strip()))


_STARS = r"(?:\*|\b(?:stelle|star)\b)"


def _extract_hotel_class(text: str) -> Optional[str]:
    """Estrae vincoli di classe/stelle hotel (es. 'minimo 3 stelle' -> '3,4,5')."""
    if re.search(
        r"\b(?:qualsiasi\s+classe|qualsiasi\s+hotel|senza\s+preferenze\s+sulle\s+stelle)\b",
        text,
        re.IGNORECASE,
    ):
        return ""

    min_match = re.search(
        rf"\b(?:min(?:imo)?|almeno|a\s+partire\s+da|da)\s+([2-5])\s*{_STARS}"
        r"|\b([2-5])\s*\+\s*(?:\*|\b(?:stelle|star)\b)?"
        rf"|\b([2-5])\s*{_STARS}\s*(?:o\s+pi[uù]|in\s+su)\b",
        text,
        re.IGNORECASE,
    )
    if min_match:
        star = int(min_match.group(1) or min_match.group(2) or min_match.group(3))
        return ",".join(str(s) for s in range(star, 6))

    range_match = re.search(
        rf"\b([2-5])\s*(?:o|-|e)\s*([2-5])\s*{_STARS}",
        text,
        re.IGNORECASE,
    )
    if range_match:
        s1, s2 = sorted([int(range_match.group(1)), int(range_match.group(2))])
        return ",".join(str(s) for s in range(s1, s2 + 1))

    exact_match = re.search(
        rf"(?:\bhotel\s+(?:a\s+)?)?([2-5])\s*{_STARS}",
        text,
        re.IGNORECASE,
    )
    if exact_match:
        return exact_match.group(1)

    return None


def _is_placeholder_destination(value: Optional[str]) -> bool:
    if not value:
        return False
    normalized = value.strip().casefold()
    return any(normalized == item or normalized.startswith(f"{item} ") for item in _PLACEHOLDER_DESTINATIONS)


def _destination_key(value: Any) -> str:
    normalized = unicodedata.normalize("NFKD", str(value or "").strip().casefold())
    return "".join(char for char in normalized if not unicodedata.combining(char))


def extract_basic_trip_constraints(text: str, state: Dict[str, Any]) -> Dict[str, Any]:
    """Estrae soltanto vincoli non ambigui, senza affidarsi al modello."""
    trip = _migrate_trip(state.get("trip", {}))
    updates: Dict[str, Any] = {}

    origins = _extract_origins(text)
    if origins:
        trip["origins"] = origins
        updates["origins"] = origins

    duration_match = re.search(r"\b(\d{1,2})\s*(?:giorn[io]|gg)\b", text, re.IGNORECASE)
    if duration_match:
        duration = max(1, min(int(duration_match.group(1)), 60))
        trip["duration_days"] = duration
        updates["duration_days"] = duration

    period_match = re.search(
        rf"\b(?:(inizio|met[aà]|fine)\s+)?({_MONTH_PATTERN})(?:\s+(20\d{{2}}))?\b",
        text,
        re.IGNORECASE,
    )
    if period_match:
        period = " ".join(part for part in period_match.groups() if part).lower()
        trip["start_date"] = period
        updates["start_date"] = period

    travelers_patterns = (
        r"\b(?:saremo|siamo|viaggiamo)\s+in\s+(\d{1,2})\b",
        r"\b(\d{1,2})\s+(?:persone|viaggiatori|adulti)\b",
    )
    for pattern in travelers_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            travelers = max(1, min(int(match.group(1)), 30))
            trip["travelers_count"] = travelers
            updates["travelers_count"] = travelers
            break

    budget_patterns = (
        r"\bbudget\s+(?:di\s+)?(?:circa\s+)?(\d+(?:[.,]\d+)?)\s*(?:€|euro)",
        r"\b(\d+(?:[.,]\d+)?)\s*(?:€|euro)\s+(?:a|per)\s+persona\b",
    )
    for pattern in budget_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            budget = float(match.group(1).replace(",", "."))
            trip["budget_per_person_eur"] = budget
            updates["budget_per_person_eur"] = budget
            break

    hotel_class = _extract_hotel_class(text)
    if hotel_class is not None:
        hotel_class_val = hotel_class if hotel_class else None
        trip["hotel_class"] = hotel_class_val
        updates["hotel_class"] = hotel_class_val

    if trip.get("destination"):
        trip["status"] = "LOGISTICS_PLANNING"
    elif state.get("destination_advice"):
        trip["status"] = "DESTINATION_CHOICE"
    else:
        trip["status"] = "DISCOVERY"
    state["trip"] = trip
    return updates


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
    if _is_placeholder_destination(trip.get("destination")):
        trip["destination"] = None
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
    """Salva i vincoli espliciti dell'utente; non usare destinazioni segnaposto.

    Args:
        origins: Tutte le città di partenza indicate.
        destination: Meta scelta, solo se reale e confermata.
        start_date: Data, mese o periodo testuale indicato dall'utente.
        duration_days: Durata in giorni.
        budget_per_person_eur: Budget massimo per singolo viaggiatore.
        travelers_count: Numero di viaggiatori.
        interests: Preferenze e stile del viaggio.
        hotel_class: Classe o filtro stelle dell'hotel (es. '3,4,5' o '3').
    """
    if tool_context is None:
        return {"ok": False, "error": "ToolContext non disponibile"}

    trip = get_trip_state(tool_context)
    updated: Dict[str, Any] = {}

    if origins is not None:
        clean_origins = _clean_list(origins)
        trip["origins"] = clean_origins
        updated["origins"] = clean_origins
    if destination is not None and not _is_placeholder_destination(destination):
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


def view_trip_summary(tool_context: Optional[ToolContext] = None) -> Dict[str, Any]:
    """Restituisce il profilo viaggio corrente."""
    if tool_context is None:
        return {"ok": False, "error": "ToolContext non disponibile"}
    return {"ok": True, "trip": get_trip_state(tool_context)}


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
            snapshot[key] = value

    if snapshot.get("itinerary_plan"):
        snapshot["trip"]["status"] = "COMPLETED"
    elif snapshot.get("report_ready"):
        snapshot["trip"]["status"] = "READY_FOR_REPORT"
    elif snapshot.get("destination_advice") and not snapshot["trip"].get("destination"):
        snapshot["trip"]["status"] = "DESTINATION_CHOICE"

    serialized = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"), default=str)
    if len(serialized) > 6000:
        itinerary = snapshot.get("itinerary_plan")
        if itinerary:
            snapshot["itinerary_plan"] = {
                "destination": itinerary.get("destination") if isinstance(itinerary, dict) else None,
                "note": "Piano completo omesso dal prompt per contenere i token.",
            }
        serialized = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"), default=str)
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
