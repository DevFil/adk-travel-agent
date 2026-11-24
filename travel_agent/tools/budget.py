"""Tool di calcolo matematico deterministico del budget per il viaggio."""

from typing import Any, Dict


def calculate_trip_budget(
    budget_per_person_eur: float,
    duration_days: int,
    travelers_count: int = 1,
    transport_cost_per_person_eur: float = 0,
    hotel_per_night_eur: float = 0,
    daily_food_per_person_eur: float = 35,
    activities_per_person_eur: float = 0,
) -> Dict[str, Any]:
    """Verifica un budget per persona; il costo hotel è per camera, le altre voci per persona.

    Chiamalo dopo aver ricevuto i risultati di `search_flights` e `search_hotels`, non
    insieme a loro: passa il prezzo del volo a persona e quello dell'hotel a notte.
    """
    travelers = max(1, travelers_count)
    days = max(1, duration_days)
    nights = max(1, days - 1)

    # clcolo voci di spesa
    total_transport = round(transport_cost_per_person_eur * travelers, 2)
    total_hotel = round(hotel_per_night_eur * nights, 2)
    total_food = round(daily_food_per_person_eur * days * travelers, 2)
    total_activities = round(activities_per_person_eur * travelers, 2)

    total_estimated = round(total_transport + total_hotel + total_food + total_activities, 2)
    cost_per_person = round(total_estimated / travelers, 2)
    budget_total = round(budget_per_person_eur * travelers, 2)
    balance_total = round(budget_total - total_estimated, 2)
    balance_per_person = round(budget_per_person_eur - cost_per_person, 2)
    is_within_budget = balance_total >= 0

    # Chiamato insieme alle ricerche, il modello non ha ancora i prezzi e passa 0: il
    # verdetto coprirebbe solo cibo e attività e il LLM lo riportava come "nel budget".
    missing = [
        name
        for name, value in (("volo", transport_cost_per_person_eur), ("hotel", hotel_per_night_eur))
        if not value
    ]
    if missing:
        status = "INCOMPLETE"
    elif balance_per_person > 50:
        status = "UNDER_BUDGET"
    elif balance_per_person >= 0:
        status = "BALANCED"
    else:
        status = "OVER_BUDGET"

    result = {
        "ok": True,
        "budget_total_eur": budget_total,
        "total_estimated_eur": total_estimated,
        "cost_per_person_eur": cost_per_person,
        "balance_per_person_eur": balance_per_person,
        "is_within_budget": is_within_budget,
        "status": status,
        "breakdown": {
            "transport_total_eur": total_transport,
            "hotel_total_eur": total_hotel,
            "hotel_nights": nights,
            "food_total_eur": total_food,
            "activities_total_eur": total_activities,
        },
    }
    if missing:
        result["is_within_budget"] = None
        result["balance_per_person_eur"] = None
        result["missing_costs"] = missing
        result["note"] = (
            f"Mancano i costi di {' e '.join(missing)}: il totale non è un verdetto sul budget. "
            "Richiama il tool con i prezzi trovati, oppure elenca questi costi come esclusi."
        )
    return result
