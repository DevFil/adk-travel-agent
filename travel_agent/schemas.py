"""Schemi portabili e validazione locale degli agenti specialistici."""

import json
from typing import Any, Dict, List, Literal, Optional

import json_repair
from google.genai import types
from pydantic import BaseModel, Field


class DestinationAdvisorInput(BaseModel):
    origins: List[str] = Field(default_factory=list)
    period: str
    duration_days: int
    budget_per_person_eur: Optional[float] = None
    travelers_count: int = 1
    interests: List[str] = Field(default_factory=list)


class DestinationOption(BaseModel):
    city: str
    country: str
    iata: Optional[str] = None
    why: str
    climate: str
    flight: str
    flight_quote: Optional[Dict[str, Any]] = None
    budget_fit: str


class DestinationAdvice(BaseModel):
    options: List[DestinationOption] = Field(min_length=2, max_length=3)
    recommended_city: str
    recommendation_reason: str
    selection_basis: Literal["climate_only", "climate_and_flight_price"] = "climate_only"
    search_criteria: Dict[str, Any] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)


class ItineraryPlannerInput(BaseModel):
    destination: str
    period: Optional[str] = None
    duration_days: int
    interests: List[str] = Field(default_factory=list)
    budget_per_person_eur: Optional[float] = None
    travelers_count: int = 1
    requested_changes: Optional[str] = None


class ItineraryDay(BaseModel):
    day: int
    label: str
    morning: str
    afternoon: str
    evening: str
    practical_note: Optional[str] = None


class ItineraryPlan(BaseModel):
    destination: str
    days: List[ItineraryDay]
    activity_cost_eur_per_person: Optional[float] = None
    meals_eur_per_person_per_day: Optional[float] = None
    notes: List[str] = Field(default_factory=list)


def make_json_output_normalizer(schema: type[BaseModel]):
    """Valida JSON localmente senza usare response_format del provider."""

    def normalize(callback_context, llm_response):
        del callback_context
        content = llm_response.content
        if not content or llm_response.partial:
            return None
        if any(part.function_call for part in content.parts or []):
            return None
        raw = "".join(part.text or "" for part in content.parts or []).strip()
        if not raw:
            return None
        try:
            data = json_repair.loads(raw)
            validated = schema.model_validate(data)
        except Exception:
            return None

        normalized = json.dumps(
            validated.model_dump(mode="json"),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return llm_response.model_copy(
            update={"content": types.Content(role=content.role or "model", parts=[types.Part(text=normalized)])},
            deep=True,
        )

    return normalize
