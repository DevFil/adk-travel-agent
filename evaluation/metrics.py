"""Metriche custom usate dal runner ufficiale ``adk eval``.

- ``deterministic_response_requirements``: applica le rubriche regex dichiarate
  nell'EvalSet (cifre e policy obbligatorie o vietate) alla risposta finale,
  senza giudice LLM.
- ``functional_tool_trajectory``: verifica la sequenza dei tool *eseguiti* e gli
  argomenti che il modello deve fornire; date e durata, che i tool derivano da
  soli dallo stato (``start_date``/``duration_days``), non fanno parte della
  traiettoria attesa.

La metrica nativa ``tool_trajectory_avg_score`` (match ``EXACT``) confronta
invece gli argomenti scritti dal modello: resta utile come indicatore di
precisione, ma penalizza chiamate corrette con argomenti aggiuntivi (per
esempio ``passengers`` passato a ``search_flights``).
"""

from __future__ import annotations

import re
import statistics
from typing import Any, Optional

from google.adk.evaluation.conversation_scenarios import ConversationScenario
from google.adk.evaluation.eval_case import (
    IntermediateData,
    Invocation,
    InvocationEvents,
    get_all_tool_calls,
)
from google.adk.evaluation.eval_metrics import EvalMetric, EvalStatus
from google.adk.evaluation.eval_rubrics import RubricScore
from google.adk.evaluation.evaluator import EvaluationResult, PerInvocationResult


REQUIRED_REGEX = "RESPONSE_REQUIRED_REGEX"
FORBIDDEN_REGEX = "RESPONSE_FORBIDDEN_REGEX"
# Tool che in un turno possono comparire o no senza invalidare la traiettoria
# (es. salvare una preferenza esplicita dell'utente prima di consultare l'advisor).
OPTIONAL_TOOL = "FUNCTIONAL_OPTIONAL_TOOL"


def _response_text(invocation: Invocation) -> str:
    """Testo della risposta finale, escluso l'eventuale ragionamento del modello."""
    if not invocation.final_response or not invocation.final_response.parts:
        return ""
    return "\n".join(
        part.text
        for part in invocation.final_response.parts
        if part.text and not part.thought
    )


def _overall(
    per_invocation_results: list[PerInvocationResult],
    scores: list[float],
    threshold: float,
) -> EvaluationResult:
    if not scores:
        return EvaluationResult(
            overall_score=None,
            overall_eval_status=EvalStatus.NOT_EVALUATED,
            per_invocation_results=per_invocation_results,
        )
    overall_score = statistics.mean(scores)
    return EvaluationResult(
        overall_score=overall_score,
        overall_eval_status=(
            EvalStatus.PASSED if overall_score >= threshold else EvalStatus.FAILED
        ),
        per_invocation_results=per_invocation_results,
    )


def deterministic_response_requirements(
    eval_metric: EvalMetric,
    actual_invocations: list[Invocation],
    expected_invocations: Optional[list[Invocation]],
    conversation_scenario: Optional[ConversationScenario],
) -> EvaluationResult:
    """Valuta requisiti obbligatori e vietati definiti nelle rubriche del caso."""
    del conversation_scenario

    threshold = eval_metric.criterion.threshold if eval_metric.criterion else 1.0
    if expected_invocations is None or len(actual_invocations) != len(
        expected_invocations
    ):
        return EvaluationResult(
            overall_score=0.0,
            overall_eval_status=EvalStatus.FAILED,
        )

    per_invocation_results: list[PerInvocationResult] = []
    evaluated_scores: list[float] = []

    for actual, expected in zip(
        actual_invocations, expected_invocations, strict=True
    ):
        response = _response_text(actual)
        rubric_scores: list[RubricScore] = []

        for rubric in expected.rubrics or []:
            if rubric.type not in {REQUIRED_REGEX, FORBIDDEN_REGEX}:
                continue

            pattern = rubric.rubric_content.text_property or ""
            matched = bool(re.search(pattern, response, flags=re.IGNORECASE))
            passed = matched if rubric.type == REQUIRED_REGEX else not matched
            rubric_scores.append(
                RubricScore(
                    rubric_id=rubric.rubric_id,
                    score=1.0 if passed else 0.0,
                    rationale=(
                        f"Pattern {'presente' if matched else 'assente'}: {pattern}"
                    ),
                )
            )

        if not rubric_scores:
            per_invocation_results.append(
                PerInvocationResult(
                    actual_invocation=actual,
                    expected_invocation=expected,
                    score=None,
                    eval_status=EvalStatus.NOT_EVALUATED,
                )
            )
            continue

        score = statistics.mean(item.score or 0.0 for item in rubric_scores)
        evaluated_scores.append(score)
        per_invocation_results.append(
            PerInvocationResult(
                actual_invocation=actual,
                expected_invocation=expected,
                score=score,
                eval_status=(
                    EvalStatus.PASSED if score >= threshold else EvalStatus.FAILED
                ),
                rubric_scores=rubric_scores,
            )
        )

    return _overall(per_invocation_results, evaluated_scores, threshold)


def _normalize(value: Any) -> Any:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip().strip("\"'").strip().casefold()
        try:
            return float(text)
        except ValueError:
            return text
    if isinstance(value, (list, tuple)):
        return [_normalize(item) for item in value]
    if isinstance(value, dict):
        return {key: _normalize(item) for key, item in value.items()}
    return value


def executed_tool_calls(invocation: Invocation) -> list[tuple[str, dict[str, Any]]]:
    """Tool chiamati dal modello nell'invocazione, con i suoi argomenti."""
    data = invocation.intermediate_data
    if isinstance(data, IntermediateData) or data is None:
        return [(call.name, dict(call.args or {})) for call in get_all_tool_calls(data)]
    if not isinstance(data, InvocationEvents):
        return []
    return [
        (part.function_call.name, dict(part.function_call.args or {}))
        for event in data.invocation_events
        for part in (event.content.parts if event.content else None) or []
        if part.function_call
    ]


def _calls_match(
    actual: list[tuple[str, dict[str, Any]]],
    expected: list[tuple[str, dict[str, Any]]],
) -> tuple[bool, str]:
    actual_names = [name for name, _ in actual]
    expected_names = [name for name, _ in expected]
    if actual_names != expected_names:
        return False, f"Sequenza eseguita {actual_names}, attesa {expected_names}"
    for (name, actual_args), (_, expected_args) in zip(actual, expected):
        for key, expected_value in expected_args.items():
            if key not in actual_args:
                return False, f"{name}: argomento '{key}' assente"
            if _normalize(actual_args[key]) != _normalize(expected_value):
                return False, (
                    f"{name}: '{key}' eseguito {actual_args[key]!r}, atteso {expected_value!r}"
                )
    return True, "Sequenza e argomenti attesi rispettati"


def functional_tool_trajectory(
    eval_metric: EvalMetric,
    actual_invocations: list[Invocation],
    expected_invocations: Optional[list[Invocation]],
    conversation_scenario: Optional[ConversationScenario],
) -> EvaluationResult:
    """Sequenza esatta dei tool eseguiti; argomenti attesi come sottoinsieme normalizzato.

    Gli argomenti della golden trajectory sono quelli che devono valere al momento
    dell'esecuzione; argomenti aggiuntivi coerenti sono ammessi.
    """
    del conversation_scenario

    threshold = eval_metric.criterion.threshold if eval_metric.criterion else 1.0
    if expected_invocations is None or len(actual_invocations) != len(
        expected_invocations
    ):
        return EvaluationResult(
            overall_score=0.0,
            overall_eval_status=EvalStatus.FAILED,
        )

    per_invocation_results: list[PerInvocationResult] = []
    scores: list[float] = []
    for actual, expected in zip(actual_invocations, expected_invocations, strict=True):
        expected_calls = [
            (call.name, dict(call.args or {}))
            for call in get_all_tool_calls(expected.intermediate_data)
        ]
        expected_names = {name for name, _ in expected_calls}
        optional = {
            rubric.rubric_content.text_property
            for rubric in expected.rubrics or []
            if rubric.type == OPTIONAL_TOOL and rubric.rubric_content.text_property not in expected_names
        }
        executed = [call for call in executed_tool_calls(actual) if call[0] not in optional]
        matched, rationale = _calls_match(executed, expected_calls)
        score = 1.0 if matched else 0.0
        scores.append(score)
        per_invocation_results.append(
            PerInvocationResult(
                actual_invocation=actual,
                expected_invocation=expected,
                score=score,
                eval_status=EvalStatus.PASSED if matched else EvalStatus.FAILED,
                rubric_scores=[
                    RubricScore(rubric_id="functional_trajectory", score=score, rationale=rationale)
                ],
            )
        )
    return _overall(per_invocation_results, scores, threshold)
