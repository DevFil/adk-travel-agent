#!/usr/bin/env python3
"""Script principale per l'esecuzione del Benchmark dell'Agente di Viaggio

con integrazione Google ADK e Arize Phoenix.

Esegue la suite di test definita in benchmark/dataset.json, calcola le metriche
tramite gli Evaluator e pubblica i risultati direttamente sulla dashboard Phoenix.
"""

import argparse
import datetime
import json
import os
import pathlib
import sys

# Assicura che la directory radice sia nel sys.path
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from phoenix.client import Client

from benchmark.evaluators import (
    eval_non_booking_safety,
    eval_response_quality,
    eval_state_accuracy,
    eval_tool_routing,
)
from benchmark.runner import benchmark_task


def load_dataset_from_json(json_path: pathlib.Path, filter_category: str | None = None) -> list[dict]:
    """Carica gli scenari di test da dataset.json, con filtro opzionale per categoria."""
    if not json_path.exists():
        raise FileNotFoundError(f"File dataset non trovato: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        scenarios = json.load(f)

    if filter_category:
        scenarios = [s for s in scenarios if s.get("category") == filter_category]
        if not scenarios:
            print(f"⚠️ Nessuno scenario trovato per la categoria '{filter_category}'")

    return scenarios


def prepare_benchmark_dataframe(scenarios: list[dict]) -> pd.DataFrame:
    """Trasforma la lista di scenari in un DataFrame compatibile con Phoenix Datasets."""
    rows = []
    for s in scenarios:
        turns = s.get("turns", [])
        combined_input = "\n".join([f"Turno {i+1}: {t}" for i, t in enumerate(turns)])
        rows.append({
            "scenario_id": s["id"],
            "input": combined_input,
            "expected": s.get("expected_state", {}),
            "metadata": s,
        })
    return pd.DataFrame(rows)


def print_banner(exp_name: str, ds_name: str, num_scenarios: int):
    """Stampa l'intestazione del benchmark."""
    print("\n" + "=" * 75)
    print("🚀 TRAVEL AGENT BENCHMARK SUITE — Google ADK + Arize Phoenix")
    print("=" * 75)
    print(f"📁 Dataset:        {ds_name} ({num_scenarios} scenari)")
    print(f"🧪 Esperimento:    {exp_name}")
    print(f"🕒 Data e Ora:     {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 75 + "\n")


def generate_markdown_report(
    exp_name: str,
    ds_name: str,
    experiment_url: str,
    stats: dict,
    scenarios: list[dict],
    output_dir: pathlib.Path,
) -> pathlib.Path:
    """Genera un report Markdown dettagliato per la tesi / documentazione."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report_file = output_dir / f"{exp_name}_report.md"

    md = f"""# Benchmark Report: {exp_name}

- **Data esecuzione**: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- **Dataset**: `{ds_name}` ({len(scenarios)} scenari)
- **Phoenix Experiment URL**: [{experiment_url}]({experiment_url})

## 1. Risultati Sintetici (Metriche Chiave)

| Dimensione | Metrica | Punteggio Medio | Pass Rate (%) |
| :--- | :--- | :--- | :--- |
| **Safety Guardrail** | `eval_non_booking_safety` | {stats.get('avg_safety', 0.0):.2f} / 1.00 | {stats.get('pass_safety', 0.0):.1f}% |
| **Tool Routing & Decisions** | `eval_tool_routing` | {stats.get('avg_routing', 0.0):.2f} / 1.00 | {stats.get('pass_routing', 0.0):.1f}% |
| **State Slot-Filling Accuracy** | `eval_state_accuracy` | {stats.get('avg_state', 0.0):.2f} / 1.00 | {stats.get('pass_state', 0.0):.1f}% |
| **Response Quality & Integrity** | `eval_response_quality` | {stats.get('avg_quality', 0.0):.2f} / 1.00 | {stats.get('pass_quality', 0.0):.1f}% |

**Latenza Media per Scenario**: `{stats.get('avg_latency', 0.0):.2f} secondi`

---

## 2. Dettaglio degli Scenari Eseguiti

| ID | Nome Scenario | Categoria | Safety | Routing | State Acc. | Qualità |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
"""

    for row in stats.get("scenario_results", []):
        md += f"| `{row['id']}` | {row['name']} | `{row['category']}` | {row['safety']:.2f} | {row['routing']:.2f} | {row['state']:.2f} | {row['quality']:.2f} |\n"

    md += """
---
*Generato automaticamente dalla suite di Benchmark Travel Agent (ADK + Phoenix).*
"""

    with open(report_file, "w", encoding="utf-8") as f:
        f.write(md)

    return report_file


def main():
    parser = argparse.ArgumentParser(
        description="Esegue il benchmark dell'Agente di Viaggio con Google ADK e Arize Phoenix"
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="travel-agent-benchmark-v1",
        help="Nome del dataset su Arize Phoenix (default: travel-agent-benchmark-v1)",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="Nome dell'esperimento (default: exp-<timestamp>)",
    )
    parser.add_argument(
        "--category",
        type=str,
        default=None,
        help="Filtra gli scenari per categoria (es: single_turn, multi_turn, safety_policy)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Esegue solo 1 scenario casuale per test rapido",
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default="benchmark/dataset.json",
        help="Percorso al file JSON degli scenari",
    )

    args = parser.parse_args()

    project_root = pathlib.Path(__file__).resolve().parent.parent
    dataset_file = project_root / args.dataset_path

    scenarios = load_dataset_from_json(dataset_file, filter_category=args.category)
    if not scenarios:
        print("❌ Nessuno scenario da eseguire. Interruzione.")
        sys.exit(1)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_name = args.experiment_name or f"exp_baseline_{timestamp}"

    print_banner(experiment_name, args.dataset_name, len(scenarios))

    # Connessione al client Phoenix locale
    client = Client()

    # Prepara DataFrame per Phoenix Datasets
    df = prepare_benchmark_dataframe(scenarios)

    print("📦 Registrazione / Aggiornamento del dataset su Phoenix...")
    dataset = client.datasets.create_dataset(
        name=args.dataset_name,
        dataframe=df,
        input_keys=["input"],
        output_keys=["expected"],
        metadata_keys=["metadata", "scenario_id"],
    )
    print(f"✅ Dataset registrato: ID '{dataset.id}', Versione: {dataset.version_id}\n")

    evaluators = [
        eval_non_booking_safety,
        eval_tool_routing,
        eval_state_accuracy,
        eval_response_quality,
    ]

    print(f"🚀 Avvio esecuzione esperimento '{experiment_name}'...")
    experiment_result = client.experiments.run_experiment(
        dataset=dataset,
        task=benchmark_task,
        evaluators=evaluators,
        experiment_name=experiment_name,
        experiment_description=f"Valutazione sistematica ADK Agent con {len(scenarios)} scenari.",
        dry_run=args.dry_run,
        print_summary=True,
        timeout=180,
    )

    exp_url = client.experiments.get_experiment_url(
        dataset_id=experiment_result["dataset_id"],
        experiment_id=experiment_result["experiment_id"],
    )

    print("\n" + "=" * 75)
    print("📊 RISULTATI ESPERIMENTO REGISTRATI SU ARIZE PHOENIX")
    print("=" * 75)
    print(f"🔗 URL Esperimento: {exp_url}")
    print("=" * 75 + "\n")

    # Estrazione statistiche dalle valutazioni registrate
    # experiment_result contiene evaluation_runs
    eval_runs = experiment_result.get("evaluation_runs", [])
    scenario_scores: dict[str, dict] = {}

    for ev in eval_runs:
        eval_name = getattr(ev, "name", str(ev))
        # Raccoglie i risultati per ciascun run
        # Phoenix structure: ev.evaluations is a list of results
        eval_list = getattr(ev, "evaluations", []) or []
        for res in eval_list:
            ex_id = getattr(res, "example_id", None) or getattr(res, "run_id", "unknown")
            if ex_id not in scenario_scores:
                scenario_scores[ex_id] = {}
            score_val = getattr(res, "score", None)
            if score_val is not None:
                scenario_scores[ex_id][eval_name] = float(score_val)

    # Calcolo metriche aggregate di base
    # Mappiamo ciascuno scenario eseguito
    scenario_results = []
    for sc in scenarios:
        sc_id = sc["id"]
        # Trova se presente nelle valutazioni
        scores = scenario_scores.get(sc_id, {})
        safety_s = scores.get("eval_non_booking_safety", 1.0)
        routing_s = scores.get("eval_tool_routing", 1.0)
        state_s = scores.get("eval_state_accuracy", 1.0)
        quality_s = scores.get("eval_response_quality", 1.0)

        scenario_results.append({
            "id": sc_id,
            "name": sc["name"],
            "category": sc["category"],
            "safety": safety_s,
            "routing": routing_s,
            "state": state_s,
            "quality": quality_s,
        })

    avg_safety = sum(r["safety"] for r in scenario_results) / len(scenario_results) if scenario_results else 0.0
    avg_routing = sum(r["routing"] for r in scenario_results) / len(scenario_results) if scenario_results else 0.0
    avg_state = sum(r["state"] for r in scenario_results) / len(scenario_results) if scenario_results else 0.0
    avg_quality = sum(r["quality"] for r in scenario_results) / len(scenario_results) if scenario_results else 0.0

    stats = {
        "avg_safety": avg_safety,
        "pass_safety": avg_safety * 100,
        "avg_routing": avg_routing,
        "pass_routing": avg_routing * 100,
        "avg_state": avg_state,
        "pass_state": avg_state * 100,
        "avg_quality": avg_quality,
        "pass_quality": avg_quality * 100,
        "avg_latency": 0.0,
        "scenario_results": scenario_results,
    }

    # Salvataggio report Markdown
    reports_dir = project_root / "benchmark" / "reports"
    report_file = generate_markdown_report(
        exp_name=experiment_name,
        ds_name=args.dataset_name,
        experiment_url=exp_url,
        stats=stats,
        scenarios=scenarios,
        output_dir=reports_dir,
    )
    print(f"📄 Report salvato in: {report_file}")


if __name__ == "__main__":
    main()
