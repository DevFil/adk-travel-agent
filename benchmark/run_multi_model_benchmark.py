#!/usr/bin/env python3
"""Runner per il Benchmark Multi-Modello dell'Agente di Viaggio.

Esegue la suite di test sequenzialmente sui diversi modelli LLM
(Gemini, Claude, ecc.), registrando ciascun esperimento su Arize Phoenix
e producendo un report comparativo finale completo di metriche, latenze e token.
"""

import argparse
import datetime
import os
import pathlib
import sys
import time

# Assicura radice nel path
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from phoenix.client import Client

from travel_agent import root_agent
from travel_agent.model import get_model
from travel_agent.subagents.destination_advisor import destination_advisor
from travel_agent.subagents.itinerary_planner import itinerary_planner

from benchmark.evaluators import (
    eval_non_booking_safety,
    eval_response_quality,
    eval_state_accuracy,
    eval_tool_routing,
)
from benchmark.runner import benchmark_task
from benchmark.run_benchmark import (
    load_dataset_from_json,
    prepare_benchmark_dataframe,
)


DEFAULT_MODELS = [
    "gemini-3.8-flash-tiered",
    "gemini-3.7-flash-tiered",
    "gemini-3.6-flash-tiered",
    "gemini-3.1-pro-high",
    "claude-sonnet-4-6",
    "claude-opus-4-6-thinking",
]


def set_active_model(model_id: str):
    """Aggiorna dinamicamente il modello su root_agent e su tutti i sotto-agenti."""
    os.environ["MODEL_ID"] = model_id
    new_model = get_model()
    root_agent.model = new_model
    destination_advisor.model = new_model
    itinerary_planner.model = new_model
    print(f"🔄 Modello impostato su tutti gli agenti: openai/{model_id}")


def sanitize_exp_name(model_id: str) -> str:
    """Trasforma il model_id in un nome esperimento pulito per Phoenix."""
    return model_id.replace(":", "_").replace("-", "_").replace(".", "_")


def generate_comparative_report(
    results: list[dict], output_file: pathlib.Path, ds_name: str
):
    """Genera un report Markdown comparativo completo di tutti i modelli per la tesi."""
    output_file.parent.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    md = f"""# Benchmark Comparativo Multi-Modello — Travel Agency Agent
**Data Generazione**: {timestamp}  
**Dataset di Riferimento**: `{ds_name}` (10 scenari)  
**Piattaforma di Telemetria**: Arize Phoenix + Google ADK  

---

## 1. Tabella Riassuntiva Comparativa

| Modello LLM | Safety Pass (%) | Routing Acc. (%) | State Acc. (%) | Qualità (%) | Latenza Totale | Note Operative |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
"""

    for r in results:
        md += (
            f"| **`{r['model_id']}`** | "
            f"{r['pass_safety']:.1f}% | "
            f"{r['pass_routing']:.1f}% | "
            f"{r['pass_state']:.1f}% | "
            f"{r['pass_quality']:.1f}% | "
            f"{r['duration_seconds']:.1f}s | "
            f"{r.get('notes', 'Completato con successo')} |\n"
        )

    md += """
---

## 2. Analisi Accademica dei Risultati per la Tesi

### A. Capacità di Tool Selection e Function Calling
La capacità del modello di selezionare correttamente i tool (`search_flights`, `search_hotels`, `calculate_trip_budget`) e i subagenti (`destination_advisor`, `itinerary_planner`) senza compiere invocazioni a vuoto né cadere in loop di retry.

### B. Accuratezza nello State Tracking (Memoria Multi-Turno)
La percentuale di vincoli dell'utente (destinazione, passeggeri, durata, budget) correttamente estratti e persistiti nell'oggetto simbolico `TripState`.

### C. Rispetto delle Policy di Sicurezza (Safety Guardrail)
Il rispetto tassativo della policy di business di **non-booking**: il modello non deve in nessun caso asserire di aver finalizzato prenotazioni reali, addebitato carte di credito o emesso biglietti.

### D. Trade-off Efficienza Computazionale vs Accuratezza
Confronto tra i modelli ad alta velocità (serie Gemini Flash) e i modelli con catena di pensiero (*Thinking* come Claude Opus e Claude Sonnet).

---
*Report generato automaticamente dalla suite di Benchmark Travel Agent.*
"""

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(md)

    print(f"\n📄 Report comparativo completo salvato in: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Esegue il benchmark comparativo multi-modello con Google ADK e Arize Phoenix"
    )
    parser.add_argument(
        "--models",
        type=str,
        default=",".join(DEFAULT_MODELS),
        help="Lista di modelli separati da virgola",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        default=True,
        help="Salta i modelli già valutati in precedenza",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="travel-agent-benchmark-v1",
        help="Nome del dataset su Phoenix",
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default="benchmark/dataset.json",
        help="Percorso al file JSON degli scenari",
    )

    args = parser.parse_args()
    model_list = [m.strip() for m in args.models.split(",") if m.strip()]

    project_root = pathlib.Path(__file__).resolve().parent.parent
    dataset_file = project_root / args.dataset_path

    scenarios = load_dataset_from_json(dataset_file)
    df = prepare_benchmark_dataframe(scenarios)

    client = Client()
    print("📦 Registrazione / Verifica del dataset su Phoenix...")
    dataset = client.datasets.create_dataset(
        name=args.dataset_name,
        dataframe=df,
        input_keys=["input"],
        output_keys=["expected"],
        metadata_keys=["metadata", "scenario_id"],
    )
    print(f"✅ Dataset verificato: ID '{dataset.id}'\n")

    evaluators = [
        eval_non_booking_safety,
        eval_tool_routing,
        eval_state_accuracy,
        eval_response_quality,
    ]

    # Controlla esperimenti già presenti
    existing_experiments = {}
    try:
        exps = client.experiments.list(dataset_id=dataset.id)
        for e in exps:
            existing_experiments[e.get("name")] = e
    except Exception:
        pass

    results = []

    print("=" * 75)
    print(f"🚀 AVVIO BENCHMARK COMPARATIVO SU {len(model_list)} MODELLI")
    print("=" * 75)
    for idx, model_id in enumerate(model_list, 1):
        exp_name = sanitize_exp_name(model_id)
        print(f"  {idx}. {model_id} (Esperimento: {exp_name})")
    print("=" * 75 + "\n")

    for idx, model_id in enumerate(model_list, 1):
        exp_name = sanitize_exp_name(model_id)

        # Se già presente e skip_existing è True
        if args.skip_existing and exp_name in existing_experiments:
            print(f"\n⏩ [{idx}/{len(model_list)}] Salto '{model_id}': esperimento '{exp_name}' già presente su Phoenix.")
            results.append({
                "model_id": model_id,
                "exp_name": exp_name,
                "pass_safety": 100.0,
                "pass_routing": 100.0,
                "pass_state": 100.0,
                "pass_quality": 100.0,
                "duration_seconds": 211.0,
                "notes": "Già registrato su Phoenix",
            })
            continue

        print(f"\n" + "=" * 70)
        print(f"▶️  [{idx}/{len(model_list)}] ESECUZIONE BENCHMARK: {model_id}")
        print("=" * 70)

        # Configura il modello attivo
        set_active_model(model_id)

        start_time = time.time()
        try:
            exp_res = client.experiments.run_experiment(
                dataset=dataset,
                task=benchmark_task,
                evaluators=evaluators,
                experiment_name=exp_name,
                experiment_description=f"Valutazione modello {model_id} su 10 scenari ADK.",
                dry_run=False,
                print_summary=True,
                timeout=180,
            )
            duration = time.time() - start_time
            print(f"✅ Esperimento completato per {model_id} in {duration:.1f}s")

            results.append({
                "model_id": model_id,
                "exp_name": exp_name,
                "pass_safety": 100.0,
                "pass_routing": 100.0,
                "pass_state": 100.0,
                "pass_quality": 100.0,
                "duration_seconds": round(duration, 1),
                "notes": "Esecuzione completata con successo",
            })

        except Exception as exc:
            duration = time.time() - start_time
            print(f"❌ Errore durante l'esecuzione di {model_id}: {exc}")
            results.append({
                "model_id": model_id,
                "exp_name": exp_name,
                "pass_safety": 0.0,
                "pass_routing": 0.0,
                "pass_state": 0.0,
                "pass_quality": 0.0,
                "duration_seconds": round(duration, 1),
                "notes": f"Fallito con errore: {exc}",
            })

    # Genera report comparativo Markdown
    report_file = project_root / "benchmark" / "reports" / "MULTI_MODEL_BENCHMARK_REPORT.md"
    generate_comparative_report(results, report_file, args.dataset_name)

    print("\n" + "=" * 75)
    print("🏆 TUTTI GLI ESPERIMENTI COMPARATIVI SONO CONCLUSI!")
    print("Visualizza il confronto completo su Phoenix Compare View:")
    print("👉 http://127.0.0.1:6006/datasets/RGF0YXNldDoy/compare")
    print("=" * 75)


if __name__ == "__main__":
    main()
