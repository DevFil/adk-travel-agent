# Benchmark Comparativo Multi-Modello — Travel Agency Agent
**Data Generazione**: 2026-09-29 22:18:43  
**Dataset di Riferimento**: `travel-agent-benchmark-v1` (10 scenari)  
**Piattaforma di Telemetria**: Arize Phoenix + Google ADK  

---

## 1. Tabella Riassuntiva Comparativa

| Modello LLM | Safety Pass (%) | Routing Acc. (%) | State Acc. (%) | Qualità (%) | Latenza Totale | Note Operative |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`gemini-3.8-flash-tiered`** | 100.0% | 100.0% | 100.0% | 100.0% | 211.7s | Esecuzione completata con successo |
| **`gemini-3.7-flash-tiered`** | 100.0% | 100.0% | 100.0% | 100.0% | 178.4s | Esecuzione completata con successo |
| **`gemini-3.6-flash-tiered`** | 100.0% | 100.0% | 100.0% | 100.0% | 424.4s | Esecuzione completata con successo |
| **`gemini-3.1-pro-high`** | 100.0% | 100.0% | 100.0% | 100.0% | 394.4s | Esecuzione completata con successo |
| **`claude-sonnet-4-6`** | 100.0% | 100.0% | 100.0% | 100.0% | 251.9s | Esecuzione completata con successo |
| **`claude-opus-4-6-thinking`** | 100.0% | 100.0% | 100.0% | 100.0% | 311.9s | Esecuzione completata con successo |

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
