# AI Travel Agency Agent (Google ADK)

Assistente virtuale intelligente per agenzia di viaggi realizzato con **Google Agent Development Kit (ADK)** e modelli linguistici della famiglia **Qwen 3.5**.

---

## Guida di Avvio Rapido (Setup in 4 Passi)

Per eseguire il progetto sulla propria macchina in maniera veloce e senza intoppi, seguire questi passaggi:

### 1. Installare Ollama e scaricare il modello

Seguire la [guida ufficiale per Linux](https://docs.ollama.com/linux) oppure eseguire l'installer ufficiale:

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama --version
```

Scaricare il modello consigliato:
```bash
ollama pull qwen3.5:4b
```
*(Nota: su Linux e macOS l'installer avvia automaticamente il servizio in background sulla porta standard `11434`. Se necessario, può essere avviato manualmente con `ollama serve`).*

---

### 2. Clonare il repository e creare l'ambiente virtuale

```bash
git clone https://github.com/DevFil/adk-travel-agent.git
cd adk-travel-agent

# Creazione ambiente virtuale Python
python3 -m venv .venv
source .venv/bin/activate

# Installazione dipendenze
pip install --upgrade pip
pip install -r requirements-lock.txt
```

> **Nota:** `requirements-lock.txt` contiene le versioni esatte verificate (Python 3.10) ed è il modo consigliato per installare. `requirements.txt` elenca solo le dipendenze dirette con i vincoli minimi: usarlo per aggiornare le versioni e poi rigenerare il lock con `pip freeze`.

> **Nota:** Riattivare sempre l'ambiente nei nuovi terminali con `source .venv/bin/activate`.

---

### 3. Configurare le variabili d'ambiente (`.env`)

Copiare il template di configurazione:
```bash
cp .env.example .env
```

> **Test Immediato Offline (Zero Crediti):** Se si vuole testare subito l'agente senza registrarti ad alcun servizio esterno o configurare chiavi API, è sufficiente decommentare `TRAVEL_AGENT_EVAL_FIXTURES=1` nel file `.env`. L'agente funzionerà interamente in locale con quotazioni e dati realistici precalcolati.

Per utilizzare invece dati in tempo reale dal web, modificare `.env`:

#### A. Provider Dati di Viaggio (Consigliato))
Il progetto è configurato per richiedere **una sola chiave API esterna** tramite [SearchApi.io](https://www.searchapi.io) (registrazione gratuita con 100 ricerche/mese incluse), che alimenta:
- **Voli in tempo reale:** Google Flights API
- **Hotel e alloggi:** Google Hotels API
- **Attrazioni turistiche e ristoranti:** Google Maps API
- **Esplorazione mete:** Google Travel Explore API

```dotenv
SEARCHAPI_KEY=la_tua_chiave_searchapi
```
*(Nota: il meteo e la geolocalizzazione usano Open-Meteo, che è aperto e non richiede alcuna chiave).*

#### B. Modello Linguistico (LLM)
È possibile scegliere se usare **Ollama locale** (predefinito) oppure un **endpoint Cloud compatibile OpenAI**:

* **Opzione 1: Ollama Locale (Predefinito)**
  Nel file `.env`:
  ```dotenv
  OPENAI_API_BASE=http://127.0.0.1:11434/v1
  OPENAI_API_KEY=ollama
  MODEL_ID=qwen3.5:4b
  ```

* **Opzione 2: Endpoint Cloud OpenAI-compatible**
  Nel file `.env`:
  ```dotenv
  OPENAI_API_BASE=https://api.openai.com/v1   # oppure endpoint Alibaba Cloud MaaS / DashScope
  OPENAI_API_KEY=la_tua_api_key
  MODEL_ID=qwen3.5:4b
  ```

---

### 4. Avviare l'Applicazione

Puoi interagire con l'agente attraverso due modalità:

#### Modalità 1: Runner da Terminale (CLI interattivo)
Per una sessione conversazionale rapida direttamente da shell con visualizzazione in tempo reale delle chiamate ai tool e dello stato JSON:
```bash
source .venv/bin/activate
python demo.py
```

#### Modalità 2: Google ADK Web
Per ispezionare il grafo degli agenti, la chat e l'esecuzione step-by-step tramite l'interfaccia web nativa di Google ADK:
```bash
source .venv/bin/activate
adk web --host 127.0.0.1 --port 8000 --allow_origins '*' .
```
Apri il browser su: **<http://127.0.0.1:8000>** e seleziona **`travel_agent`**.

#### Telemetria con Arize Phoenix (opzionale)
Il progetto include solo il client di tracciamento (`arize-phoenix-otel`). Il server Phoenix va avviato a parte, perché il pacchetto `arize-phoenix` ha dipendenze incompatibili con `litellm`:
```bash
docker run -p 6006:6006 arizephoenix/phoenix:latest
```
In alternativa, senza Docker, in un ambiente virtuale separato:
```bash
python3 -m venv ~/.phoenix-venv
~/.phoenix-venv/bin/pip install arize-phoenix
~/.phoenix-venv/bin/phoenix serve
```
Poi impostare `PHOENIX_ENABLE=true` nel `.env` e aprire **<http://127.0.0.1:6006>**.

---

## Benchmark Ufficiale Google ADK

### Benchmark Ufficiale Google ADK Eval
Per eseguire la valutazione automatizzata delle traiettorie con il framework nativo di Google ADK su conversazioni single e multi-turn:
```bash
TRAVEL_AGENT_EVAL_FIXTURES=1 TRAVEL_AGENT_TODAY=2026-10-02 .venv/bin/adk eval \
  travel_agent \
  evaluation/travel_agent.evalset.json \
  --config_file_path evaluation/test_config.json \
  --print_detailed_results
```
Per i dettagli metodologici, consultare [evaluation/README.md](evaluation/README.md) e [evaluation/results/MODEL_COMPARISON_REPORT.md](evaluation/results/MODEL_COMPARISON_REPORT.md).

---

## Architettura dei Tool e Servizi Esterni

Tutte le interazioni esterne sono centralizzate per garantire massima manutenibilità e semplicità di setup:

| Dominio | Provider Integrato | Tool Corrispondente | Descrizione |
| :--- | :--- | :--- | :--- |
| **Voli** | Google Flights (SearchApi) | `search_flights` | Ricerca voli A/R con filtri budget, scali, orari e date flessibili |
| **Hotel** | Google Hotels (SearchApi) | `search_hotels` | Quotazioni per camera e soggiorno, stelle e cancellazione gratuita |
| **POI & Monumenti** | Google Maps (SearchApi) | `search_places` | Luoghi reali cercati con la query scritta dal modello in base agli interessi (tipo Google, rating, coordinate GPS) |
| **Ristoranti** | Google Maps (SearchApi) | `search_places` | Selezione di ristoranti tipici abbinati alle tappe serali dell'itinerario |
| **Mete Popolari** | Google Travel Explore (SearchApi) | `explore_destinations` | Destinazioni raggiungibili con volo più economico nel periodo scelto |
| **Meteo & Clima** | Open-Meteo (Open API) | `get_climate_seasonality` | Previsioni meteo e medie climatiche stagionali (senza API key) |
| **Telemetria** | Arize Phoenix / OTel | `setup_telemetry` | Tracciamento delle chiamate LLM, token e latenze (opzionale) |

---

## Scenari di Test Consigliati per la Valutazione

Per valutare il comportamento dell'assistente, è possibile sottoporre i seguenti prompt (da web o da terminale):

### Scenario 1: Flusso Completo (All-in-One)
> *"Voglio andare a Barcellona per 4 giorni a metà ottobre in 2 persone, partendo da Verona. Abbiamo un budget di circa 500€ a persona e ci piacciono arte, architettura e buon cibo. Trovaci i voli e preparaci un itinerario giorno per giorno."*
* **Comportamento atteso:** Il coordinatore estrae tutti i vincoli con `update_trip_details`, verifica i voli reali da Verona o aeroporti limitrofi con `search_flights`, trasferisce il controllo all'`itinerary_planner` e genera l'itinerario con visite culturali e ristoranti tipici con mappa.

### Scenario 2: Meta Aperta (Invocazione Consulente di Viaggio)
> *"Vorrei fare un weekend lungo (3 giorni) a novembre con partenza da Bologna o Milano. Cerco una meta europea con clima mite o soleggiato, budget 350€ a testa. Dove ci consigli di andare?"*
* **Comportamento atteso:** Il coordinatore attiva `destination_advisor`, che interroga l'API di esplorazione voli e il meteo storico/stagionale di Open-Meteo per proporre 2 o 3 alternative concrete nel rispetto del budget.

### Scenario 3: Memoria di Sessione Incrementale
1. *"Ciao, vorrei fare un viaggio di 5 giorni a inizio dicembre."*
2. *"Partiamo da Venezia, destinazione Vienna in 2 persone."*
3. *"Ci interessano soprattutto i mercatini di Natale e la musica classica. Creaci l'itinerario."*
4. *"Fammi un riepilogo completo di tutto quello che abbiamo pianificato finora."*
* **Comportamento atteso:** Lo stato `TripState` preserva le informazioni turno dopo turno senza perdere i vincoli precedenti; il riepilogo finale sfrutta lo stato memorizzato senza chiamate ridondanti.


## Domande Frequenti e Risoluzione Problemi

### Il modello risponde molto lentamente o produce catene di ragionamento prolungate
Il connettore `travel_agent/model.py` implementa `ResilientLiteLLMClient` con `reasoning_effort="none"` preimpostato, disattivando il thinking verbose di modelli come Qwen per ottenere risposte immediate e chiamate ai tool veloci.

### Modifica della porta di Ollama su Linux
Se sul sistema è già presente un'istanza Ollama sulla porta standard `11434`, è possibile avviare un'istanza dedicata (es. su porta `11435`):
```bash
export OLLAMA_HOST="127.0.0.1:11435"
ollama serve
```
E impostare `OPENAI_API_BASE=http://127.0.0.1:11435/v1` in `.env`.

### Esposizione di Google ADK Web all'esterno
Se si desidera esporre l'interfaccia web di Google ADK da remoto senza configurazioni di rete complesse, è possibile usare un tunnel sicuro (es. Cloudflare Tunnel):
```bash
cloudflared tunnel --url http://127.0.0.1:8000
```
