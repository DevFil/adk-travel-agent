# AI Travel Agency Agent (Google ADK)

Assistente virtuale intelligente per agenzia di viaggi realizzato con **Google Agent Development Kit (ADK)**. Funziona con qualsiasi LLM servito da un endpoint OpenAI-compatibile: in locale con Ollama o llama.cpp oppure su cloud.

Oltre all'agente, il progetto include due **plugin ADK opzionali** basati su un *decision model* piccolo: un criterio di arresto per le chiamate ai tool e un router che accende il thinking del LLM solo nei passi che ne hanno bisogno (vedi [Plugin con decision model](#plugin-con-decision-model)).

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

#### A. Provider Dati di Viaggio (Consigliato)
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

* **Opzione 3: llama.cpp (`llama-server`)**
  Necessario per i plugin del thinking: il controllo del ragionamento usa `chat_template_kwargs`, `reasoning_budget_tokens` ed `/apply-template` di llama.cpp.
  ```dotenv
  OPENAI_API_BASE=http://127.0.0.1:1234/v1
  OPENAI_API_KEY=local
  MODEL_ID=nome-del-modello   # solo un'etichetta: il server usa il modello caricato
  REASONING_EFFORT=low
  ```

Il livello di ragionamento si regola con una sola variabile, `REASONING_EFFORT` (`off`, `low`, `medium`, `high`, `max`; vuota = default del modello), tradotta da `travel_agent/model.py` nei parametri che ogni backend capisce. Su llama.cpp ogni livello ha anche un tetto di token di thinking (`low` = 512, `medium` = 2048, `high` = 8192). L'elenco completo delle variabili è in [Variabili d'ambiente](#variabili-dambiente).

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

Entrambe le modalità usano l'`App` esportata dal pacchetto (`travel_agent/app.py`), quindi con i plugin e la compattazione della cronologia attivi se configurati.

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
Le 10 conversazioni *held-out* (11 turni), scritte dopo la messa a punto del router del thinking e mai usate per tararlo, sono in un evalset a parte:
```bash
TRAVEL_AGENT_EVAL_FIXTURES=1 TRAVEL_AGENT_TODAY=2026-10-02 .venv/bin/adk eval \
  travel_agent \
  evaluation/reasoning_router/heldout.evalset.json \
  --config_file_path evaluation/test_config.json \
  --print_detailed_results
```
Per i dettagli metodologici, consultare [evaluation/README.md](evaluation/README.md) e [evaluation/results/MODEL_COMPARISON_REPORT.md](evaluation/results/MODEL_COMPARISON_REPORT.md).

---

## Architettura degli Agenti

| Agente | Ruolo | Tool |
| :--- | :--- | :--- |
| **`travel_coordinator`** (root) | Raccoglie i vincoli, cerca voli e hotel, registra le scelte, verifica il budget e genera il report finale | `update_trip_details`, `select_trip_options`, `calculate_trip_budget`, `search_flights`, `search_hotels` |
| **`destination_advisor`** | Propone 2-3 mete quando la destinazione manca o si chiedono alternative | `explore_destinations`, `research_destinations` |
| **`itinerary_planner`** | Crea e modifica l'itinerario giorno per giorno, poi restituisce il controllo | `build_itinerary`, `move_itinerary_activity`, `edit_itinerary_slot`, `find_places` |

- **Stato persistente:** vincoli, quotazioni, scelte e itinerario stanno nello stato della sessione (`travel_agent/state.py`) e arrivano al modello nel messaggio `CONTESTO` di ogni turno.
- **Prompt stabile:** le regole fisse stanno in `static_instruction`, sempre uguali in testa al prompt; data e stato cambiano a ogni passo e vanno nel messaggio `CONTESTO`. Così llama.cpp e i provider cloud riusano dalla cache il prefisso (regole, tool, turni precedenti).
- **Compattazione della cronologia:** ogni 3 turni conclusi ADK riassume la conversazione con lo stesso modello senza thinking, in background, così il prompt non cresce all'infinito (`TRAVEL_AGENT_COMPACTION_INTERVAL`).
- **Robustezza delle tool call:** `model.py` ripara il JSON malformato degli argomenti, converte gli argomenti scritti come stringa nel tipo dichiarato e ritenta una volta gli errori del provider sul formato delle tool call.
- **Nessuna prenotazione:** l'agente seleziona voli e hotel ma non prenota mai; le date di ritorno, check-in e check-out sono derivate dai tool da `start_date` e `duration_days`.

## Architettura dei Tool e Servizi Esterni

Tutte le interazioni esterne sono centralizzate per garantire massima manutenibilità e semplicità di setup:

| Dominio | Provider Integrato | Tool Corrispondente | Descrizione |
| :--- | :--- | :--- | :--- |
| **Voli** | Google Flights (SearchApi) | `search_flights` | Ricerca voli A/R con filtri budget, scali, orari e date flessibili |
| **Hotel** | Google Hotels (SearchApi) | `search_hotels` | Quotazioni per camera e soggiorno, stelle e cancellazione gratuita |
| **POI & Monumenti** | Google Maps (SearchApi) | `search_places` | Luoghi reali cercati con la query scritta dal modello in base agli interessi (tipo Google, rating, coordinate GPS) |
| **Ristoranti** | Google Maps (SearchApi) | `search_places` | Selezione di ristoranti tipici abbinati alle tappe serali dell'itinerario |
| **Mete Popolari** | Google Travel Explore (SearchApi) | `explore_destinations` | Destinazioni raggiungibili con volo più economico nel periodo scelto |
| **Confronto Mete** | Flights + Open-Meteo | `research_destinations` | Confronta 2-3 città per clima, volo e budget |
| **Budget** | Calcolo locale | `calculate_trip_budget` | Verifica un budget per persona con volo, hotel, vitto e attività; senza volo o hotel non dà un verdetto |
| **Itinerario** | Google Maps (SearchApi) | `build_itinerary`, `edit_itinerary_slot`, `move_itinerary_activity`, `find_places` | Itinerario giorno per giorno con luoghi reali, modificabile per singola fascia |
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


## Plugin con decision model

Due plugin ADK opzionali, registrati in `travel_agent/app.py` e spenti di default: si attivano solo impostando il loro URL. Entrambi interrogano un **decision model** piccolo (default **Decision-2.0 Sol-2B**), che riceve lo stato del turno (richiesta dell'utente, tool chiamati, risultati troncati) e risponde con una probabilità a domande sì/no. Il LLM resta l'unico a scrivere testo e scegliere le azioni: i plugin decidono solo *quando* fermarsi o *quanto* ragionare.

### Decision server (`decision_server/`)
Server FastAPI che carica i decision model su GPU e risponde su `127.0.0.1:8765`. Va avviato su una macchina con GPU, con un ambiente separato (`torch`, `transformers`, `fastapi`, `uvicorn`; `laya` solo per laya-multilingual):
```bash
cd decision_server
DECISION_MODELS=sol python -m uvicorn server:app --host 127.0.0.1 --port 8765
```
`start_lab.sh` lo avvia in una sessione tmux. Se il server gira su un'altra macchina, lo si raggiunge con un tunnel SSH:
```bash
ssh -N -L 8765:127.0.0.1:8765 <host-gpu>
```
Variabili del server: `DECISION_MODELS` (modelli da caricare: `laya`, `kai`, `sol`, `nox`), `DECISION_REMOTE` (modelli serviti da llama.cpp, es. `elephant=http://127.0.0.1:8999`), `DECISION_AUTOCAST_FP16=1` per le GPU senza GEMM batched bf16.

### Criterio di arresto (`travel_agent/stop_judge.py`)
Dopo ogni giro di tool chiede al decision model se il turno è concluso. Sopra la soglia invita il modello a rispondere e, se continua a chiamare tool, li vieta (`tool_choice="none"`). Sostituisce come criterio il tetto fisso `ADK_MAX_LLM_CALLS`, che resta solo come limite di sicurezza: con il giudice attivo conviene alzarlo.
```dotenv
STOP_JUDGE_URL=http://127.0.0.1:8765
```
Su 71 stati reali dell'evalset più 38 negativi sintetici, Sol-2B separa "finito" da "non finito" con AUROC 0,98; alla soglia 0,55 non ci sono stop sbagliati.

### Router del thinking (`travel_agent/thinking_router.py`)
Prima di ogni chiamata al LLM chiede al decision model se il passo è semplice (salvare dati, chiamare il tool ovvio, riassumere risultati). Dopo un risultato di tool chiede anche se la risposta deve calcolare un importo nuovo (totale, quota a testa). Se il passo è semplice e non fa conti, la stessa richiesta va allo stesso modello con il thinking spento; altrimenti resta il livello di `REASONING_EFFORT`. Se il passo senza thinking fallisce (errore, timeout, risposta vuota o troncata, tool call scritta come testo) viene rifatto con il thinking.
```dotenv
THINKING_ROUTER_URL=http://127.0.0.1:8765
REASONING_EFFORT=low
```

Con entrambi i plugin attivi, dopo un tool il decision model riceve le domande dei due plugin in un'unica richiesta.

---

## Variabili d'ambiente

| Variabile | Default | Descrizione |
| :--- | :--- | :--- |
| `OPENAI_API_BASE` | `http://127.0.0.1:11435/v1` | Endpoint OpenAI-compatibile del LLM. Indirizzi `127.0.0.1`, `localhost` e `192.168.*` sono trattati come locali |
| `OPENAI_API_KEY` | `ollama` | Chiave dell'endpoint |
| `MODEL_ID` | `qwen3.5:4b` | Nome del modello (con llama.cpp è solo un'etichetta) |
| `REASONING_EFFORT` | default del modello | `off`, `low`, `medium`, `high`, `max` |
| `MAX_OUTPUT_TOKENS` | per agente (4096) | Tetto di token in uscita, per gli endpoint che richiedono `max_tokens` > budget di thinking |
| `LLM_TIMEOUT_SECONDS` | `120` | Timeout di una chiamata al LLM |
| `ADK_MAX_LLM_CALLS` | `8` | Chiamate massime al LLM per turno |
| `SEARCHAPI_KEY` | — | Chiave SearchApi.io per voli, hotel, mappe e mete |
| `SEARCHAPI_HOTELS_KEY` | `SEARCHAPI_KEY` | Chiave separata per gli hotel (opzionale) |
| `TRAVEL_AGENT_EVAL_FIXTURES` | spento | `1` usa dati fissi al posto delle API (benchmark e test offline) |
| `TRAVEL_AGENT_TODAY` | data di oggi | Data fissa `YYYY-MM-DD`, per benchmark riproducibili |
| `TRAVEL_AGENT_COMPACTION_INTERVAL` | `3` | Turni dopo cui riassumere la cronologia; `0` disattiva |
| `TRAVEL_AGENT_COMPACTION_TOKENS` | `0` | Soglia di token per riassumere (rallenta la risposta; spenta) |
| `STOP_JUDGE_URL` | spento | URL del decision server: attiva il criterio di arresto |
| `STOP_JUDGE_MODEL` | `sol` | Decision model del criterio di arresto |
| `STOP_JUDGE_THRESHOLD` | `0.55` | P("finito") da cui si vietano altri tool |
| `STOP_JUDGE_STUCK_THRESHOLD` | spento | Ferma anche le chiamate fallite ripetute (misurato: 0.85) |
| `STOP_JUDGE_TIMEOUT_SECONDS` | `5` | Timeout del consulto |
| `THINKING_ROUTER_URL` | spento | URL del decision server: attiva il router del thinking |
| `THINKING_ROUTER_MODEL` | `sol` | Decision model del router |
| `THINKING_ROUTER_THRESHOLD` | `0.38` | Sotto questa P("serve ragionare") il passo va senza thinking |
| `THINKING_ROUTER_CALC_THRESHOLD` | `0.6` | Dopo un tool, sopra questa P("deve calcolare un importo") il passo tiene il thinking |
| `THINKING_ROUTER_TIMEOUT_SECONDS` | `5` | Timeout del consulto |
| `THINKING_ROUTER_FAST_TIMEOUT_SECONDS` | `120` | Oltre questo tempo il passo senza thinking si rifà con il thinking |
| `PHOENIX_ENABLE` | `true` | Tracciamento Phoenix / OpenTelemetry |
| `PHOENIX_PROJECT_NAME` | `travel-agency-agent` | Progetto Phoenix |
| `PHOENIX_COLLECTOR_ENDPOINT` | `http://127.0.0.1:6006/v1/traces` | Collector OTel |
| `PHOENIX_API_KEY` | — | Chiave per Phoenix cloud (opzionale) |

---

## Domande Frequenti e Risoluzione Problemi

### Il modello risponde molto lentamente o produce catene di ragionamento prolungate
Abbassare `REASONING_EFFORT` (`low` o `off`). Su llama.cpp `low` limita il thinking a 512 token per passo. In alternativa, il router del thinking lo spegne solo nei passi semplici. Con modelli grandi o lenti conviene alzare anche `LLM_TIMEOUT_SECONDS`.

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
