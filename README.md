# AI-Powered Connected Vehicle Intelligence & Predictive Maintenance Platform with RAG-Based Conversational AI

An end-to-end Big Data Analytics (BDA) and Conversational AI platform for real-time connected vehicle telematics ingestion, component failure prediction, live threshold monitoring, RAG-powered vehicle diagnostics (FAISS + Groq LLM), automated maintenance work orders, and fleet health monitoring.

---

## 1. Architecture Flow

```
┌─────────────────────────────────┐
│  Connected Vehicles (Telematics)│
└────────────────┬────────────────┘
                 │ Real-Time Pings (34 columns)
                 ▼
┌─────────────────────────────────┐
│   Landing Zone (JSON Batches)   │
└────────────────┬────────────────┘
                 │ Auto Loader / Structured Streaming
                 ▼
┌─────────────────────────────────┐
│     Bronze Delta Lake Table     │  Raw streaming records + Ingest metadata
└────────────────┬────────────────┘
                 │ Deduplication, Validation, Stream-Static Join
                 ▼
┌─────────────────────────────────┐
│     Silver Delta Lake Table     │  Cleansed telemetry + Vehicle Master metadata
└────────────────┬────────────────┘
                 │ Sliding Window Aggregations, Trends & Risk Scoring
                 ▼
┌─────────────────────────────────┐
│      Gold Delta Lake Tables     │  Feature Store (`gold_vehicle_rolling_features`)
└────────────────┬────────────────┘  Fleet Summary (`gold_fleet_health_summary`)
                 │
         ┌───────┴─────────────────────────┐
         ▼                                 ▼
┌────────────────────────┐ ┌───────────────────────────────────────┐
│ Phase B: ML &          │ │ Phase D: Streamlit BI &               │
│ Model Training         │ │ Live Threshold Monitor Graphs         │
│ (LR, RF, XGB + PCA)    │ └───────────────────┬───────────────────┘
└────────────────────────┘                     │
                                               ▼
                         ┌─────────────────────────────────────────┐
                         │ AI Vehicle Health Assistant (RAG + Groq)│
                         │ - FAISS Vector DB (PDF/TXT/MD Manuals)  │
                         │ - Grounded Vehicle & Fleet Telemetry    │
                         │ - Diagnostic Work Orders (.txt Export)  │
                         └─────────────────────────────────────────┘
```

---

## 2. Installation & Prerequisites

### Prerequisites
- Python 3.10+ (tested on Python 3.10 & 3.11 on Windows, macOS, Linux)
- Git & Git LFS (for large model binary checkouts)
- *(Optional for Docker deployment)*: [Docker Desktop for Windows](https://www.docker.com/products/docker-desktop/) with WSL 2 backend enabled

### Setup Instructions (Local Python Environment)
```bash
# 1. Clone repository and navigate to project root
cd d:/project

# 2. (Optional) Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# 3. Install required Python packages
pip install -r requirements.txt

# 4. Configure environment variables for the AI Vehicle Health Assistant (RAG + Groq)
cp .env.example .env
# Edit .env and set GROQ_API_KEY=<your_groq_api_key>
```

---

## 3. Docker Containerization & Portability Guide

The project is fully containerized with a production-grade [`Dockerfile`](file:///d:/project/Dockerfile), [`docker-compose.yml`](file:///d:/project/docker-compose.yml), and [`.dockerignore`](file:///d:/project/.dockerignore). All ML models, 50-vehicle threshold profiles, preprocessors, and Streamlit assets are packaged self-contained.

### A. Windows Setup & Prerequisites
1. Install [Docker Desktop for Windows](https://docs.docker.com/desktop/setup/install/windows-install/).
2. Enable the **WSL 2 backend** in Docker Desktop settings:
   - Go to `Settings > General > Use the WSL 2 based engine`.
   - Go to `Settings > Resources > WSL Integration` and toggle your default distro.
3. Start Docker Desktop and verify the daemon is running in PowerShell:
   ```powershell
   docker --version
   docker compose version
   ```

### B. Build and Run with Docker Compose (Local Build or GHCR Image)
```powershell
# 1. Navigate to project root
cd d:/project

# 2a. Build locally and launch the container in detached mode
docker compose up --build -d

# 2b. Or pull the published GHCR image and launch without building locally
docker compose pull
docker compose up -d

# 3. Check container status and automated health check
docker compose ps

# 4. View live application logs
docker compose logs -f

# 5. Restart or update to the latest GHCR image
docker compose restart
docker compose pull
docker compose up -d
```

> **GHCR Image Authentication (if package is private)**:
> ```powershell
> echo <YOUR_GITHUB_PAT_WITH_READ_PACKAGES> | docker login ghcr.io -u <YOUR_GITHUB_USERNAME> --password-stdin
> ```
> Or set the GHCR package visibility to **Public** under GitHub → **Packages** → **Package settings**.

### C. Build and Run with Standalone Docker CLI
```powershell
# 1. Build the Docker image
docker build -t connected-vehicle-analytics:latest .

# 2. Run container with port forwarding, .env credentials, and volumes for stream simulation
docker run -d `
  --name connected_vehicle_analytics `
  --env-file .env `
  -p 8501:8501 `
  -v ${PWD}/data/landing:/app/data/landing `
  -v ${PWD}/reports:/app/reports `
  --restart unless-stopped `
  connected-vehicle-analytics:latest

# 3. Inspect container health
docker inspect --format='{{json .State.Health.Status}}' connected_vehicle_analytics
```

### D. Access the Dashboard
- Open your browser at: **`http://localhost:8501`**
- Streamlit Health Check URL: **`http://localhost:8501/_stcore/health`** (returns `ok` with HTTP 200).

### E. Run Test Suites Inside Container
Run any of the verification suites directly inside the running container environment:
```powershell
# Verify all 50 vehicle threshold configurations inside container
docker exec -it connected_vehicle_analytics python verify_vehicle_configurations.py

# Run comprehensive regression tests (Phases A, B, C, D) inside container
docker exec -it connected_vehicle_analytics python verify_all_phases.py
```

### F. Shutdown & Teardown Commands
```powershell
# Stop and remove containers created by Docker Compose
docker compose down

# To also clean up container images
docker compose down --rmi local

# If using standalone Docker CLI:
docker stop connected_vehicle_analytics
docker rm connected_vehicle_analytics
```

### G. External Services Architecture (Kafka & Spark Clarification)
- **Standalone Runtime Requirement**: **Neither Kafka nor Spark is required** to run the prediction pipeline or the Streamlit fleet dashboard.
  - The real-time vehicle streaming simulation (`data_generator/simulator.py` and `dashboard/data_loader.py`) operates via local streaming micro-batches (`data/landing/`).
  - ML inference (XGBoost, Random Forest, Logistic Regression), PCA dimensionality reduction, and dynamic 12V/24V threshold rules run natively inside the Python container.
- **Cloud Lakehouse Notebooks**:
  - The PySpark scripts located in `notebooks/` (`00_setup_and_data_init.py` through `05_ai_maintenance_reports.py`) are designed for cloud lakehouse environments (e.g., Databricks Medallion Architecture).
  - They do not need to be deployed as local container services unless cloud delta lake simulation is desired.

### H. Troubleshooting Docker on Windows
- **Port 8501 Already in Use**:
  - Check which process holds port 8501: `netstat -ano | findstr 8501`
  - Or map to a different host port in `docker-compose.yml` (e.g., `"8502:8501"`).
- **Docker Daemon Not Detected (`error during connect`)**:
  - Ensure Docker Desktop application is running and the whale icon is visible in the Windows system tray.
  - Run `Restart-Service *docker*` in administrative PowerShell if needed.
- **Memory / Resource Allocation**:
  - If building on a machine with limited RAM, create a `.wslconfig` file in `C:\Users\<YourUser>\.wslconfig`:
    ```ini
    [wsl2]
    memory=4GB
    processors=4
    ```

### I. GitHub Actions CI/CD & Container Registry (GHCR)
- Workflow file: [`.github/workflows/ci.yml`](file:///d:/project/.github/workflows/ci.yml)
- Triggers automatically on `push` to `main`, `pull_request` to `main`, and manual `workflow_dispatch`.
- **Job 1 (`test`)**: Sets up Python 3.11 and Java 17, installs dependencies, runs `verify_vehicle_configurations.py`, `verify_phase_a.py`, `pytest tests/ -v`, and validates `docker compose config -q`.
- **Job 2 (`docker`)**: Builds the `Dockerfile`, runs container import + Streamlit `/_stcore/health` smoke tests, and on `push` to `main` authenticates with `GITHUB_TOKEN` (`packages: write`) and pushes tagged images (`latest`, `sha-<commit>`, `main`) to `ghcr.io/rohandoggalli2003-afk/real-time-connected-vehicle-analytics-and-predictive-maintenance-system`.
- **No secrets are baked into the image**: Runtime API keys (`GROQ_API_KEY`) are supplied via `.env` or environment variables.

---

## 4. Startup & Application Commands (Local Non-Docker)

### A. Launch Live Streamlit Fleet Monitoring Dashboard
```bash
streamlit run dashboard/app.py
```
- Open your browser at **`http://localhost:8501`**.
- Features:
  - Total Monitored Fleet, Healthy, Warning, and Critical KPI summary cards.
  - Interactive standard GPS geolocation map (`st.map`) with filterable regional presets (India Hubs, US Hubs, Global).
  - Main Fleet Table displaying Vehicle ID, Brand, Model, Year, Configuration Profile, Health Status, Failure Probability progress bar, and real-time sensor metrics.
  - **Live Telemetry Threshold Monitor**: Real-time Plotly threshold graphs for Engine Temperature (°C), Battery Voltage (V — 12V/24V aware), and Brake Pad Wear (mm) with color-coded warning/critical markers.
  - **AI Vehicle Health Assistant (RAG + Groq)**: Interactive conversational assistant supporting both selected-vehicle and fleet-wide queries, suggested questions, streaming responses, expandable FAISS source citations, clear-chat controls, and one-click diagnostic work order generation/download.
  - Sidebar includes a **Reload Fleet Cache** button to refresh the fleet cache on-demand.
  - Interactive AI Diagnostic Work Order generator and `.txt` download.

### B. Run Live Streaming Telematics Simulator
```bash
# Emit micro-batches continuously to data/landing/ every 3 seconds
python data_generator/simulator.py --interval 3 --records-per-batch 20

# Emit a fixed number of micro-batches (e.g. 5 batches)
python data_generator/simulator.py --interval 2 --records-per-batch 25 --total-batches 5
```

### C. Run Verification Suites
```bash
# 1. Dedicated Vehicle Configuration & Threshold Verification Suite
python verify_vehicle_configurations.py

# 2. Comprehensive Platform Regression Suite (Phases A, B, C, D)
python verify_all_phases.py

# 3. Phase A Lakehouse & Causal Imputation Suite
python verify_phase_a.py

# 4. RAG & AI Vehicle Health Assistant Unit/Integration Suite
python -m pytest tests/test_rag_chatbot.py -v
```

### D. Train ML Models (Local Benchmark)
```bash
python ml_pipeline/train_models.py
```
- Trains Logistic Regression, Random Forest, and XGBoost across Engine, Brake, and Battery targets.
- Computes PCA (~95.5% cumulative variance) and validates out-of-sample unseen fleet recall (>= 95%).
- Registers champion models to local MLflow artifact store.

### E. Generate Diagnostic Work Orders
```bash
python reports/report_generator.py
```
- Produces mechanic-ready maintenance work orders saved to `reports/sample_maintenance_reports.txt`.

### F. AI Vehicle Health Assistant (RAG + Groq LLM)
- Integrated directly inside the Streamlit dashboard (`dashboard/app.py` and `dashboard/dashboard_filter_update.py`).
- **Knowledge Base**: Automotive maintenance manuals in `knowledge_base/` (`.pdf`, `.txt`, `.md`) indexed into a local **FAISS** vector store (`data/rag_index/`) using `sentence-transformers` embeddings (`all-MiniLM-L6-v2`).
- **Grounded Telemetry**: Connects live fleet telemetry, ML subsystem probabilities (Engine/Brake/Battery), safety alerts, 12V/24V threshold profiles, and data-quality ratings for both **selected-vehicle** and **fleet-wide** queries.
- **Environment Variables** (`.env`, automatically passed into Docker Compose):
  - `GROQ_API_KEY`: Your Groq Cloud API key.
  - `GROQ_MODEL`: Default `openai/gpt-oss-120b` (configurable to any chat model available on your Groq account, e.g. `openai/gpt-oss-20b` or `qwen/qwen3.8-27b`).
  - `EMBEDDING_MODEL`: Default `all-MiniLM-L6-v2`.
  - `RAG_TOP_K`: Default `4`.

---

## 5. Vehicle Configuration & Threshold Architecture

### A. Supported Profiles & Specifications
The platform defines 4 standard threshold profiles in [`config/vehicle_thresholds.json`](file:///d:/project/config/vehicle_thresholds.json):

| Profile | Vehicle Category | Electrical System | Brake Configuration | Engine Warning / Critical | Brake Warning / Critical | Battery Warning / Critical |
|:---:|---|:---:|---|:---:|:---:|:---:|
| **Profile A** | Passenger cars & SUVs (27 vehicles) | **12V** | Hydraulic Disc | 105.0°C / 112.0°C | 3.2 mm / 2.2 mm | 11.8 V / 11.0 V |
| **Profile B** | Pickups & utility vehicles (8 vehicles) | **12V** | Hydraulic Disc/Drum | 105.0°C / 115.0°C | 4.0 mm / 2.0 mm | 11.8 V / 11.0 V |
| **Profile C** | Medium commercial trucks (7 vehicles) | **12V** | Pneumatic/Hydraulic Disc | 105.0°C / 115.0°C | 3.2 mm / 1.6 mm | 11.8 V / 11.0 V |
| **Profile D** | Heavy commercial trucks (8 vehicles) | **24V** | Pneumatic S-Cam/Disc | 105.0°C / 115.0°C | 6.4 mm / 3.2 mm | 23.6 V / 22.0 V |

### B. Supported Architectures
- **Supported Electrical Systems**: `["12V", "24V"]`
- **Supported Brake Configurations**: `["Hydraulic Disc", "Hydraulic Disc/Drum", "Pneumatic/Hydraulic Disc", "Pneumatic S-Cam/Disc"]`

### C. Unknown Configuration Handling Policy
- If incoming telemetry or vehicle master specifies an unknown or unsupported electrical system (e.g. `48V`, `None`):
  - Flags `configuration_status = "UNKNOWN_CONFIGURATION"`.
  - Appends safety alert: `CONFIGURATION WARNING: Unknown electrical system configuration for {vid} ('{elec}'). 12V/24V thresholds suspended.`
  - Voltage thresholds are suspended to prevent false alarms.
- If brake configuration is unsupported:
  - Flags `configuration_status = "UNKNOWN_CONFIGURATION"`.
  - Appends safety alert: `CONFIGURATION WARNING: Unknown brake configuration for {vid} ('{brake}'). Brake wear thresholds suspended.`

### D. Vehicle Heuristic Overrides
- **Mahindra XUV700 (`VH-1002`)**:
  - Coolant/Engine Temperature Warning: **113.0°C**
  - Continuous Warning / Critical: **115.0°C**
  - Classified as `documented_manual_heuristic` from owner manual specifications.

### E. Sensor Alert Comparison Logic
The platform enforces physical comparison rules across all predictors and evaluators:
1. **High Engine Temperature**: Higher is bad $\rightarrow$ triggers alert when `eng_temp >= crit` (Critical) or `eng_temp >= warn` (Warning).
2. **Low Brake Thickness**: Lower indicates wear $\rightarrow$ triggers alert when `brake_pad <= crit` (Critical) or `brake_pad <= warn` (Warning).
3. **Low Battery Voltage**: Lower is discharged $\rightarrow$ triggers alert when `batt_v <= crit` (Critical) or `batt_v <= warn` (Warning).

---

## 6. Verified Test Results

All verification suites have been executed and validated:

| Verification Suite | Test Script | Total Checks | Result | Details |
|---|---|:---:|:---:|---|
| **Vehicle Configuration & Thresholds** | [`verify_vehicle_configurations.py`](file:///d:/project/verify_vehicle_configurations.py) | **7 / 7 Groups** | **100% PASSED** | All 50 vehicle mappings, Profiles A-D, 12V/24V battery, nominal, warning, critical, missing/stale data, and unknown configs. |
| **Phase A Lakehouse & Imputation** | [`verify_phase_a.py`](file:///d:/project/verify_phase_a.py) | **6 / 6 Checks** | **100% PASSED** | Ingestion of batches, boundary error masking, causal rolling median imputation, and Gold risk index evaluation. |
| **RAG & AI Chatbot Suite** | [`tests/test_rag_chatbot.py`](file:///d:/project/tests/test_rag_chatbot.py) | **5 / 5 Tests** | **100% PASSED** | Multi-format PDF/TXT/MD chunking, FAISS persistence & retrieval, telemetry/threshold grounding, Groq streaming, report generation, and error handling. |
| **CI/CD Smoke & Hygiene Suite** | [`tests/test_ci_smoke.py`](file:///d:/project/tests/test_ci_smoke.py) | **16 / 16 Tests** | **100% PASSED** | Module imports, threshold configs, predictor & data loader, offline RAG retrieval, Dockerfile `COPY` & secret hygiene. |
| **Live Streamlit Dashboard** | [`dashboard/app.py`](file:///d:/project/dashboard/app.py) | **HTTP Health Check** | **HTTP 200 OK** | Running on port 8501 (`http://localhost:8501`), active rendering of fleet table, GPS map, live threshold graphs, work orders, and RAG AI assistant. |

---

## 7. Telematics Data Design (34 Columns)

| Subsystem | Column Count | Features |
|---|:---:|---|
| **Identity** | 2 | `vehicle_id`, `timestamp` |
| **Engine** | 14 | `odometer_km`, `engine_hours`, `vehicle_speed_kph`, `engine_temp_c`, `engine_rpm`, `oil_pressure_psi`, `coolant_temp_c`, `fuel_level_percent`, `fuel_consumption_lph`, `engine_load_percent`, `throttle_position_percent`, `air_flow_rate_gps`, `exhaust_gas_temp_c`, `engine_vibration` |
| **Brakes** | 9 | `brake_pad_wear_mm`, `brake_fluid_level`, `brake_temp_c`, `abs_fault_indicator`, `brake_pedal_position`, `wheel_speed_fl_kph`, `wheel_speed_fr_kph`, `wheel_speed_rl_kph`, `wheel_speed_rr_kph` |
| **Battery** | 6 | `battery_voltage_v`, `battery_current_a`, `battery_temp_c`, `alternator_output_v`, `battery_charge_percent`, `battery_health_percent` |
| **Environment / Location** | 3 | `ambient_temp_c`, `gps_latitude`, `gps_longitude` |

---

## 8. Project Structure

```
d:/project/
├── .github/
│   └── workflows/
│       └── ci.yml                             # GitHub Actions CI/CD & GHCR publishing pipeline
├── Dockerfile                                 # Production container specification
├── docker-compose.yml                         # Docker Compose service definition & healthcheck
├── .dockerignore                              # Build ignore rules (excludes caches, secrets, bytecode)

├── config/
│   ├── safety_thresholds.json                 # Engineering limits and baseline safety rules
│   └── vehicle_thresholds.json                # Profiles A-D & 50 vehicle threshold configurations
├── data/
│   ├── landing/                               # Landing zone for streaming micro-batches
│   ├── vehicle_master.csv                     # Static reference table (50 vehicles with profiles)
│   ├── historical_labeled_telematics.csv      # 20,000 labeled records for ML training
│   └── historical_labeled_telematics.parquet  # Parquet format for fast ML loading
├── data_generator/
│   ├── generate_telematics.py                 # Telematics dataset generator (12V/24V physics)
│   └── simulator.py                           # Real-time streaming generator daemon
├── ml_pipeline/
│   ├── data_cleaner.py                        # Preprocessing, boundary checks, and causal imputation
│   ├── predictor.py                           # ML failure predictor & safety-alert engine
│   └── train_models.py                        # ML benchmark trainer (LR, RF, XGBoost + PCA)
├── reports/
│   ├── report_generator.py                    # Phase C AI maintenance work order generator
│   └── sample_maintenance_reports.txt         # Generated diagnostic work orders
├── dashboard/
│   ├── app.py                                 # Phase D interactive Streamlit fleet dashboard
│   ├── dashboard_filter_update.py             # Extended dashboard variant with sidebar-synced filters
│   ├── ai_assistant_ui.py                     # RAG AI Vehicle Health Assistant chat UI component
│   ├── threshold_monitor_ui.py                # Shared Live Telemetry Threshold Monitor Plotly graphs
│   ├── data_loader.py                         # Fast caching stream loader and predictor bridge
│   └── data_loader_updated.py                 # Path-normalized stream loader variant
├── knowledge_base/                            # Automotive maintenance RAG docs (.pdf, .txt, .md)
├── rag_assistant/                             # RAG loader, FAISS vector store, telemetry grounding & Groq chatbot
├── tests/
│   ├── test_ci_smoke.py                       # CI smoke tests (imports, configs, offline RAG, Docker/secrets)
│   ├── test_pipeline.py                       # PySpark Bronze & Silver Delta integration tests
│   └── test_rag_chatbot.py                    # Unit & integration tests for RAG, FAISS & Groq assistant
├── models/                                    # Serialized champion models, scalers, PCA & metrics
├── .env.example                               # Template for Groq API key & RAG environment config
├── verify_all_phases.py                       # 17-check platform regression test suite
├── verify_vehicle_configurations.py           # Dedicated 50-vehicle configuration verification suite
├── verify_phase_a.py                          # Phase A Lakehouse verification test runner
├── requirements.txt                           # Python package dependencies
└── README.md                                  # Platform overview & documentation
```
