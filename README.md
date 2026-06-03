# Agentic AI for Discharge Summaries (Clinical Draft Engine)

This project builds an **Agentic AI system** designed to ingest raw, messy patient notes (clinical admission notes, progress updates, lab reports, medication logs) and construct a structured, clinically safe **Discharge Summary Draft** for clinician review.

The system is designed with a strict emphasis on clinical safety: it never invents facts, compares admission and discharge medications for unexplained changes, identifies clinical conflicts, checks drug interactions, and outputs a complete, auditable trace of its step-by-step reasoning and tool executions.

---

## Key Features

1. **Structured Ingestion & PDF Parsing**: Extracts text from unstructured PDF documents and groups content by clinical type (Admissions, Progress, Labs, Medications) using `PyPDF2`.
2. **Re-planning Agent Loop**: Runs a stateful execution loop that dynamically checks off tasks, evaluates findings, updates goals, and halts under a hard step limit (10 iterations).
3. **No-Fabrication Guardrail**: Refuses to make clinical assumptions. Any field not explicitly found in source notes is flagged as `MISSING` or `PENDING` for human review.
4. **Clinical Medication Reconciliation**: Details additions, discontinuations, and changes. If a change occurs without documented rationale in progress notes, it is flagged.
5. **Drug-Drug Interaction Lookup**: Evaluates discharge meds against a local database of critical clinical interactions (e.g. Spironolactone + Potassium Chloride, Amiodarone + Warfarin).
6. **Conflict Detection**: Automatically catches disagreements between documents (e.g. discordant discharge dates or conflicting primary diagnoses).
7. **Robust Failure Handling**: If an LLM call fails, times out, or has invalid keys, the agent logs the failure and automatically falls back to a **Simulated Clinical Engine** rule parser to prevent crashes and ensure safety.
8. **Interactive Review Dashboard**: A beautiful, slate-blue Streamlit web application providing a side-by-side view of the draft summary, clinical alerts, and the agent's execution log.

---

## File Architecture

- [config.py](file:///c:/Users/sanju/OneDrive/Desktop/Papa%20Quotation/dribble/config.py): Configuration settings, model selection, and execution limits.
- [pdf_parser.py](file:///c:/Users/sanju/OneDrive/Desktop/Papa%20Quotation/dribble/pdf_parser.py): Page-by-page PDF/TXT extraction and keyword structuring.
- [tools.py](file:///c:/Users/sanju/OneDrive/Desktop/Papa%20Quotation/dribble/tools.py): Logic for medication reconciliation, drug interaction lookups, and conflict detection.
- [agent_engine.py](file:///c:/Users/sanju/OneDrive/Desktop/Papa%20Quotation/dribble/agent_engine.py): Main agent loop, state tracking, and LLM/Simulated Engine dispatches.
- [edit_metrics.py](file:///c:/Users/sanju/OneDrive/Desktop/Papa%20Quotation/dribble/edit_metrics.py): Levenshtein distance calculations and reward modeling.
- [doctor_sim.py](file:///c:/Users/sanju/OneDrive/Desktop/Papa%20Quotation/dribble/doctor_sim.py): Simulated Doctor reviewer with hidden style preferences.
- [feedback_memory.py](file:///c:/Users/sanju/OneDrive/Desktop/Papa%20Quotation/dribble/feedback_memory.py): Correction memory manager using `feedback_memory.json`.
- [evaluate_learning.py](file:///c:/Users/sanju/OneDrive/Desktop/Papa%20Quotation/dribble/evaluate_learning.py): Batch evaluation harness simulating sequential learning.
- [cli.py](file:///c:/Users/sanju/OneDrive/Desktop/Papa%20Quotation/dribble/cli.py): CLI interface to run the generator and output markdown reports and JSON traces.
- [app.py](file:///c:/Users/sanju/OneDrive/Desktop/Papa%20Quotation/dribble/app.py): Streamlit clinician dashboard.
- [test_agent.py](file:///c:/Users/sanju/OneDrive/Desktop/Papa%20Quotation/dribble/test_agent.py): Unit test suite for validation (including learning loop tests).
- [requirements.txt](file:///c:/Users/sanju/OneDrive/Desktop/Papa%20Quotation/dribble/requirements.txt): List of dependencies.

---

## Installation & Setup

1. **Create and Activate a Virtual Environment**
   ```bash
   # Windows PowerShell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   
   # macOS/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure API Keys (Optional)**
   Create a `.env` file in the workspace or export the environment variables:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   OPENAI_API_KEY=your_openai_api_key_here
   MODEL_PROVIDER=mock  # Choices: mock, gemini, openai, ollama
   ```
   *Note: If no keys are provided or if calls fail, the system automatically uses the Simulated Clinical Engine fallback.*

---

## How to Run

### 🖥️ Streamlit Clinician Dashboard
Launch the dashboard to upload PDFs, run the agent, and review outputs in a web UI:
```bash
streamlit run app.py
```

### 💻 Command-Line Interface
Run the generator on a specific PDF or a directory of note PDFs:
```bash
# Run on the sample patient PDF using the Simulated Engine
python cli.py patient_2.pdf --provider mock --output summary_draft.md --trace trace_log.json
```

### 🧪 Unit Tests
Run the automated test suite to verify the clinical safety rules:
```bash
python -m unittest test_agent.py
```

---

## Clinical Safety Auditing (Trace Logs)

When running the agent via the CLI or UI, it generates a full execution trace log (`trace_log.json`). This log records:
- **Reasoning**: The logical thought explaining why the agent selected an action.
- **Action Chosen**: The tool invoked (e.g., `reconcile_medications`).
- **Inputs**: The exact parameters supplied to the tool.
- **Result**: The output returned by the tool.
- **Next Decision**: How the agent adjusted its plan based on the tool's result.
This guarantees 100% observability, allowing clinicians to review exactly how the draft was compiled.
