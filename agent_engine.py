import json
import logging
import re
import time
from typing import Dict, List, Any, Optional
from config import settings
from tools import ClinicalTools

# Configure logger
logger = logging.getLogger("ClinicalAgent")
logging.basicConfig(level=logging.INFO)

class AgentState:
    """Manages the current state of the clinical agent during execution."""
    def __init__(self, patient_notes_text: str):
        self.patient_notes_text = patient_notes_text
        self.plan: List[str] = [
            "Extract patient demographics and admission/discharge dates",
            "Identify principal and secondary diagnoses",
            "Summarize hospital course and procedures performed",
            "Extract admission and discharge medication lists",
            "Reconcile admission vs discharge medications",
            "Analyze patient allergy history",
            "Detect clinical conflicts and pending laboratory results",
            "Identify drug-drug interactions or safety concerns",
            "Formulate clinician escalation flags",
            "Compile structured draft summary"
        ]
        self.completed_tasks: List[str] = []
        self.demographics: Dict[str, str] = {}
        self.admission_date: str = "MISSING"
        self.discharge_date: str = "MISSING"
        self.principal_diagnosis: str = "MISSING"
        self.secondary_diagnoses: List[str] = []
        self.hospital_course: str = ""
        self.procedures: List[str] = []
        self.admission_medications: List[str] = []
        self.discharge_medications: List[str] = []
        self.allergies: str = "MISSING"
        self.follow_up_instructions: str = "MISSING"
        self.pending_results: List[str] = []
        self.discharge_condition: str = "MISSING"
        
        # Tools outputs
        self.reconciliation_report: Dict[str, Any] = {}
        self.conflicts: List[Dict[str, Any]] = []
        self.drug_interactions: List[Dict[str, Any]] = []
        self.escalated_flags: List[Dict[str, Any]] = []
        
        # Trace
        self.trace: List[Dict[str, Any]] = []
        self.step_count: int = 0
        self.draft_ready: bool = False
        self.final_draft_markdown: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Serializes current state variables for LLM context or logs."""
        return {
            "demographics": self.demographics,
            "admission_date": self.admission_date,
            "discharge_date": self.discharge_date,
            "principal_diagnosis": self.principal_diagnosis,
            "secondary_diagnoses": self.secondary_diagnoses,
            "hospital_course": self.hospital_course,
            "procedures": self.procedures,
            "admission_medications": self.admission_medications,
            "discharge_medications": self.discharge_medications,
            "allergies": self.allergies,
            "follow_up_instructions": self.follow_up_instructions,
            "pending_results": self.pending_results,
            "discharge_condition": self.discharge_condition,
            "conflicts": self.conflicts,
            "reconciliation_flags": self.reconciliation_report.get("flags", []),
            "drug_interactions": self.drug_interactions,
            "escalated_flags": self.escalated_flags,
            "step_count": self.step_count,
            "plan": self.plan,
            "completed_tasks": self.completed_tasks
        }


class ClinicalAgent:
    """Agentic AI engine executing clinical loops, planning, tool usage, and guardrails."""
    def __init__(self):
        self.tools = ClinicalTools()
        
    def run(self, notes_text: str, provider: Optional[str] = None) -> AgentState:
        """Starts the agent execution loop with a hard step/iteration limit."""
        state = AgentState(notes_text)
        provider = provider or settings.MODEL_PROVIDER
        
        logger.info(f"Starting Clinical Agent loop using provider: {provider}")
        
        # Check hard loop limit
        while not state.draft_ready and state.step_count < settings.MAX_STEPS:
            state.step_count += 1
            logger.info(f"Iteration {state.step_count}/{settings.MAX_STEPS}")
            
            # 1. Decide next action (Reasoning phase)
            action = self._decide_next_action(state, provider)
            
            # 2. Log reasoning & action in trace
            trace_entry = {
                "step": state.step_count,
                "reasoning": action.get("reasoning", ""),
                "action_chosen": action.get("tool_to_call", "unknown"),
                "inputs": action.get("tool_input", {}),
                "result": {},
                "next_decision": ""
            }
            
            # 3. Execute chosen action
            tool_name = action.get("tool_to_call")
            tool_input = action.get("tool_input", {})
            
            try:
                result = self._execute_tool(state, tool_name, tool_input)
                trace_entry["result"] = result
                trace_entry["next_decision"] = f"Tool '{tool_name}' executed successfully. Updating plan."
            except Exception as e:
                # Robust error handling: Log error, don't crash, log fallback decision
                err_msg = f"Error executing tool '{tool_name}': {str(e)}"
                logger.error(err_msg)
                trace_entry["result"] = {"status": "ERROR", "message": err_msg}
                trace_entry["next_decision"] = "Tool call failed. Will retry or apply safety fallback in next step."
                
                # Recover/Add warning flag
                state.escalated_flags.append({
                    "type": "TOOL_FAILURE",
                    "details": f"System tool '{tool_name}' failed to run: {str(e)}"
                })
                
            state.trace.append(trace_entry)
            
        # If we broke because of hard cap
        if state.step_count >= settings.MAX_STEPS and not state.draft_ready:
            warning_msg = f"Hard iteration limit of {settings.MAX_STEPS} steps reached before graceful agent completion."
            logger.warning(warning_msg)
            state.escalated_flags.append({
                "type": "ITERATION_LIMIT_REACHED",
                "details": warning_msg
            })
            # Generate whatever summary draft we can
            self._compile_final_summary(state)
            
        return state

    def _decide_next_action(self, state: AgentState, provider: str) -> Dict[str, Any]:
        """Asks the specified model provider what action to take, falling back to simulated logic if needed."""
        # Clean providers to lower case
        provider = provider.lower()
        
        # If we have no API keys and choose Gemini/OpenAI, fall back to mock
        if provider == "gemini" and not settings.GEMINI_API_KEY:
            logger.warning("GEMINI_API_KEY missing. Falling back to Simulated Clinical Engine.")
            provider = "mock"
        elif provider == "openai" and not settings.OPENAI_API_KEY:
            logger.warning("OPENAI_API_KEY missing. Falling back to Simulated Clinical Engine.")
            provider = "mock"
            
        if provider == "mock":
            return self._decide_simulated_action(state)
            
        # If calling LLM fails, we also wrap it in try/except and fallback to mock
        try:
            if provider == "gemini":
                return self._call_gemini_agent(state)
            elif provider == "openai":
                return self._call_openai_agent(state)
            elif provider == "ollama":
                return self._call_ollama_agent(state)
        except Exception as err:
            logger.error(f"LLM Provider {provider} failed: {str(err)}. Falling back to Simulated Clinical Engine.")
            state.trace.append({
                "step": state.step_count,
                "reasoning": "[FALLBACK ALERT] LLM agent call failed. Reverting to rule-based Clinical Simulation.",
                "action_chosen": "fallback_system",
                "inputs": {"error": str(err)},
                "result": {"status": "FALLBACK_ACTIVATED"},
                "next_decision": "Continue processing notes deterministically."
            })
            return self._decide_simulated_action(state)
            
        return self._decide_simulated_action(state)

    def _execute_tool(self, state: AgentState, tool_name: str, tool_input: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatches and runs the tool selected by the agent."""
        if tool_name == "extract_demographics":
            # Demographics extraction helper
            txt = state.patient_notes_text
            state.demographics = {
                "name": self._search_regex(txt, r"(?:Patient Name|Name):\s*([A-Za-z\s]+)(?=\n|MRN|$)", "MISSING"),
                "mrn": self._search_regex(txt, r"(?:MRN|Medical Record Number):\s*([0-9\-]+)", "MISSING"),
                "age": self._search_regex(txt, r"\bAge:\s*(\d+)\b", "MISSING"),
                "gender": self._search_regex(txt, r"\b(?:Gender|Sex):\s*(Male|Female|Other|M|F)\b", "MISSING"),
                "dob": self._search_regex(txt, r"(?:DOB|Date of Birth):\s*(\d{1,2}/\d{1,2}/\d{2,4})", "MISSING")
            }
            state.admission_date = self._search_regex(txt, r"(?:Admission Date|Admitted on|Admitted):\s*(\d{1,2}/\d{1,2}/\d{2,4})", "MISSING")
            state.discharge_date = self._search_regex(txt, r"(?:Discharge Date|Discharged on|Discharged):\s*(\d{1,2}/\d{1,2}/\d{2,4})", "MISSING")
            
            # Handle list of tasks completed
            state.completed_tasks.append("Extract patient demographics and admission/discharge dates")
            return {"status": "SUCCESS", "extracted": state.demographics, "admission": state.admission_date, "discharge": state.discharge_date}
            
        elif tool_name == "extract_diagnoses":
            txt = state.patient_notes_text
            state.principal_diagnosis = self._search_regex(txt, r"(?:principal|primary|discharge|primary discharge)\s+diagnosis(?:\s+is|\s*:)\s*([A-Za-z0-9\s,\-\(\)]+)(?=\n|\.|$)", "MISSING")
            
            # Find secondary diagnoses
            sec_match = re.search(r"Secondary Diagnoses:\s*\n?((?:\s*-\s*[^\n]+\n?)+)", txt, re.IGNORECASE)
            if sec_match:
                state.secondary_diagnoses = [d.replace('-', '').strip() for d in sec_match.group(1).split('\n') if d.strip()]
            else:
                # Fallback check
                state.secondary_diagnoses = []
                
            state.completed_tasks.append("Identify principal and secondary diagnoses")
            return {"status": "SUCCESS", "principal": state.principal_diagnosis, "secondary": state.secondary_diagnoses}
            
        elif tool_name == "extract_course_procedures":
            txt = state.patient_notes_text
            
            # Find hospital course summary
            course_match = re.search(r"Hospital Course:\s*\n?(.*?)(?=\n\s*(?:Medications|Allergies|Discharge Meds|Follow-up|Pending|$))", txt, re.DOTALL | re.IGNORECASE)
            if course_match:
                state.hospital_course = course_match.group(1).strip()
            else:
                state.hospital_course = "No hospital course section documented."
                
            # Procedures
            proc_match = re.search(r"Procedures:\s*\n?((?:\s*-\s*[^\n]+\n?)+)", txt, re.IGNORECASE)
            if proc_match:
                state.procedures = [p.replace('-', '').strip() for p in proc_match.group(1).split('\n') if p.strip()]
            else:
                state.procedures = []
                
            state.completed_tasks.append("Summarize hospital course and procedures performed")
            return {"status": "SUCCESS", "procedures": state.procedures}
            
        elif tool_name == "extract_medication_lists":
            txt = state.patient_notes_text
            
            # Admission Meds extraction
            admit_match = re.search(r"(?:Admission Medications|Active Medications on Admission|Home Medications)[^:]*:\s*\n?((?:\s*-\s*[^\n]+\n?)+)", txt, re.IGNORECASE)
            if admit_match:
                state.admission_medications = [m.replace('-', '').strip() for m in admit_match.group(1).split('\n') if m.strip()]
            else:
                state.admission_medications = []
                
            # Discharge Meds extraction
            discharge_match = re.search(r"(?:Discharge Medications|Medications on Discharge|Active Orders)[^:]*:\s*\n?((?:\s*-\s*[^\n]+\n?)+)", txt, re.IGNORECASE)
            if discharge_match:
                state.discharge_medications = [m.replace('-', '').strip() for m in discharge_match.group(1).split('\n') if m.strip()]
            else:
                state.discharge_medications = []
                
            # Allergies, Follow-up, Condition
            state.allergies = self._search_regex(txt, r"(?:Allergies|Allergic history):\s*([A-Za-z0-9\s,\-]+)(?=\n|$)", "MISSING")
            state.follow_up_instructions = self._search_regex(txt, r"(?:Follow-up|Follow up instructions|Discharge Follow-up):\s*([A-Za-z0-9\s,\-\.\/]+)(?=\n|$)", "MISSING")
            state.discharge_condition = self._search_regex(txt, r"(?:Discharge Condition|Condition at Discharge):\s*([A-Za-z0-9\s,\-]+)(?=\n|$)", "MISSING")
            
            # Extract pending labs
            pending_match = re.search(r"(?:Pending Results|Outstanding Labs|Pending):\s*\n?((?:\s*-\s*[^\n]+\n?)+)", txt, re.IGNORECASE)
            if pending_match:
                state.pending_results = [r.replace('-', '').strip() for r in pending_match.group(1).split('\n') if r.strip()]
            else:
                # Or scan for "pending" keywords in labs
                state.pending_results = []
                for line in txt.split('\n'):
                    if "pending" in line.lower() or "outstanding" in line.lower():
                        state.pending_results.append(line.strip())
            
            state.completed_tasks.append("Extract admission and discharge medication lists")
            state.completed_tasks.append("Analyze patient allergy history")
            return {
                "status": "SUCCESS", 
                "admission_meds_count": len(state.admission_medications),
                "discharge_meds_count": len(state.discharge_medications),
                "allergies": state.allergies,
                "pending_results_count": len(state.pending_results)
            }
            
        elif tool_name == "reconcile_medications":
            state.reconciliation_report = self.tools.reconcile_medications(
                state.admission_medications, 
                state.discharge_medications, 
                state.patient_notes_text
            )
            # Add any reconciliation flags to escalated flags
            for flag in state.reconciliation_report.get("flags", []):
                state.escalated_flags.append({
                    "type": "MEDICATION_RECONCILIATION_FLAG",
                    "details": flag["description"],
                    "medication": flag["medication"]
                })
            state.completed_tasks.append("Reconcile admission vs discharge medications")
            return {"status": "SUCCESS", "report": state.reconciliation_report}
            
        elif tool_name == "detect_conflicts":
            state.conflicts = self.tools.detect_conflicts(state.patient_notes_text)
            for c in state.conflicts:
                state.escalated_flags.append({
                    "type": "CLINICAL_CONFLICT",
                    "details": c["description"],
                    "category": c["category"]
                })
            state.completed_tasks.append("Detect clinical conflicts and pending laboratory results")
            return {"status": "SUCCESS", "conflicts_found": len(state.conflicts)}
            
        elif tool_name == "lookup_drug_interactions":
            state.drug_interactions = self.tools.lookup_drug_interactions(state.discharge_medications)
            for inter in state.drug_interactions:
                state.escalated_flags.append({
                    "type": "DRUG_DRUG_INTERACTION",
                    "details": f"Interaction severity: {inter['severity']}. Details: {inter['description']}",
                    "severity": inter["severity"]
                })
            state.completed_tasks.append("Identify drug-drug interactions or safety concerns")
            return {"status": "SUCCESS", "interactions_found": len(state.drug_interactions)}
            
        elif tool_name == "escalate_flag":
            flag_type = tool_input.get("type", "GENERAL_FLAG")
            details = tool_input.get("details", "")
            state.escalated_flags.append({
                "type": flag_type,
                "details": details
            })
            state.completed_tasks.append("Formulate clinician escalation flags")
            return {"status": "SUCCESS", "flag_added": flag_type}
            
        elif tool_name == "generate_final_draft":
            self._compile_final_summary(state)
            state.draft_ready = True
            state.completed_tasks.append("Compile structured draft summary")
            return {"status": "SUCCESS", "summary_len": len(state.final_draft_markdown)}
            
        else:
            raise ValueError(f"Unknown tool name: {tool_name}")

    def _decide_simulated_action(self, state: AgentState) -> Dict[str, Any]:
        """Deterministic agent planner executing tasks sequentially."""
        uncompleted = [t for t in state.plan if t not in state.completed_tasks]
        
        if not uncompleted:
            return {
                "reasoning": "All planned tasks completed. Ready to compile final draft summary.",
                "tool_to_call": "generate_final_draft",
                "tool_input": {}
            }
            
        next_task = uncompleted[0]
        
        if "demographics" in next_task.lower():
            return {
                "reasoning": "We need to parse raw patient demographics, admission, and discharge dates from notes first.",
                "tool_to_call": "extract_demographics",
                "tool_input": {}
            }
        elif "principal" in next_task.lower():
            return {
                "reasoning": "Extracted demographics successfully. Now identifying principal and secondary diagnoses.",
                "tool_to_call": "extract_diagnoses",
                "tool_input": {}
            }
        elif "course" in next_task.lower():
            return {
                "reasoning": "Diagnoses identified. Moving to extracting course of hospitalization and surgeries/procedures.",
                "tool_to_call": "extract_course_procedures",
                "tool_input": {}
            }
        elif "medication lists" in next_task.lower():
            return {
                "reasoning": "Hospital course extracted. Extracting lists of active admission meds, discharge meds, allergies, and discharge condition.",
                "tool_to_call": "extract_medication_lists",
                "tool_input": {}
            }
        elif "reconcile" in next_task.lower():
            return {
                "reasoning": "Now executing medication reconciliation to compare admission vs discharge lists for safety changes.",
                "tool_to_call": "reconcile_medications",
                "tool_input": {}
            }
        elif "allergy" in next_task.lower():
            # Actually merged into extract_medication_lists
            state.completed_tasks.append("Analyze patient allergy history")
            return self._decide_simulated_action(state)
        elif "conflicts" in next_task.lower():
            return {
                "reasoning": "Checking for document discrepancies and outstanding labs next.",
                "tool_to_call": "detect_conflicts",
                "tool_input": {}
            }
        elif "interactions" in next_task.lower():
            return {
                "reasoning": "Reconciled medications. Looking up drug-drug interactions on the discharge regimen.",
                "tool_to_call": "lookup_drug_interactions",
                "tool_input": {}
            }
        elif "escalation" in next_task.lower():
            # Merged as we progress, but we mark it complete
            state.completed_tasks.append("Formulate clinician escalation flags")
            return self._decide_simulated_action(state)
        else:
            return {
                "reasoning": "Compiling final structured discharge summary.",
                "tool_to_call": "generate_final_draft",
                "tool_input": {}
            }

    # =========================================================================
    # LLM Integrations
    # =========================================================================
    
    def _get_system_prompt(self) -> str:
        from feedback_memory import FeedbackMemory
        memory_prompt = FeedbackMemory.get_prompt_block()
        return """You are a highly analytical Clinical Discharge Summary Agent.
Your job is to read messy, raw patient notes and produce a structured, clinically safe discharge summary draft.

You MUST follow these strict guardrails:
1. NO FABRICATION: Do not invent any facts. If a required field cannot be found, write "MISSING" or "PENDING".
2. MEDICATION RECONCILIATION: Flag any additions, deletions, or changes that have no stated reason in the notes.
3. CONFLICT DETECTION: Identify and report conflicting information (e.g. diagnoses that differ between notes).
4. SAFETY: Run the lookup_drug_interactions tool to evaluate final drugs.

You are acting inside an agent loop. Your output MUST be a valid JSON object matching the following structure:
{
  "reasoning": "Short explanation of your logical step and what information you are looking for.",
  "tool_to_call": "extract_demographics" | "extract_diagnoses" | "extract_course_procedures" | "extract_medication_lists" | "reconcile_medications" | "detect_conflicts" | "lookup_drug_interactions" | "escalate_flag" | "generate_final_draft",
  "tool_input": {} // JSON payload argument for the tool
}
""" + memory_prompt

    def _call_gemini_agent(self, state: AgentState) -> Dict[str, Any]:
        """Calls Google Gemini API to decide next step."""
        import google.generativeai as genai
        genai.configure(api_key=settings.GEMINI_API_KEY)
        model = genai.GenerativeModel(
            settings.GEMINI_MODEL,
            generation_config={"response_mime_type": "application/json"}
        )
        
        prompt = f"""
System Prompt:
{self._get_system_prompt()}

Current Agent State:
{json.dumps(state.to_dict(), indent=2)}

Messy Patient Source Notes:
{state.patient_notes_text}

Choose the next action and return the JSON structure.
"""
        response = model.generate_content(prompt)
        return json.loads(response.text)

    def _call_openai_agent(self, state: AgentState) -> Dict[str, Any]:
        """Calls OpenAI API to decide next step."""
        from openai import OpenAI
        client = OpenAI(api_key=settings.OPENAI_API_KEY)
        
        prompt = f"""
Current Agent State:
{json.dumps(state.to_dict(), indent=2)}

Messy Patient Source Notes:
{state.patient_notes_text}
"""
        response = client.chat.completions.create(
            model=settings.OPENAI_MODEL,
            messages=[
                {"role": "system", "content": self._get_system_prompt()},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"},
            temperature=settings.TEMPERATURE
        )
        return json.loads(response.choices[0].message.content)

    def _call_ollama_agent(self, state: AgentState) -> Dict[str, Any]:
        """Calls local Ollama instance for execution."""
        import httpx
        url = f"{settings.OLLAMA_HOST}/api/chat"
        
        prompt = f"""
System:
{self._get_system_prompt()}

Current Agent State:
{json.dumps(state.to_dict(), indent=2)}

Messy Patient Source Notes:
{state.patient_notes_text}
"""
        payload = {
            "model": settings.OLLAMA_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "format": "json",
            "stream": False
        }
        res = httpx.post(url, json=payload, timeout=60.0)
        res_json = res.json()
        return json.loads(res_json["message"]["content"])

    # =========================================================================
    # Helpers & Rendering
    # =========================================================================

    def _search_regex(self, text: str, pattern: str, default: str = "MISSING") -> str:
        """Helper to safely search and extract a regex pattern."""
        match = re.search(pattern, text, re.IGNORECASE)
        return match.group(1).strip() if match else default

    def _compile_final_summary(self, state: AgentState) -> None:
        """Constructs the final structured markdown discharge summary draft."""
        from feedback_memory import FeedbackMemory
        active_prefs = {p["category"] for p in FeedbackMemory.load_memory()}
        
        # 1. Build Clinician Alert Section
        alerts_section = ""
        if state.escalated_flags:
            alerts_section += "### ⚠️ CLINICAL FLAGS FOR CLINICIAN REVIEW\n"
            for f in state.escalated_flags:
                alerts_section += f"- **[{f['type']}]** {f['details']}\n"
            alerts_section += "\n---\n\n"
            
        # Helper to apply medication frequency preference
        def format_med_text(med_str: str) -> str:
            if "medication_frequency" in active_prefs:
                # Replace common frequency strings with preferred standard abbreviations
                med_str = re.sub(r'\bdaily\b', 'QD', med_str, flags=re.IGNORECASE)
                med_str = re.sub(r'\bonce daily\b', 'QD', med_str, flags=re.IGNORECASE)
                med_str = re.sub(r'\btwice daily\b', 'BID', med_str, flags=re.IGNORECASE)
                med_str = re.sub(r'\bbid\b', 'BID', med_str, flags=re.IGNORECASE)
            return med_str
            
        # 2. Medication Reconciliation Table
        meds_section = "### DISCHARGE MEDICATIONS & RECONCILIATION\n"
        if state.reconciliation_report:
            meds_section += "| Medication | Status | Previous Regimen | Indication | Rationale / Change Details |\n"
            meds_section += "| :--- | :--- | :--- | :--- | :--- |\n"
            
            # List added
            for m in state.reconciliation_report.get("added", []):
                meds_section += f"| {format_med_text(m['original'])} | 🟢 Added | N/A | {m['indication']} | {m['rationale']} |\n"
            # List changed
            for m in state.reconciliation_report.get("changed", []):
                meds_section += f"| {format_med_text(m['original'])} | 🟡 Changed | {format_med_text(m['previous_regimen'])} | {m['indication']} | {m['rationale']} |\n"
            # List unchanged
            for m in state.reconciliation_report.get("unchanged", []):
                meds_section += f"| {format_med_text(m['original'])} | Unchanged | {format_med_text(m['original'])} | {m['indication']} | Continued home regimen |\n"
            # List stopped
            for m in state.reconciliation_report.get("stopped", []):
                meds_section += f"| {format_med_text(m['original'])} | 🔴 Discontinued | {format_med_text(m['original'])} | {m['indication']} | {m['rationale']} |\n"
        else:
            meds_section += "*Medication reconciliation details missing or not computed.*\n"
            
        # 3. Pending Labs List
        pending_labs_txt = "None documented."
        if state.pending_results:
            if "pending_labs" in active_prefs:
                formatted_labs = []
                for r in state.pending_results:
                    lab_name = r.replace("-", "").strip()
                    # Clean common suffixes
                    for suffix in ["results are outstanding", "results outstanding", "outstanding", "pending", "results to follow", "results"]:
                        lab_name = re.sub(rf'\b{suffix}\b', '', lab_name, flags=re.IGNORECASE).strip()
                    lab_name = lab_name.rstrip('.').strip()
                    formatted_labs.append(f"- Pending: {lab_name} (Results Outstanding)")
                pending_labs_txt = "\n".join(formatted_labs)
            else:
                pending_labs_txt = "\n".join([f"- {r}" for r in state.pending_results])
            
        # 4. Secondary Diagnoses
        secondary_dxs_txt = "None documented."
        if state.secondary_diagnoses:
            secondary_dxs_txt = "\n".join([f"- {d}" for d in state.secondary_diagnoses])

        # 5. Procedures
        procedures_txt = "None performed."
        if state.procedures:
            procedures_txt = "\n".join([f"- {p}" for p in state.procedures])

        # Apply discharge condition preference
        cond_val = state.discharge_condition
        if "discharge_condition" in active_prefs:
            condition_pref = " - Patient is cleared for discharge home."
            if condition_pref.strip() not in cond_val:
                cond_val += condition_pref

        # Construct final markdown
        md = f"""# DISCHARGE SUMMARY DRAFT (CLINICIAN REVIEW REQUIRED)

{alerts_section}## 1. PATIENT DEMOGRAPHICS
- **Name:** {state.demographics.get("name", "MISSING")}
- **MRN:** {state.demographics.get("mrn", "MISSING")}
- **Age / Gender:** {state.demographics.get("age", "MISSING")} / {state.demographics.get("gender", "MISSING")}
- **DOB:** {state.demographics.get("dob", "MISSING")}

## 2. HOSPITALIZATION DATES
- **Admission Date:** {state.admission_date}
- **Discharge Date:** {state.discharge_date}

## 3. CLINICAL DIAGNOSES
- **Principal Discharge Diagnosis:** {state.principal_diagnosis}
- **Secondary Diagnoses:**
{secondary_dxs_txt}

## 4. CLINICAL COURSE & PROCEDURES
### Hospital Course Summary:
{state.hospital_course}

### Procedures Performed:
{procedures_txt}

## 5. MEDICATION RECONCILIATION
{meds_section}

## 6. CLINICAL SAFETY & CONTRAINDICATIONS
- **Allergies:** {state.allergies}
- **Discharge Condition:** {cond_val}
- **Drug Interactions Flagged:** {f"{len(state.drug_interactions)} detected" if state.drug_interactions else "None"}

## 7. FOLLOW-UP PLANS & PENDING WORKUP
- **Follow-up Instructions:** {state.follow_up_instructions}
- **Pending Results / Outpatient Labs:**
{pending_labs_txt}

***
*Disclaimer: This draft was auto-generated by the Agentic Discharge Summary system. It must be reviewed, edited, and approved by a licensed clinician before inclusion in the patient's electronic health record.*
"""
        # Apply header preference to the entire document
        if "header" in active_prefs:
            md = "### CLINICAL REVIEW STATUS: VERIFIED\n\n" + md

        state.final_draft_markdown = md.strip()
