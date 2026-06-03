import streamlit as st
import json
import os
from pdf_parser import PDFParser
from agent_engine import ClinicalAgent, AgentState
from config import settings

# Set page configuration
st.set_page_config(
    page_title="Agentic Clinical Discharge Summary Dashboard",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium, modern aesthetics
CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Main Background & Cards */
    .stApp {
        background-color: #0f172a;
        color: #f8fafc;
    }
    
    div[data-testid="stSidebar"] {
        background-color: #1e293b;
        border-right: 1px solid #334155;
    }
    
    /* Header Gradient */
    .header-container {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        padding: 2.5rem;
        border-radius: 16px;
        border: 1px solid #334155;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1), 0 2px 4px -2px rgb(0 0 0 / 0.1);
    }
    
    .header-title {
        background: linear-gradient(90deg, #60a5fa 0%, #a78bfa 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.5rem;
        margin-bottom: 0.5rem;
    }
    
    .header-subtitle {
        color: #94a3b8;
        font-size: 1.1rem;
        font-weight: 400;
    }
    
    /* Cards for Alerts and Information */
    .clinical-card {
        background-color: #1e293b;
        border-radius: 12px;
        padding: 1.5rem;
        border: 1px solid #334155;
        margin-bottom: 1rem;
        box-shadow: 0 10px 15px -3px rgb(0 0 0 / 0.1);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .clinical-card:hover {
        transform: translateY(-2px);
        border-color: #475569;
    }
    
    /* Custom colored alerts */
    .alert-critical {
        border-left: 5px solid #ef4444;
        background-color: rgba(239, 68, 68, 0.05);
    }
    .alert-high {
        border-left: 5px solid #f97316;
        background-color: rgba(249, 115, 22, 0.05);
    }
    .alert-warning {
        border-left: 5px solid #f59e0b;
        background-color: rgba(245, 158, 11, 0.05);
    }
    .alert-info {
        border-left: 5px solid #3b82f6;
        background-color: rgba(59, 130, 246, 0.05);
    }
    
    /* Interactive Step Progress Card */
    .step-card {
        background-color: #0f172a;
        border-radius: 8px;
        padding: 1rem;
        border: 1px solid #334155;
        margin-bottom: 0.8rem;
    }
    
    .step-header {
        font-weight: 600;
        font-size: 0.95rem;
        color: #38bdf8;
        display: flex;
        justify-content: space-between;
    }
    
    .step-detail {
        font-size: 0.85rem;
        color: #cbd5e1;
        margin-top: 0.4rem;
        line-height: 1.4;
    }
    
    /* Custom button aesthetics */
    div.stButton > button {
        background: linear-gradient(90deg, #2563eb 0%, #7c3aed 100%) !important;
        color: white !important;
        font-weight: 600 !important;
        border: none !important;
        padding: 0.75rem 2rem !important;
        border-radius: 8px !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 6px -1px rgba(37, 99, 235, 0.3) !important;
    }
    div.stButton > button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 10px 15px -3px rgba(37, 99, 235, 0.5) !important;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Application Header
st.markdown("""
<div class="header-container">
    <div class="header-title">🩺 Agentic Clinical Discharge Summary System</div>
    <div class="header-subtitle">Clinical-grade automated draft generation, medication reconciliation, and safety audit pipeline.</div>
</div>
""", unsafe_allow_html=True)

# Sidebar Configuration
st.sidebar.markdown("### ⚙️ Engine Configurations")

# LLM choice
provider = st.sidebar.selectbox(
    "Select Model Provider",
    ["Mock (Simulated Clinical Engine)", "Gemini", "OpenAI", "Ollama"],
    index=0
)

# Convert UI name to config name
provider_map = {
    "Mock (Simulated Clinical Engine)": "mock",
    "Gemini": "gemini",
    "OpenAI": "openai",
    "Ollama": "ollama"
}
provider_key = provider_map[provider]

# Key inputs
if provider_key == "gemini":
    gemini_key = st.sidebar.text_input("Gemini API Key", type="password", value=settings.GEMINI_API_KEY or "")
    if gemini_key:
        settings.GEMINI_API_KEY = gemini_key
    st.sidebar.info("Model: `gemini-1.5-flash`")
elif provider_key == "openai":
    openai_key = st.sidebar.text_input("OpenAI API Key", type="password", value=settings.OPENAI_API_KEY or "")
    if openai_key:
        settings.OPENAI_API_KEY = openai_key
    st.sidebar.info("Model: `gpt-4o-mini`")
elif provider_key == "ollama":
    st.sidebar.info("Ollama Host: `http://localhost:11434`\nModel: `llama3` (Ensure Ollama is running)")

# Hard loop limit config
max_steps = st.sidebar.slider("Hard Step Iteration Cap", min_value=5, max_value=20, value=settings.MAX_STEPS)
settings.MAX_STEPS = max_steps

st.sidebar.markdown("---")
st.sidebar.markdown("### 📂 Document Source")

# Choose input method
source_method = st.sidebar.radio("Load Patient Source Document:", ["Use Sample Patient Note", "Upload Note File"])

source_notes_text = ""
selected_filename = ""

if source_method == "Use Sample Patient Note":
    # Present a selection of sample files in the workspace
    samples = []
    if os.path.exists("sample_patient.txt"):
        samples.append("sample_patient.txt")
    if os.path.exists("patient_2.pdf"):
        samples.append("patient_2.pdf")
        
    if samples:
        selected_filename = st.sidebar.selectbox("Select Sample Note:", samples)
        st.sidebar.success(f"Selected: `{selected_filename}`")
    else:
        st.sidebar.warning("No sample files found in workspace.")
else:
    uploaded_file = st.sidebar.file_uploader("Upload Patient Note (PDF or TXT)", type=["pdf", "txt"])
    if uploaded_file:
        selected_filename = uploaded_file.name
        # Write to temporary file for PDFParser to read
        with open(uploaded_file.name, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.sidebar.success(f"Uploaded: {uploaded_file.name}")

# Logic to parse the selected file
if selected_filename:
    try:
        pdf_parser = PDFParser()
        source_notes_text = pdf_parser.extract_text_from_pdf(selected_filename)
        st.sidebar.info(f"Ingested {len(source_notes_text)} characters from document.")
    except Exception as e:
        st.sidebar.error(f"Error parsing PDF: {str(e)}")

# Primary Application Actions
if not source_notes_text:
    st.info("👈 Please upload a PDF patient note or verify the sample note in the sidebar to begin.")
else:
    st.markdown("### 🩺 Source Note Preview")
    with st.expander("📄 Show Extracted Raw Note Text", expanded=False):
        st.text_area("Extracted Plain Text", value=source_notes_text, height=250, disabled=True)
        
    generate_btn = st.button("🚀 Run Discharge Summary Agent Loop")
    
    if generate_btn or "agent_state" in st.session_state:
        # Check if we need to run or retrieve from session
        if generate_btn or "agent_state" not in st.session_state:
            with st.spinner("Executing Agent loop: Planning, parsing notes, reconciling meds, and checking interactions..."):
                agent = ClinicalAgent()
                # Run the agent
                agent_state = agent.run(source_notes_text, provider=provider_key)
                st.session_state.agent_state = agent_state
        else:
            agent_state = st.session_state.agent_state
            
        st.success(f"Agent finished in {agent_state.step_count} steps.")
        
        # Dashboard Content
        # Three tabs: Summary Draft, Safety & Reconciliation, Agent Step-by-Step Trace
        tab1, tab2, tab3 = st.tabs([
            "📋 1. Discharge Summary Draft", 
            "⚠️ 2. Medication Reconciliation & Safety Alerts", 
            "🔄 3. Agent Execution Trace"
        ])
        
        with tab1:
            st.markdown("### 📝 Structured discharge summary draft")
            st.info("💡 You can edit this generated draft summary directly in the box below before exporting.")
            
            # Let the clinician edit the summary draft
            edited_summary = st.text_area(
                "Clinician Editor", 
                value=agent_state.final_draft_markdown, 
                height=600
            )
            
            # Action button for download
            st.download_button(
                label="💾 Download Finalized Summary (.md)",
                data=edited_summary,
                file_name=f"discharge_summary_{agent_state.demographics.get('mrn', 'unknown')}.md",
                mime="text/markdown"
            )
            
        with tab2:
            st.markdown("### ⚠️ Clinical Warnings & Reconciliations")
            
            # Column 1: Escalation flags & Drug Interactions, Column 2: Medication Reconciliation Table
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.markdown("#### 🚨 Clinician Escalation Flags")
                if not agent_state.escalated_flags:
                    st.success("✅ No critical clinical flags raised.")
                else:
                    for f in agent_state.escalated_flags:
                        severity = "alert-critical" if f["type"] in ["DRUG_DRUG_INTERACTION", "TOOL_FAILURE"] else "alert-warning"
                        st.markdown(f"""
                        <div class="clinical-card {severity}">
                            <strong>[{f['type']}]</strong><br/>
                            {f['details']}
                        </div>
                        """, unsafe_allow_html=True)
                        
                st.markdown("#### 💊 Identified Drug-Drug Interactions")
                if not agent_state.drug_interactions:
                    st.success("✅ No potential drug interactions identified.")
                else:
                    for inter in agent_state.drug_interactions:
                        st.markdown(f"""
                        <div class="clinical-card alert-critical">
                            <strong>{inter['severity']} INTERACTION:</strong><br/>
                            Meds: {", ".join(inter['medications'])}<br/>
                            <em>{inter['description']}</em>
                        </div>
                        """, unsafe_allow_html=True)
                        
            with col2:
                st.markdown("#### 📝 Medication Reconciliation Detail")
                if not agent_state.reconciliation_report:
                    st.warning("Medication reconciliation report not generated.")
                else:
                    report = agent_state.reconciliation_report
                    
                    # Section for Added meds
                    if report.get("added"):
                        st.markdown("##### 🟢 Added Medications")
                        for m in report["added"]:
                            flagged = "border-left: 4px solid #ef4444; background: rgba(239, 68, 68, 0.05);" if "No reason" in m["rationale"] else ""
                            st.markdown(f"""
                            <div class="clinical-card" style="{flagged} padding: 0.8rem; margin-bottom: 0.5rem;">
                                <strong>{m['original']}</strong><br/>
                                <span style="font-size: 0.85rem; color:#94a3b8;">Indication: {m['indication']}</span><br/>
                                <span style="font-size: 0.85rem; color:#60a5fa;">Rationale: {m['rationale']}</span>
                            </div>
                            """, unsafe_allow_html=True)
                            
                    # Section for Changed meds
                    if report.get("changed"):
                        st.markdown("##### 🟡 Changed Medications")
                        for m in report["changed"]:
                            flagged = "border-left: 4px solid #ef4444; background: rgba(239, 68, 68, 0.05);" if "No reason" in m["rationale"] else ""
                            st.markdown(f"""
                            <div class="clinical-card" style="{flagged} padding: 0.8rem; margin-bottom: 0.5rem;">
                                <strong>{m['original']}</strong><br/>
                                <span style="font-size: 0.85rem; color:#94a3b8;">Previous: {m['previous_regimen']}</span><br/>
                                <span style="font-size: 0.85rem; color:#60a5fa;">Rationale: {m['rationale']}</span>
                            </div>
                            """, unsafe_allow_html=True)
                            
                    # Section for Stopped meds
                    if report.get("stopped"):
                        st.markdown("##### 🔴 Stopped Medications")
                        for m in report["stopped"]:
                            flagged = "border-left: 4px solid #ef4444; background: rgba(239, 68, 68, 0.05);" if "No reason" in m["rationale"] else ""
                            st.markdown(f"""
                            <div class="clinical-card" style="{flagged} padding: 0.8rem; margin-bottom: 0.5rem;">
                                <strong>{m['original']}</strong><br/>
                                <span style="font-size: 0.85rem; color:#94a3b8;">Discontinued</span><br/>
                                <span style="font-size: 0.85rem; color:#f87171;">Reason: {m['rationale']}</span>
                            </div>
                            """, unsafe_allow_html=True)
                            
                    # Section for Unchanged
                    if report.get("unchanged"):
                        with st.expander("🟢 Continued Home Medications (Unchanged)", expanded=False):
                            for m in report["unchanged"]:
                                st.markdown(f"- {m['original']}")
                                
        with tab3:
            st.markdown("### 🔄 Agent Reasoning & Action Trace Log")
            st.info("Trace details showing every step: reasoning, planning adjustments, tools invoked, and output parameters.")
            
            for step in agent_state.trace:
                action_color = "#f59e0b" if "extract" in step["action_chosen"] else "#10b981"
                st.markdown(f"""
                <div class="step-card">
                    <div class="step-header">
                        <span>Step {step['step']}: {step['action_chosen'].replace('_', ' ').capitalize()}</span>
                        <span style="color: {action_color};">Action: {step['action_chosen']}</span>
                    </div>
                    <div class="step-detail">
                        <strong>Reasoning:</strong> {step['reasoning']}<br/>
                        <strong>Inputs:</strong> <code>{json.dumps(step['inputs'])}</code><br/>
                        <strong>Result Status:</strong> {step['result'].get('status', 'SUCCESS')}
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Expandable results
                with st.expander(f"👁️ View Step {step['step']} Result Details", expanded=False):
                    st.json(step["result"])
