import json
import os
from agent_engine import ClinicalAgent
from doctor_sim import SimulatedDoctor
from edit_metrics import EditMetrics
from feedback_memory import FeedbackMemory

# Mock dataset of 5 sequential patient notes
MOCK_PATIENTS = [
    {
        "name": "John Doe",
        "text": """
        Patient Name: John Doe
        MRN: 120-450-800
        Admission Date: 05/10/2026
        Discharge Date: 05/14/2026
        Primary diagnosis is Acute Appendicitis.
        Home Medications:
        - Lisinopril 10mg PO daily
        - Metformin 500mg PO twice daily
        Discharge Medications:
        - Lisinopril 20mg PO daily
        Allergies: Penicillin
        Discharge Condition: Stable
        Follow-up: Follow up with PCP in 1 week
        Pending Results: Blood culture results are outstanding.
        """
    },
    {
        "name": "Jane Smith",
        "text": """
        Patient Name: Jane Smith
        MRN: 120-450-801
        Admission Date: 05/11/2026
        Discharge Date: 05/15/2026
        Primary diagnosis is Lobar Pneumonia.
        Home Medications:
        - Albuterol 90mcg inhaled q4h
        Discharge Medications:
        - Albuterol 90mcg inhaled q4h
        - Amoxicillin 500mg PO daily
        Allergies: None
        Discharge Condition: Improved
        Follow-up: Follow up with Pulmonologist in 2 weeks
        Pending Results: Sputum culture results are outstanding.
        """
    },
    {
        "name": "Robert Johnson",
        "text": """
        Patient Name: Robert Johnson
        MRN: 120-450-802
        Admission Date: 05/12/2026
        Discharge Date: 05/16/2026
        Primary diagnosis is Congestive Heart Failure.
        Home Medications:
        - Furosemide 40mg PO daily
        Discharge Medications:
        - Furosemide 80mg PO daily
        Allergies: Sulfa
        Discharge Condition: Stable
        Follow-up: Follow up with Cardiology in 1 week
        Pending Results: Renal panel results are outstanding.
        """
    },
    {
        "name": "Emily Davis",
        "text": """
        Patient Name: Emily Davis
        MRN: 120-450-803
        Admission Date: 05/13/2026
        Discharge Date: 05/17/2026
        Primary diagnosis is Urinary Tract Infection.
        Home Medications:
        - Estrogen 0.5mg topical daily
        Discharge Medications:
        - Estrogen 0.5mg topical daily
        - Ciprofloxacin 250mg PO twice daily
        Allergies: Ciprofloxacin (mild hives)
        Discharge Condition: Resolved
        Follow-up: Follow up with OBGYN in 1 month
        Pending Results: Urine culture results are outstanding.
        """
    },
    {
        "name": "Michael Brown",
        "text": """
        Patient Name: Michael Brown
        MRN: 120-450-804
        Admission Date: 05/14/2026
        Discharge Date: 05/18/2026
        Primary diagnosis is Acute Cholecystitis.
        Home Medications:
        - Atorvastatin 20mg PO daily
        Discharge Medications:
        - Atorvastatin 20mg PO daily
        - Metronidazole 500mg PO daily
        Allergies: None
        Discharge Condition: Fair
        Follow-up: Follow up with General Surgery in 2 weeks
        Pending Results: Liver function test results are outstanding.
        """
    }
]

def run_evaluation_loop() -> list[dict]:
    """Runs the sequential learning loop and logs edit performance improvements."""
    # Reset memory database to start a fresh learning curve
    FeedbackMemory.clear_memory()
    
    agent = ClinicalAgent()
    doctor = SimulatedDoctor()
    
    results = []
    
    print("=============================================================")
    print("              STARTING CLINICAL LEARNING SIMULATION          ")
    print("=============================================================")
    
    for idx, patient in enumerate(MOCK_PATIENTS):
        iteration = idx + 1
        print(f"\n[*] Processing Patient {iteration}/5: {patient['name']}")
        
        # 1. Run Agent on raw notes to generate draft
        # The agent will automatically inject the current feedback_memory.json preferences
        state = agent.run(patient["text"], provider="mock")
        draft_text = state.final_draft_markdown
        
        # 2. Simulated Doctor reviews and edits the draft based on consistent policy
        edited_text = doctor.review_draft(draft_text)
        
        # 3. Calculate distance and reward metrics
        metrics = EditMetrics.compute_metrics(draft_text, edited_text)
        print(f"    - Levenshtein Distance:    {metrics['levenshtein_distance']}")
        print(f"    - Normalized Edit Distance: {metrics['normalized_edit_distance']:.4f}")
        print(f"    - Reward (1.0 is max):     {metrics['reward']:.4f}")
        
        # 4. Agent learns from the edits, updating memory database for the next runs
        learned = FeedbackMemory.learn_from_edit(draft_text, edited_text)
        print(f"    - Active style rules in memory: {len(learned)}")
        
        results.append({
            "iteration": iteration,
            "patient_name": patient["name"],
            "levenshtein_distance": metrics["levenshtein_distance"],
            "normalized_edit_distance": metrics["normalized_edit_distance"],
            "reward": metrics["reward"],
            "active_rules_count": len(learned)
        })
        
    # Save results to disk
    output_file = "learning_results.json"
    try:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\n[+] Learning results written to: {output_file}")
    except Exception as e:
        print(f"[-] Error writing learning results: {str(e)}")
        
    return results

if __name__ == "__main__":
    run_evaluation_loop()
