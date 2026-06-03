import unittest
from tools import ClinicalTools
from agent_engine import ClinicalAgent, AgentState
from config import settings

class TestClinicalAgent(unittest.TestCase):

    def test_medication_reconciliation(self):
        # Sample admission and discharge lists
        admission_meds = [
            "Lisinopril 10mg PO daily",
            "Aspirin 81mg PO daily",
            "Metformin 500mg PO BID"
        ]
        discharge_meds = [
            "Lisinopril 20mg PO daily", # Dose changed
            "Aspirin 81mg PO daily",    # Unchanged
            "Atorvastatin 40mg PO daily at bedtime for hyperlipidemia" # Added (with reason)
            # Metformin stopped (no reason)
        ]
        
        # We simulate progress notes text mentioning rationale for lisinopril but NOT for metformin stop
        notes_text = "Lisinopril dose was increased to 20mg due to elevated blood pressure."
        
        report = ClinicalTools.reconcile_medications(admission_meds, discharge_meds, notes_text)
        
        # Assert changed detection
        self.assertEqual(len(report["changed"]), 1)
        self.assertEqual(report["changed"][0]["name"].lower(), "lisinopril")
        self.assertIn("increased", report["changed"][0]["rationale"])
        
        # Assert added detection
        self.assertEqual(len(report["added"]), 1)
        self.assertEqual(report["added"][0]["name"].lower(), "atorvastatin")
        
        # Assert stopped detection
        self.assertEqual(len(report["stopped"]), 1)
        self.assertEqual(report["stopped"][0]["name"].lower(), "metformin")
        # Metformin stopped reason should be flagged as missing
        self.assertEqual(report["stopped"][0]["rationale"], "No reason documented in source notes.")
        
        # Assert flags raised
        flags = report["flags"]
        flag_types = [f["type"] for f in flags]
        self.assertIn("STOPPED_WITHOUT_RATIONALE", flag_types)
        # Atorvastatin has 'for hyperlipidemia' in med string which is parsed as indication, but not in progress notes.
        # Check if Atorvastatin got flagged for no start reason in progress notes
        self.assertIn("ADDED_WITHOUT_RATIONALE", flag_types)

    def test_drug_interaction_lookup(self):
        # Metformin and contrast, spironolactone and potassium chloride
        meds = [
            "Spironolactone 25mg PO daily",
            "Potassium Chloride 20mEq PO daily",
            "Aspirin 81mg PO daily"
        ]
        
        interactions = ClinicalTools.lookup_drug_interactions(meds)
        self.assertEqual(len(interactions), 1)
        self.assertEqual(interactions[0]["severity"], "CRITICAL")
        self.assertIn("spironolactone", interactions[0]["medications"][0].lower() + interactions[0]["medications"][1].lower())
        self.assertIn("potassium", interactions[0]["medications"][0].lower() + interactions[0]["medications"][1].lower())

    def test_conflict_detection(self):
        # Text containing different discharge diagnoses
        conflict_text = """
        Admission Note: Primary diagnosis is Acute Appendicitis.
        Discharge Note: Primary discharge diagnosis: Acute Cholecystitis.
        Discharge Date: 05/14/2026.
        Later in note: Discharged on 05/16/2026 in stable condition.
        """
        
        conflicts = ClinicalTools.detect_conflicts(conflict_text)
        categories = [c["category"] for c in conflicts]
        
        self.assertIn("DIAGNOSIS_CONFLICT", categories)
        self.assertIn("DATE_CONFLICT", categories)
        
        # Confirm description details contain conflicting values
        diag_conflict = [c for c in conflicts if c["category"] == "DIAGNOSIS_CONFLICT"][0]
        self.assertIn("Appendicitis", "".join(diag_conflict["evidence"]))
        self.assertIn("Cholecystitis", "".join(diag_conflict["evidence"]))

    def test_no_fabrication_guardrail(self):
        # Very short text missing critical demographic information
        incomplete_text = """
        Patient is a 45-year-old male admitted on 05/10/2026.
        Principal Diagnosis: Pneumonia.
        Hospital Course: Treatment with IV antibiotics completed.
        Medications:
        - Lisinopril 10mg daily
        """
        
        agent = ClinicalAgent()
        state = agent.run(incomplete_text, provider="mock")
        
        # Check that missing DOB, Name, MRN, and Discharge Date are explicitly preserved as "MISSING" or "PENDING"
        self.assertEqual(state.demographics.get("name"), "MISSING")
        self.assertEqual(state.demographics.get("dob"), "MISSING")
        self.assertEqual(state.demographics.get("mrn"), "MISSING")
        self.assertEqual(state.discharge_date, "MISSING")
        self.assertEqual(state.allergies, "MISSING")
        self.assertEqual(state.discharge_condition, "MISSING")
        
        # Verify markdown draft includes "MISSING" placeholders
        self.assertIn("- **Name:** MISSING", state.final_draft_markdown)
        self.assertIn("- **DOB:** MISSING", state.final_draft_markdown)

    def test_hard_step_iteration_limit(self):
        # Set max steps to very low number (e.g. 2)
        settings.MAX_STEPS = 2
        
        test_text = "Name: John Doe. Admitted: 05/10/2026."
        agent = ClinicalAgent()
        state = agent.run(test_text, provider="mock")
        
        # Iteration count should not exceed settings.MAX_STEPS
        self.assertLessEqual(state.step_count, 2)
        
        # A flag should be raised alerting the limit was reached
        flag_types = [f["type"] for f in state.escalated_flags]
        self.assertIn("ITERATION_LIMIT_REACHED", flag_types)

    def test_learning_loop(self):
        from edit_metrics import EditMetrics
        from doctor_sim import SimulatedDoctor
        from feedback_memory import FeedbackMemory
        
        FeedbackMemory.clear_memory()
        
        # Test Levenshtein distance
        dist = EditMetrics.calculate_levenshtein("Hello", "Hello World")
        self.assertEqual(dist, 6)
        
        metrics = EditMetrics.compute_metrics("Hello", "Hello World")
        self.assertAlmostEqual(metrics["reward"], 5/11) # 1 - 6/11 = 5/11
        
        # Test Simulated Doctor Review policies
        draft = """
# DISCHARGE SUMMARY DRAFT
- **Discharge Condition:** Stable
- Pending Results:
- Blood culture pending
- Medications: Lisinopril 10mg PO daily
"""
        doctor = SimulatedDoctor()
        edited = doctor.review_draft(draft)
        
        # Assert doctor policies are correctly applied
        self.assertTrue(edited.startswith("### CLINICAL REVIEW STATUS: VERIFIED"))
        self.assertIn("QD", edited)
        self.assertIn("cleared for discharge home", edited)
        self.assertIn("Pending: Blood culture (Results Outstanding)", edited)
        
        # Test Feedback Memory learning and preference extraction
        FeedbackMemory.learn_from_edit(draft, edited)
        prefs = FeedbackMemory.load_memory()
        categories = {p["category"] for p in prefs}
        self.assertIn("header", categories)
        self.assertIn("medication_frequency", categories)
        self.assertIn("discharge_condition", categories)
        self.assertIn("pending_labs", categories)
        
        # Reset memory after test run
        FeedbackMemory.clear_memory()

if __name__ == "__main__":
    unittest.main()
