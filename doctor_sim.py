import re

class SimulatedDoctor:
    """Simulates a clinician reviewer who applies a consistent, hidden editing policy to drafts."""

    def __init__(self):
        # Hidden preferences/policy configuration
        self.verified_header = "### CLINICAL REVIEW STATUS: VERIFIED\n\n"
        self.condition_preference = " - Patient is cleared for discharge home."
        
    def review_draft(self, draft_text: str) -> str:
        """Applies the doctor's editing policy to the draft markdown text."""
        edited = draft_text
        
        # Policy 1: Header requirement
        if not edited.startswith("### CLINICAL REVIEW STATUS: VERIFIED"):
            # If the draft starts with a title like # DISCHARGE SUMMARY DRAFT
            # insert the status header right below the title or at the very top
            edited = self.verified_header + edited
            
        # Policy 2: Abbreviation preference (daily -> QD) in medication table
        # We find lines in the medication table and replace "daily" with "QD"
        lines = edited.split('\n')
        for i, line in enumerate(lines):
            # If it's a table row or a list item containing medication details
            if ("|" in line or line.strip().startswith("-")) and ("mg" in line or "daily" in line.lower() or "twice daily" in line.lower()):
                # Replace daily with QD
                line_updated = re.sub(r'\bdaily\b', 'QD', line, flags=re.IGNORECASE)
                line_updated = re.sub(r'\bonce daily\b', 'QD', line_updated, flags=re.IGNORECASE)
                # Replace twice daily or bid with BID
                line_updated = re.sub(r'\btwice daily\b', 'BID', line_updated, flags=re.IGNORECASE)
                line_updated = re.sub(r'\bbid\b', 'BID', line_updated, flags=re.IGNORECASE)
                lines[i] = line_updated
        edited = '\n'.join(lines)
        
        # Policy 3: Enforce specific Discharge Condition language
        # Match the line starting with "- **Discharge Condition:** [anything]"
        cond_match = re.search(r"(-\s*\*\*Discharge Condition:\*\*\s*)([^\n]+)", edited, re.IGNORECASE)
        if cond_match:
            original_cond_line = cond_match.group(0)
            cond_prefix = cond_match.group(1)
            cond_val = cond_match.group(2).strip()
            
            # If our preferred clearance text isn't in it, append it
            if self.condition_preference.strip() not in cond_val:
                updated_cond_line = f"{cond_prefix}{cond_val}{self.condition_preference}"
                edited = edited.replace(original_cond_line, updated_cond_line)
                
        # Policy 4: Format pending results in a structured way
        # Look for the section "## 7. FOLLOW-UP PLANS & PENDING WORKUP"
        # and find any pending lines like "- Blood culture results are outstanding."
        # or "- Blood culture pending" and convert to "- Pending: Blood culture (Results Outstanding)"
        lines = edited.split('\n')
        in_followup_section = False
        for i, line in enumerate(lines):
            if "## 7. FOLLOW-UP PLANS" in line:
                in_followup_section = True
            elif line.startswith("## ") and in_followup_section:
                # hit next section, stop
                in_followup_section = False
                
            if in_followup_section and line.strip().startswith("-"):
                # If the line mentions "pending" or "outstanding" or "results to follow"
                lower_line = line.lower()
                if "pending" in lower_line or "outstanding" in lower_line or "results to follow" in lower_line:
                    # Extract the lab name if possible
                    # E.g. "- Blood culture results are outstanding." -> "Blood culture"
                    # E.g. "- Blood culture pending" -> "Blood culture"
                    lab_name = line.replace("-", "").strip()
                    # Clean common suffixes
                    for suffix in ["results are outstanding", "results outstanding", "outstanding", "pending", "results to follow", "results"]:
                        lab_name = re.sub(rf'\b{suffix}\b', '', lab_name, flags=re.IGNORECASE).strip()
                    lab_name = lab_name.rstrip('.').strip()
                    
                    if lab_name:
                        lines[i] = f"- Pending: {lab_name} (Results Outstanding)"
        edited = '\n'.join(lines)
        
        return edited
