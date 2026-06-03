import json
import os
from typing import Dict, List, Any

MEMORY_FILE = "feedback_memory.json"

class FeedbackMemory:
    """Manages the stateful database of clinician style preferences learned from past corrections."""
    
    @staticmethod
    def load_memory() -> List[Dict[str, str]]:
        """Loads learned preferences from disk."""
        if not os.path.exists(MEMORY_FILE):
            return []
        try:
            with open(MEMORY_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return []

    @staticmethod
    def save_memory(preferences: List[Dict[str, str]]) -> None:
        """Saves preferences to disk."""
        try:
            with open(MEMORY_FILE, 'w', encoding='utf-8') as f:
                json.dump(preferences, f, indent=2)
        except Exception as e:
            print(f"Error saving feedback memory: {str(e)}")

    @classmethod
    def clear_memory(cls) -> None:
        """Clears all learned preferences to reset the training loop."""
        cls.save_memory([])

    @classmethod
    def learn_from_edit(cls, draft: str, edited: str) -> List[Dict[str, str]]:
        """
        Analyzes the changes between the draft and corrected version to extract
        specific clinician style preferences and adds them to memory.
        """
        preferences = cls.load_memory()
        existing_categories = {p["category"] for p in preferences}
        
        # 1. Check if verified header was added
        if "### CLINICAL REVIEW STATUS: VERIFIED" in edited and "### CLINICAL REVIEW STATUS: VERIFIED" not in draft:
            if "header" not in existing_categories:
                preferences.append({
                    "category": "header",
                    "rule": "Insert '### CLINICAL REVIEW STATUS: VERIFIED' on its own line at the very top (first line) of the document, preceding all other content."
                })
                
        # 2. Check if daily was abbreviated to QD
        if "QD" in edited and "QD" not in draft and ("daily" in draft.lower() or "once daily" in draft.lower()):
            if "medication_frequency" not in existing_categories:
                preferences.append({
                    "category": "medication_frequency",
                    "rule": "In medication lists or tables, always abbreviate frequency terms: rewrite 'daily' or 'once daily' to 'QD', and rewrite 'twice daily' or 'bid' to 'BID'."
                })
                
        # 3. Check if discharge condition was appended with clearance
        if "cleared for discharge home" in edited.lower() and "cleared for discharge home" not in draft.lower():
            if "discharge_condition" not in existing_categories:
                preferences.append({
                    "category": "discharge_condition",
                    "rule": "Always append ' - Patient is cleared for discharge home.' directly to the end of the Discharge Condition value."
                })
                
        # 4. Check if pending results format was modified
        if "Pending: " in edited and "(Results Outstanding)" in edited and not ("Pending: " in draft and "(Results Outstanding)" in draft):
            if "pending_labs" not in existing_categories:
                preferences.append({
                    "category": "pending_labs",
                    "rule": "Format pending/outstanding laboratory results in the following structure: '- Pending: [Lab Name] (Results Outstanding)' instead of generic descriptions."
                })
                
        cls.save_memory(preferences)
        return preferences

    @classmethod
    def get_prompt_block(cls) -> str:
        """Compiles active learned preferences into a Markdown instruction block for context injection."""
        preferences = cls.load_memory()
        if not preferences:
            return ""
            
        block = "\n\n### CLINICIAN PREFERENCES & STYLE GUIDELINES (LEARNED FROM PAST EDITS):\n"
        for pref in preferences:
            block += f"- [{pref['category']}] {pref['rule']}\n"
        return block
