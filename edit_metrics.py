import difflib
from typing import Dict, Any

class EditMetrics:
    """Computes similarity, edit distance, and reward metrics between drafts and edited summaries."""

    @staticmethod
    def calculate_levenshtein(s1: str, s2: str) -> int:
        """Standard dynamic programming Levenshtein distance algorithm."""
        if len(s1) < len(s2):
            return EditMetrics.calculate_levenshtein(s2, s1)
        if len(s2) == 0:
            return len(s1)
            
        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
            
        return previous_row[-1]

    @classmethod
    def compute_metrics(cls, draft: str, edited: str) -> Dict[str, Any]:
        """
        Computes character-level normalized edit distance and corresponding reward.
        Reward is 1.0 - normalized_distance (closer to 1.0 is better/fewer edits).
        """
        draft_clean = draft.strip()
        edited_clean = edited.strip()
        
        max_len = max(len(draft_clean), len(edited_clean), 1)
        distance = cls.calculate_levenshtein(draft_clean, edited_clean)
        
        normalized_distance = distance / max_len
        reward = max(0.0, 1.0 - normalized_distance)
        
        return {
            "levenshtein_distance": distance,
            "normalized_edit_distance": normalized_distance,
            "reward": reward,
            "match_rate_pct": reward * 100
        }

    @staticmethod
    def generate_html_diff(draft: str, edited: str) -> str:
        """Generates an HTML diff displaying line-by-line changes."""
        draft_lines = draft.splitlines()
        edited_lines = edited.splitlines()
        
        diff = difflib.HtmlDiff().make_table(
            draft_lines, 
            edited_lines, 
            fromdesc="Agent Draft", 
            todesc="Doctor Edited",
            context=True,
            numlines=3
        )
        return diff
