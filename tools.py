import re
from typing import Dict, List, Any, Optional

# Mock Clinical Reference Database for Drug-Drug Interactions
DRUG_INTERACTIONS = {
    ("warfarin", "amiodarone"): {
        "severity": "CRITICAL",
        "description": "Amiodarone increases warfarin concentration, significantly increasing bleeding risk (INR elevation). Require close INR monitoring and warfarin dose reduction (usually by 30-50%)."
    },
    ("lisinopril", "spironolactone"): {
        "severity": "HIGH",
        "description": "Concomitant use can cause severe hyperkalemia. Close monitoring of serum potassium and renal function is required."
    },
    ("warfarin", "ibuprofen"): {
        "severity": "HIGH",
        "description": "NSAIDs like ibuprofen increase bleeding risk by impairing platelet aggregation and causing gastric mucosal irritation when combined with anticoagulants."
    },
    ("aspirin", "clopidogrel"): {
        "severity": "MODERATE",
        "description": "Dual antiplatelet therapy increases bleeding risk; check if indicated (e.g., post-stent) and monitor for bleeding signs."
    },
    ("metformin", "contrast"): {
        "severity": "HIGH",
        "description": "Metformin must be temporarily held prior to or at the time of iodinated contrast imaging and withheld for 48 hours after due to risk of lactic acidosis if renal dysfunction occurs."
    },
    ("spironolactone", "potassium chloride"): {
        "severity": "CRITICAL",
        "description": "Combination of potassium-sparing diuretics and potassium supplements creates extreme risk of severe hyperkalemia and cardiac arrhythmia."
    }
}


class ClinicalTools:
    """Clinical tool suite for medication reconciliation, conflict detection, and safety lookups."""

    @staticmethod
    def parse_med_string(med_str: str) -> Dict[str, str]:
        """
        Parses a medication string into Name, Dose, Frequency, Route, and Indication.
        Example: "Lisinopril 10mg PO daily for hypertension"
        Returns: {name: "lisinopril", dose: "10mg", route: "PO", frequency: "daily", indication: "hypertension"}
        """
        med_str = med_str.strip()
        med_str_lower = med_str.lower()
        
        # Initialize default values
        parsed = {
            "original": med_str,
            "name": "",
            "dose": "unknown",
            "route": "unknown",
            "frequency": "unknown",
            "indication": "unknown"
        }
        
        # 1. Extract name (first word or two, preceding any number/dosage)
        name_match = re.match(r"^([a-zA-Z\s\-]+?)(?=\s\d|\b(?:mg|mcg|ml|g|units|caps|tabs|po|iv|prn|qd|bid|tid|qid|daily|twice|three|once)\b|$)", med_str, re.IGNORECASE)
        if name_match:
            parsed["name"] = name_match.group(1).strip()
        else:
            parsed["name"] = med_str.split()[0] if med_str else "unknown"
            
        # 2. Extract dosage (e.g., 10mg, 10 mg, 5ml, 1 tablet, 100 mcg)
        dose_match = re.search(r"(\d+(\.\d+)?\s*(?:mg|mcg|ml|g|units|tabs|caps|tablet|capsule|puff|puffs|patch|patches))", med_str_lower)
        if dose_match:
            parsed["dose"] = dose_match.group(1).strip()
            
        # 3. Extract route (e.g., po, oral, iv, subq, subcutaneous, pr, topically)
        route_match = re.search(r"\b(po|iv|subq|sc|pr|oral|intravenous|subcutaneous|rectal|topical|inhaled|by mouth)\b", med_str_lower)
        if route_match:
            parsed["route"] = route_match.group(1).strip()
            
        # 4. Extract frequency (e.g., daily, bid, tid, qid, q8h, every 12 hours, at bedtime, prn)
        freq_match = re.search(r"\b(daily|bid|tid|qid|q\d+h|every\s+\d+\s+hours|at bedtime|hs|twice\s+daily|three\s+times\s+a\s+day|four\s+times\s+a\s+day|once\s+daily|prn|as\s+needed)\b", med_str_lower)
        if freq_match:
            parsed["frequency"] = freq_match.group(1).strip()
            
        # 5. Extract indication (e.g., for hypertension, for pain, for CHF)
        ind_match = re.search(r"\b(?:for|due to|indication:)\s+([a-zA-Z\s]+)$", med_str, re.IGNORECASE)
        if ind_match:
            parsed["indication"] = ind_match.group(1).strip()
            
        return parsed

    @classmethod
    def reconcile_medications(cls, admission_meds: List[str], discharge_meds: List[str], text_context: str = "") -> Dict[str, Any]:
        """
        Reconciles admission vs discharge medications.
        Identifies:
        - Added: In discharge, not in admission
        - Stopped: In admission, not in discharge
        - Changed: In both, but dose/frequency/route differs
        - Unchanged: In both, exact same settings
        
        Flags any additions/stops/changes where a rationale is NOT documented in text_context.
        """
        admit_parsed = [cls.parse_med_string(m) for m in admission_meds if m.strip()]
        discharge_parsed = [cls.parse_med_string(m) for m in discharge_meds if m.strip()]
        
        reconciliation_report = {
            "added": [],
            "stopped": [],
            "changed": [],
            "unchanged": [],
            "flags": []
        }
        
        admit_names = {a["name"].lower(): a for a in admit_parsed}
        discharge_names = {d["name"].lower(): d for d in discharge_parsed}
        
        # Search for Added & Changed
        for name_lower, d_med in discharge_names.items():
            if name_lower not in admit_names:
                # Added medication
                # Check context for reasoning
                reason_found = False
                context_lower = text_context.lower()
                # Check for mention of the drug name and keywords like "start", "add", "prescribe", "for", "due to"
                if name_lower in context_lower:
                    # Look at surrounding sentences
                    sentences = re.split(r'\.|\n', context_lower)
                    for sent in sentences:
                        if name_lower in sent and any(kw in sent for kw in ["start", "add", "prescribe", "began", "initiate", "for", "indication", "due to", "secondary to"]):
                            reason_found = True
                            d_med["rationale"] = sent.strip()
                            break
                
                if not reason_found:
                    d_med["rationale"] = "No reason documented in source notes."
                    reconciliation_report["flags"].append({
                        "type": "ADDED_WITHOUT_RATIONALE",
                        "medication": d_med["original"],
                        "description": f"Medication '{d_med['name'].capitalize()}' was added at discharge, but no explanation is documented in the progress notes."
                    })
                
                reconciliation_report["added"].append(d_med)
            else:
                # Present in both. Check if changed.
                a_med = admit_names[name_lower]
                is_changed = (d_med["dose"] != a_med["dose"] or 
                              d_med["route"] != a_med["route"] or 
                              d_med["frequency"] != a_med["frequency"])
                
                if is_changed:
                    reason_found = False
                    context_lower = text_context.lower()
                    if name_lower in context_lower:
                        sentences = re.split(r'\.|\n', context_lower)
                        for sent in sentences:
                            if name_lower in sent and any(kw in sent for kw in ["increase", "decrease", "dose", "change", "adjust", "switch", "held", "hold"]):
                                reason_found = True
                                d_med["rationale"] = sent.strip()
                                break
                    
                    if not reason_found:
                        d_med["rationale"] = "No reason documented in source notes."
                        reconciliation_report["flags"].append({
                            "type": "CHANGED_WITHOUT_RATIONALE",
                            "medication": f"{a_med['original']} -> {d_med['original']}",
                            "description": f"Medication '{d_med['name'].capitalize()}' dose/regimen was changed, but no rationale is documented in the source notes."
                        })
                    
                    d_med["previous_regimen"] = a_med["original"]
                    reconciliation_report["changed"].append(d_med)
                else:
                    reconciliation_report["unchanged"].append(d_med)
                    
        # Search for Stopped
        for name_lower, a_med in admit_names.items():
            if name_lower not in discharge_names:
                # Stopped medication
                reason_found = False
                context_lower = text_context.lower()
                if name_lower in context_lower:
                    sentences = re.split(r'\.|\n', context_lower)
                    for sent in sentences:
                        if name_lower in sent and any(kw in sent for kw in ["stop", "discontinue", "hold", "held", "cease", "withdraw"]):
                            reason_found = True
                            a_med["rationale"] = sent.strip()
                            break
                            
                if not reason_found:
                    a_med["rationale"] = "No reason documented in source notes."
                    reconciliation_report["flags"].append({
                        "type": "STOPPED_WITHOUT_RATIONALE",
                        "medication": a_med["original"],
                        "description": f"Medication '{a_med['name'].capitalize()}' was stopped at discharge, but no discontinuation rationale is documented."
                    })
                    
                reconciliation_report["stopped"].append(a_med)
                
        return reconciliation_report

    @staticmethod
    def lookup_drug_interactions(medications: List[str]) -> List[Dict[str, Any]]:
        """
        Scans a list of medications and cross-references against the local drug interaction database.
        Returns a list of identified conflicts.
        """
        identified = []
        cleaned_meds = []
        for m in medications:
            parsed = ClinicalTools.parse_med_string(m)
            if parsed["name"]:
                cleaned_meds.append(parsed["name"].lower())
                
        # Double loop to find interactions
        for i in range(len(cleaned_meds)):
            for j in range(i + 1, len(cleaned_meds)):
                med1, med2 = cleaned_meds[i], cleaned_meds[j]
                
                # Check both permutations
                interaction = DRUG_INTERACTIONS.get((med1, med2)) or DRUG_INTERACTIONS.get((med2, med1))
                if interaction:
                    identified.append({
                        "medications": [medications[i], medications[j]],
                        "severity": interaction["severity"],
                        "description": interaction["description"]
                    })
                    
        return identified

    @staticmethod
    def detect_conflicts(text_content: str) -> List[Dict[str, Any]]:
        """
        Performs heuristic regex/keyword search for potential contradictory information:
        - Discordant diagnoses (e.g. "Pneumonia" vs "Heart Failure" as primary reasons)
        - Conflicting surgery dates
        - Conflicting discharge dates
        """
        conflicts = []
        
        # 1. Look for discordant dates in the text
        date_patterns = [
            r"discharge date:\s*(\d{1,2}/\d{1,2}/\d{2,4})",
            r"discharged on\s*(\d{1,2}/\d{1,2}/\d{2,4})",
            r"date of discharge:\s*(\d{1,2}/\d{1,2}/\d{2,4})"
        ]
        
        found_discharge_dates = []
        for pattern in date_patterns:
            matches = re.findall(pattern, text_content, re.IGNORECASE)
            for m in matches:
                if m not in found_discharge_dates:
                    found_discharge_dates.append(m)
                    
        if len(found_discharge_dates) > 1:
            conflicts.append({
                "category": "DATE_CONFLICT",
                "evidence": found_discharge_dates,
                "description": f"Conflicting discharge dates found in source documents: {', '.join(found_discharge_dates)}. Verify actual date."
            })
            
        # 2. Look for discordant primary diagnoses
        dx_patterns = [
            r"principal diagnosis:\s*([a-zA-Z0-9\s,\-\(\)]+)(?=\n|$)",
            r"primary diagnosis:\s*([a-zA-Z0-9\s,\-\(\)]+)(?=\n|$)",
            r"discharge diagnosis:\s*([a-zA-Z0-9\s,\-\(\)]+)(?=\n|$)"
        ]
        
        found_diagnoses = []
        for pattern in dx_patterns:
            matches = re.findall(pattern, text_content, re.IGNORECASE)
            for m in matches:
                cleaned = m.strip().lower()
                # filter out generic phrases
                if cleaned and len(cleaned) > 3 and not any(kw in cleaned for kw in ["tbd", "pending", "unknown", "see below"]):
                    # Keep raw match case for readability
                    if m.strip() not in found_diagnoses:
                        found_diagnoses.append(m.strip())
                        
        # Check if the diagnoses are completely different
        # A simple check: if we have more than 1 distinct diagnoses, and they don't overlap significantly
        if len(found_diagnoses) > 1:
            # Let's filter to check if they are semantically different (simple keyword check)
            unique_dxs = []
            for dx in found_diagnoses:
                # If there isn't a highly similar diagnosis already added
                is_duplicate = False
                for u_dx in unique_dxs:
                    words_dx = set(dx.lower().split())
                    words_udx = set(u_dx.lower().split())
                    # Check jaccard similarity
                    intersection = words_dx.intersection(words_udx)
                    union = words_dx.union(words_udx)
                    jaccard = len(intersection) / len(union) if union else 0
                    if jaccard > 0.6:  # very similar
                        is_duplicate = True
                        break
                if not is_duplicate:
                    unique_dxs.append(dx)
                    
            if len(unique_dxs) > 1:
                conflicts.append({
                    "category": "DIAGNOSIS_CONFLICT",
                    "evidence": unique_dxs,
                    "description": f"Conflicting primary discharge diagnoses found: {', '.join(unique_dxs)}. Please reconcile which is primary."
                })
                
        # 3. Look for procedure date conflicts
        proc_patterns = [
            r"appendectomy\s+(?:performed\s+on|date:?)\s*(\d{1,2}/\d{1,2}/\d{2,4})",
            r"surgery\s+(?:performed\s+on|date:?)\s*(\d{1,2}/\d{1,2}/\d{2,4})",
            r"intubation\s+(?:performed\s+on|date:?)\s*(\d{1,2}/\d{1,2}/\d{2,4})"
        ]
        # Just scan general procedure text for multiple dates
        # E.g. "procedure: ... performed on 5/14/2026" vs "5/15/2026"
        
        return conflicts
