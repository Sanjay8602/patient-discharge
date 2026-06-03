import argparse
import json
import os
import sys
from pdf_parser import PDFParser
from agent_engine import ClinicalAgent

def main():
    parser = argparse.ArgumentParser(description="Clinical Agentic Discharge Summary Generator")
    parser.add_argument("path", help="Path to patient PDF file or patient notes folder")
    parser.add_argument("--provider", choices=["mock", "gemini", "openai", "ollama"], default="mock",
                        help="LLM provider to use (default: mock)")
    parser.add_argument("--output", default="discharge_summary.md",
                        help="Path to write the markdown discharge summary draft (default: discharge_summary.md)")
    parser.add_argument("--trace", default="trace_log.json",
                        help="Path to write the agent execution trace logs (default: trace_log.json)")
                        
    args = parser.parse_args()
    
    # 1. Ingest PDF/Notes
    print(f"[*] Ingesting patient source notes from: {args.path}")
    pdf_parser = PDFParser()
    try:
        if os.path.isdir(args.path):
            sections = pdf_parser.parse_patient_folder(args.path)
            # Combine all sections into a single text document
            full_text = "\n\n".join([f"=== Section: {k.upper()} ===\n{v}" for k, v in sections.items()])
        else:
            full_text = pdf_parser.extract_text_from_pdf(args.path)
    except Exception as e:
        print(f"[!] Ingestion error: {str(e)}", file=sys.stderr)
        sys.exit(1)
        
    print(f"[+] Notes successfully extracted (Length: {len(full_text)} characters)")
    
    # 2. Run Clinical Agent
    print(f"[*] Starting Clinical Agent Loop (Provider: {args.provider})...")
    agent = ClinicalAgent()
    
    start_time = time_time = os.times().user if hasattr(os, 'times') else 0
    # Add manual timestamp because os.times might be OS specific
    import time
    start_time = time.time()
    
    state = agent.run(full_text, provider=args.provider)
    duration = time.time() - start_time
    
    print(f"[+] Agent loop finished in {state.step_count} steps ({duration:.2f}s)")
    
    # 3. Output results
    try:
        # Write Markdown draft
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(state.final_draft_markdown)
        print(f"[+] Structured discharge summary draft written to: {args.output}")
        
        # Write trace log
        trace_data = {
            "patient_path": args.path,
            "provider": args.provider,
            "steps_executed": state.step_count,
            "execution_duration_sec": duration,
            "escalated_flags": state.escalated_flags,
            "reconciliation_report": state.reconciliation_report,
            "trace": state.trace
        }
        with open(args.trace, "w", encoding="utf-8") as f:
            json.dump(trace_data, f, indent=2)
        print(f"[+] Execution trace log written to: {args.trace}")
        
    except Exception as e:
        print(f"[!] Error writing output files: {str(e)}", file=sys.stderr)
        sys.exit(1)
        
    # 4. Print Summary Alert Warnings
    print("\n" + "="*60)
    print("                      CLINICAL RUN SUMMARY")
    print("="*60)
    print(f"Name:             {state.demographics.get('name', 'MISSING')}")
    print(f"MRN:              {state.demographics.get('mrn', 'MISSING')}")
    print(f"Principal Dx:     {state.principal_diagnosis}")
    print(f"Admit / Discharge: {state.admission_date} / {state.discharge_date}")
    
    print("-" * 60)
    print(f"Clinical Warnings / Flags Raised: {len(state.escalated_flags)}")
    for i, flag in enumerate(state.escalated_flags, 1):
        print(f"  {i}. [{flag['type']}] {flag['details']}")
    
    print("="*60)
    print("[*] Clinician review is REQUIRED before finalizing the draft.")

if __name__ == "__main__":
    main()
