import os
from typing import Dict, List, Optional
import PyPDF2

class PDFParser:
    """Handles parsing and structuring text extracted from patient PDF notes."""
    
    @staticmethod
    def extract_text_from_pdf(pdf_path: str) -> str:
        """Extracts all text from a PDF file page-by-page, or reads as plain text if it is a .txt file."""
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"File not found at: {pdf_path}")
            
        if pdf_path.lower().endswith('.txt'):
            try:
                with open(pdf_path, 'r', encoding='utf-8', errors='ignore') as f:
                    return f.read()
            except Exception as txt_err:
                raise IOError(f"Failed to read text file {pdf_path}: {str(txt_err)}")
                
        full_text = []
        try:
            with open(pdf_path, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                for page_num in range(len(reader.pages)):
                    try:
                        page = reader.pages[page_num]
                        text = page.extract_text()
                        if text:
                            full_text.append(text)
                    except Exception as page_err:
                        full_text.append(f"\n[ERROR PARSING PAGE {page_num+1}: {str(page_err)}]\n")
        except Exception as file_err:
            raise IOError(f"Failed to open or read PDF file {pdf_path}: {str(file_err)}")
            
        return "\n--- PAGE BREAK ---\n".join(full_text)

    @staticmethod
    def categorize_sections(text: str) -> Dict[str, str]:
        """
        Heuristically groups extracted note content into clinical categories
        to make search and evaluation easier for the agent.
        """
        sections = {
            "admission": [],
            "progress": [],
            "labs": [],
            "medications": [],
            "general": []
        }
        
        # Simple heuristic: split text by headers or double line breaks and look for keywords
        lines = text.split('\n')
        current_section = "general"
        
        for line in lines:
            line_lower = line.lower()
            if "admission note" in line_lower or "admitted" in line_lower and "note" in line_lower:
                current_section = "admission"
            elif "progress note" in line_lower or "daily progress" in line_lower:
                current_section = "progress"
            elif "lab" in line_lower or "result" in line_lower or "urinalysis" in line_lower or "cbc" in line_lower:
                current_section = "labs"
            elif "medication" in line_lower or "active orders" in line_lower or "discharge meds" in line_lower:
                current_section = "medications"
                
            sections[current_section].append(line)
            
        return {k: "\n".join(v).strip() for k, v in sections.items()}

    def parse_patient_folder(self, folder_path: str) -> Dict[str, str]:
        """Parses all PDFs in a patient's directory and returns merged categorized content."""
        if not os.path.isdir(folder_path):
            # If path points to a file, parse it directly
            if os.path.isfile(folder_path) and folder_path.lower().endswith('.pdf'):
                return self.categorize_sections(self.extract_text_from_pdf(folder_path))
            raise NotADirectoryError(f"Directory not found: {folder_path}")
            
        merged_text = []
        for file_name in os.listdir(folder_path):
            if file_name.lower().endswith('.pdf'):
                full_path = os.path.join(folder_path, file_name)
                merged_text.append(f"=== File: {file_name} ===")
                merged_text.append(self.extract_text_from_pdf(full_path))
                
        full_merged = "\n\n".join(merged_text)
        return self.categorize_sections(full_merged)
