import PyPDF2
import os

pdf_path = "patient_2.pdf"

if not os.path.exists(pdf_path):
    print(f"Error: {pdf_path} not found.")
    exit(1)

print(f"File size: {os.path.getsize(pdf_path)} bytes")

with open(pdf_path, 'rb') as f:
    reader = PyPDF2.PdfReader(f)
    num_pages = len(reader.pages)
    print(f"Number of pages: {num_pages}")
    
    # Let's extract first few characters of each page to see what's on it
    for i in range(num_pages):
        page_text = reader.pages[i].extract_text()
        first_line = page_text.split('\n')[0] if page_text else "(No text)"
        print(f"Page {i+1}: {first_line[:80]} (Length: {len(page_text)})")
