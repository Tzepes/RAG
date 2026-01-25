from os import listdir
from pypdf import PdfReader
import re
from os.path import join
from cleantext import clean

pdfs_dir = "data/pdfs/"

# Sort PDFs alphabetically by filename
pdf_files = sorted(listdir(pdfs_dir))

def domain_clean(text):
    text = text.replace("- ", "")             # Fix hyphenation
    text = re.sub(r"(\])([a-zA-Z])", r"\1 \2", text) # Separate bracketed text
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)  # Separate camelCase
    text = re.sub(r"-\s+", "", text)          # Remove hyphenation at line breaks
    text = re.sub(r"\s+", " ", text)          # Normalize whitespace
    text = text.strip()
    return text

def safe_clean(text):
    return clean(
        text,
        fix_unicode=True,
        lower=False,
        no_line_breaks=True,
        no_urls=True,
        no_emails=True,
        no_numbers=False,
        no_punct=False,
    )

def pydf_open_safe(path, paper_id, documents):
    try:
        reader = PdfReader(path)
        print(f"Processing {path}:")
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            text = domain_clean(text)
            text = safe_clean(text)
            
            print(f"Page {i + 1} text length: {len(text) if text else 0}")
            
            documents.append({
                "paper_id": paper_id,
                "page": i + 1,
                "text": text
            })
            
        print("\n")
    except Exception as e:
        print(f"Error opening {path}: {e}")
        return None


def read_pdfs_in_directory(directory = "data/pdfs/"):
    '''
    Docstring for read_pdfs_in_directory
    
    :param directory: Description | defult="data/pdfs/"
    :return: Description
    '''
    
    documents = []
    
    for pdf_file in sorted(listdir(directory)):
        paper_id = pdf_file.replace(".pdf", "")
        pdf_path = join(directory, pdf_file)
        
        pydf_open_safe(pdf_path, paper_id, documents)
    
    
    return documents