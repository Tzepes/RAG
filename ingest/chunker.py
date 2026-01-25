import semchunk
from .pdf_parser import read_pdfs_in_directory

MIN_TOKENS = 150

def normalize(text):
    text = text.replace("-\n", "")     # de-hyphenation
    text = text.replace("\n", " ")     # line joins
    text = " ".join(text.split())      # whitespace normalize
    return text

def chunk_text(text, chunk_size=350, overlap=0.10): # overlap is the proportion of overlap of the chunk size
    '''
    Docstring for chunk_text function.
    
    :param text: Description
    :param chunk_size: Description
    :param overlap: Description
    '''
    
    chunker = semchunk.chunkerify('intfloat/e5-base-v2', chunk_size) # TODO embeder seems to expect max of 512 tokens, maybe try a different model later
    
    chunks = chunker(
        text,
        overlap=overlap
    )
    
    return chunks

def chunk_documents(documents, min_tokens=MIN_TOKENS):
    '''
    Docstring for chunk_documents function.
    
    :param documents: Description
    :param min_tokens: Description
    '''
    
    all_chunks = []
    
    for doc in documents:
        text = normalize(doc['text'])
        print(f"Document {doc['paper_id']} Page {doc['page']} length: {len(text.split())} tokens")
        tokens = text.split()
        
        if len(tokens) < min_tokens: # TODO the min chunk seems to be 11, adjust this later
            all_chunks.append({
                "paper_id": doc['paper_id'],
                "page": doc['page'],
                "chunk_id": 1,
                "text": text
            })
        else:
            chunks = chunk_text(text)
            for i, chunk in enumerate(chunks):
                all_chunks.append({
                    "paper_id": doc['paper_id'],
                    "page": doc['page'],
                    "chunk_id": i + 1,
                    "text": chunk
                })
    
    print("example chunk:", all_chunks[0])
    
    return all_chunks