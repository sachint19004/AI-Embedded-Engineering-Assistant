print("--- 1. Script Starting... ---") # <--- ADD THIS AT THE VERY TOP
import os
print("--- 2. Importing Libraries (This can take time)... ---")
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

DATA_PATH="data"
DB_FAISS_PATH="faiss_index"

def create_vector_db():
    print(f"Loading PDF's from '{DATA_PATH}'...")

    # load pdf files
    loader=PyPDFDirectoryLoader(DATA_PATH)
    documents = loader.load()
    if not documents:
        print("ERROR: No PDFsfound in the 'data' folder")
        return
    print(f"Loaded{len(documents)} pages.Splitting text ...")

    # split huge texts into smaller chunks
    text_splitter=RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=50)
    texts=text_splitter.split_documents(documents)

    print(f"Created{len(texts)} text chunks. Generating Embeddings (this takes time)...")

    #convert text to numbers (vectore) using free local model
    embeddings=HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2',model_kwargs={'device':'cpu'})

    db = FAISS.from_documents(texts,embeddings)

    db.save_local(DB_FAISS_PATH)
    print(f"Success ! Database saved to '{DB_FAISS_PATH} .")

if __name__ =="__main__":
    create_vector_db()