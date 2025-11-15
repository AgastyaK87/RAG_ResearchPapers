import os
from langchain_community.document_loaders import DirectoryLoader, UnstructuredPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

DOCS_PATH = "docs"
INDEX_PATH = "faiss_index"

def create_vector_store():
    #Loads docs splits creates embeddings and saves to faiss
    print("starting doc ingestion")
    
    # Load all PDFs from docs directory
    loader = DirectoryLoader(
        DOCS_PATH,
        glob="**/*.pdf",
        loader_cls=UnstructuredPDFLoader,
        show_progress=True
    )
    documents = loader.load()
    print(f"Loaded {len(documents)} documents")
    
    # Split into chunks with better context retention
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks with overlap")
    
    # Generate embeddings for each chunk
    print("Generating embeddings...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    # Create FAISS vector store and save to disk
    print("Creating FAISS index...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(INDEX_PATH)
    
    print(f"✓ Vector store saved to {INDEX_PATH}/")
    print(f"✓ Total chunks indexed: {len(chunks)}")

if __name__ == "__main__":
    create_vector_store()