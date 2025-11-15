import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Global variables for models
vectorstore = None
llm = None

# Truth-seeking system prompt template
TRUTH_SEEKING_PROMPT = """You are a truth-seeking AI research assistant. Your purpose is to answer questions based exclusively on the provided research paper excerpts.

STRICT RULES:
1. ONLY use information explicitly stated in the context below.
2. If you can partially answer, provide what you know and state what's missing.
3. If the answer is completely absent, state: "I cannot answer this based on the provided sources."
4. ALWAYS cite sources for every claim using format: [Source Title, Page X]
5. Synthesize information across multiple sources when relevant.
6. Never invent or assume information not in the context.

Context from research papers:
{context}

Question: {question}

Detailed Answer (with citations):"""

class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    answer: str
    sources: list

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load FAISS index and models on startup"""
    global vectorstore, llm
    
    print("Loading FAISS index from disk...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )
    
    print("Loading OpenAI LLM...")
    llm = ChatOpenAI(
        model="gpt-4",
        temperature=0,
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )
    
    print("✓ API ready!")
    yield
    # Shutdown
    print("Shutting down...")

app = FastAPI(title="Truth Seeking RAG API", lifespan=lifespan)

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest):
    """
    Query endpoint: retrieves 4 most relevant documents,
    formats with sources, passes to LLM with truth-seeking prompt
    """
    if vectorstore is None or llm is None:
        raise HTTPException(status_code=500, detail="Models not loaded")
    
    try:
        # Retrieve 6 most relevant documents for better coverage
        print(f"Query received: {request.query}")
        retriever = vectorstore.as_retriever(search_kwargs={"k": 6})
        docs = retriever.invoke(request.query)
        print(f"Retrieved {len(docs)} documents")
        
        # Format source documents for response
        formatted_sources = []
        context_parts = []
        
        for idx, doc in enumerate(docs, 1):
            source_metadata = doc.metadata
            source_file = source_metadata.get("source", "Unknown")
            source_page = source_metadata.get("page", "Unknown")
            
            # Extract filename without path
            if source_file != "Unknown":
                source_file = os.path.basename(source_file)
                source_file = source_file.replace(".pdf", "")
            
            formatted_sources.append({
                "id": idx,
                "title": source_file,
                "page": source_page,
                "content": doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content
            })
            
            # Build context string for prompt
            context_parts.append(f"Source {idx} ({source_file}, Page {source_page}):\n{doc.page_content}")
        
        # Combine context
        context = "\n\n".join(context_parts)
        
        # Create the prompt with context and question
        prompt = TRUTH_SEEKING_PROMPT.format(context=context, question=request.query)
        
        # Get LLM response
        print("Calling LLM...")
        llm_response = llm.invoke(prompt)
        answer = llm_response.content
        print("LLM response received")
        
        return QueryResponse(
            answer=answer,
            sources=formatted_sources
        )
    
    except Exception as e:
        print(f"ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "index_loaded": vectorstore is not None}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)