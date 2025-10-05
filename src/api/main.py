"""FastAPI server for AgenticMind"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.orchestrator import create_agentic_rag

app = FastAPI(
    title="AgenticMind API",
    description="Autonomous research assistant API",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request/Response models
class QueryRequest(BaseModel):
    query: str
    stream: bool = False

class QueryResponse(BaseModel):
    answer: str
    tools_used: List[str]
    sources: List[Dict]

# Initialize agent
agent = None

@app.on_event("startup")
async def startup_event():
    """Initialize agent on startup"""
    global agent
    try:
        agent = create_agentic_rag()
        print("✅ Agent initialized successfully")
    except Exception as e:
        print(f"❌ Error initializing agent: {e}")

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "AgenticMind API",
        "version": "1.0.0"
    }

@app.post("/query", response_model=QueryResponse)
async def query_agent(request: QueryRequest):
    """Query the agentic RAG system"""
    
    if not agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    try:
        from langchain_core.messages import HumanMessage
        
        # Run agent
        result = agent.invoke({
            "messages": [HumanMessage(content=request.query)]
        })
        
        # Extract response
        answer = result["messages"][-1].content
        
        # Extract tools used (simplified)
        tools_used = []
        for msg in result["messages"]:
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                tools_used.extend([tc["name"] for tc in msg.tool_calls])
        
        return QueryResponse(
            answer=answer,
            tools_used=list(set(tools_used)),
            sources=[]  # Can be enhanced to track sources
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/tools")
async def list_tools():
    """List available tools"""
    return {
        "tools": [
            {
                "name": "document_retrieval",
                "description": "Search internal company documents"
            },
            {
                "name": "web_search",
                "description": "Search the internet for current information"
            },
            {
                "name": "sql_database",
                "description": "Query business database for metrics"
            },
            {
                "name": "calculator",
                "description": "Perform mathematical calculations"
            }
        ]
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)