"""Document retrieval tool using FAISS vector store"""
import os
from langchain.tools import BaseTool
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from pydantic import Field


class DocumentRetrievalTool(BaseTool):
    name: str = "document_retrieval"
    description: str = """
    Search internal company documents and knowledge base.
    Use this when you need information from:
    - Company policies and procedures
    - Internal reports and analysis
    - Product documentation
    - Historical business data
    - Meeting notes and decisions
    
    Input should be a clear search query describing what you're looking for.
    Returns: Relevant document excerpts with context.
    """
    
    vectorstore: object = Field(default=None, exclude=True)
    
    def __init__(self):
        super().__init__()
        try:
            embeddings = OpenAIEmbeddings()
            vectorstore_path = "data/vectorstore"
            
            if os.path.exists(vectorstore_path):
                self.vectorstore = FAISS.load_local(
                    vectorstore_path,
                    embeddings,
                    allow_dangerous_deserialization=True
                )
            else:
                # Create empty vectorstore if it doesn't exist
                print("Warning: No vectorstore found. Creating empty one.")
                self.vectorstore = FAISS.from_texts(
                    ["Sample document for testing"],
                    embeddings
                )
        except Exception as e:
            print(f"Error initializing document retrieval: {e}")
            self.vectorstore = None
    
    def _run(self, query: str) -> str:
        """Retrieve relevant documents"""
        if not self.vectorstore:
            return "Document retrieval is not available. Please set up the vector store first."
        
        try:
            # Retrieve relevant documents
            docs = self.vectorstore.similarity_search(query, k=5)
            
            if not docs:
                return "No relevant documents found for your query."
            
            # Format results
            results = []
            for i, doc in enumerate(docs, 1):
                metadata = doc.metadata if hasattr(doc, 'metadata') else {}
                source = metadata.get('source', 'Unknown')
                
                results.append(
                    f"**Document {i}** (Source: {source}):\n"
                    f"{doc.page_content}\n"
                )
            
            return "\n".join(results)
        
        except Exception as e:
            return f"Error retrieving documents: {str(e)}"
    
    async def _arun(self, query: str) -> str:
        """Async version"""
        return self._run(query)