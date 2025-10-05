"""Web search tool using Tavily API"""
from langchain.tools import BaseTool
from pydantic import Field


class WebSearchTool(BaseTool):
    name: str = "web_search"
    description: str = """
    Search the internet for current information.
    Use this when you need:
    - Recent news and events
    - Current market data and trends
    - Competitor information
    - Industry benchmarks
    - Public information not in company documents
    
    Input should be a search query.
    Returns: Relevant web search results with URLs.
    """
    
    api_key: str = Field(exclude=True)
    client: object = Field(default=None, exclude=True)
    
    def __init__(self, api_key: str):
        super().__init__(api_key=api_key)
        
        if not api_key or api_key == "your_tavily_api_key_here":
            print("Warning: Tavily API key not set. Web search will not work.")
            self.client = None
        else:
            try:
                from tavily import TavilyClient
                self.client = TavilyClient(api_key=api_key)
            except Exception as e:
                print(f"Error initializing Tavily client: {e}")
                self.client = None
    
    def _run(self, query: str) -> str:
        """Search the web"""
        if not self.client:
            return "Web search is not available. Please set TAVILY_API_KEY in .env file."
        
        try:
            response = self.client.search(
                query=query,
                search_depth="advanced",
                max_results=5
            )
            
            if not response.get('results'):
                return "No web results found for your query."
            
            # Format results
            results = []
            for i, result in enumerate(response['results'], 1):
                results.append(
                    f"**Result {i}**:\n"
                    f"Title: {result.get('title', 'N/A')}\n"
                    f"Content: {result.get('content', 'N/A')}\n"
                    f"URL: {result.get('url', 'N/A')}\n"
                )
            
            return "\n".join(results)
        
        except Exception as e:
            return f"Error searching the web: {str(e)}"
    
    async def _arun(self, query: str) -> str:
        """Async version"""
        return self._run(query)