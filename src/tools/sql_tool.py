"""SQL database query tool"""
from langchain.tools import BaseTool
from langchain_community.utilities import SQLDatabase
from langchain.chains import create_sql_query_chain
from langchain_openai import ChatOpenAI
from pydantic import Field
import os


class SQLQueryTool(BaseTool):
    name: str = "sql_database"
    description: str = """
    Query the business database for quantitative data.
    Use this when you need:
    - Sales figures and revenue data
    - Customer metrics and analytics
    - Product performance statistics
    - Time-series business data
    - Numerical comparisons and trends
    
    Input should be a natural language question about the data.
    Returns: Query results with the SQL used.
    """
    
    db: object = Field(default=None, exclude=True)
    llm: object = Field(default=None, exclude=True)
    
    def __init__(self, db_uri: str):
        super().__init__()
        
        try:
            self.db = SQLDatabase.from_uri(db_uri)
            self.llm = ChatOpenAI(
                model=os.getenv("MODEL_NAME", "gpt-4-turbo-preview"),
                temperature=0
            )
        except Exception as e:
            print(f"Error initializing SQL tool: {e}")
            self.db = None
            self.llm = None
    
    def _run(self, query: str) -> str:
        """Execute SQL query"""
        if not self.db or not self.llm:
            return "Database is not available. Please check DATABASE_URL in .env file."
        
        try:
            # Create SQL query chain
            chain = create_sql_query_chain(self.llm, self.db)
            
            # Generate SQL from natural language
            sql_query = chain.invoke({"question": query})
            
            # Execute query
            result = self.db.run(sql_query)
            
            return (
                f"**SQL Query**:\n```sql\n{sql_query}\n```\n\n"
                f"**Result**:\n{result}"
            )
        
        except Exception as e:
            return f"Error executing database query: {str(e)}"
    
    async def _arun(self, query: str) -> str:
        """Async version"""
        return self._run(query)