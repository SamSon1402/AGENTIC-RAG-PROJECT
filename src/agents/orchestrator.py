"""Main agent orchestrator using LangGraph"""
import os
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolExecutor
import operator

from ..tools.rag_tool import DocumentRetrievalTool
from ..tools.web_search_tool import WebSearchTool
from ..tools.sql_tool import SQLQueryTool
from ..tools.calculator_tool import CalculatorTool
from .prompts import SYSTEM_PROMPT

# Define agent state
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    intermediate_steps: list


def create_agentic_rag():
    """Create the agentic RAG system with LangGraph"""
    
    # Initialize LLM
    llm = ChatOpenAI(
        model=os.getenv("MODEL_NAME", "gpt-4-turbo-preview"),
        temperature=float(os.getenv("TEMPERATURE", 0)),
        streaming=True
    )
    
    # Initialize tools
    tools = []
    
    try:
        tools.append(DocumentRetrievalTool())
    except Exception as e:
        print(f"Warning: Document retrieval tool not available: {e}")
    
    try:
        tools.append(WebSearchTool(api_key=os.getenv("TAVILY_API_KEY")))
    except Exception as e:
        print(f"Warning: Web search tool not available: {e}")
    
    try:
        tools.append(SQLQueryTool(db_uri=os.getenv("DATABASE_URL")))
    except Exception as e:
        print(f"Warning: SQL tool not available: {e}")
    
    tools.append(CalculatorTool())
    
    # Bind tools to LLM
    llm_with_tools = llm.bind_tools(tools)
    
    # Tool executor
    tool_executor = ToolExecutor(tools)
    
    # Define nodes
    def call_model(state: AgentState):
        messages = state["messages"]
        
        # Add system message
        system_message = AIMessage(content=SYSTEM_PROMPT)
        messages = [system_message] + list(messages)
        
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}
    
    def call_tools(state: AgentState):
        messages = state["messages"]
        last_message = messages[-1]
        
        # Execute tools
        tool_calls = last_message.tool_calls
        results = []
        
        for tool_call in tool_calls:
            result = tool_executor.invoke(tool_call)
            results.append({
                "tool": tool_call["name"],
                "result": result
            })
        
        # Create tool messages
        tool_messages = [
            {
                "role": "tool",
                "content": str(r["result"]),
                "name": r["tool"]
            }
            for r in results
        ]
        
        return {"messages": tool_messages}
    
    # Define conditional edge
    def should_continue(state: AgentState):
        messages = state["messages"]
        last_message = messages[-1]
        
        # If there are tool calls, continue
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "continue"
        # Otherwise, end
        return "end"
    
    # Build graph
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", call_tools)
    
    # Set entry point
    workflow.set_entry_point("agent")
    
    # Add conditional edges
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {
            "continue": "tools",
            "end": END
        }
    )
    
    # Add normal edge from tools to agent
    workflow.add_edge("tools", "agent")
    
    # Compile
    app = workflow.compile()
    
    return app


def run_agent(query: str):
    """Simple wrapper to run the agent"""
    agent = create_agentic_rag()
    
    result = agent.invoke({
        "messages": [HumanMessage(content=query)]
    })
    
    return result["messages"][-1].content