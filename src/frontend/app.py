"""Streamlit frontend for AgenticMind"""
import streamlit as st
import sys
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.orchestrator import create_agentic_rag
from langchain_core.messages import HumanMessage

# Page config
st.set_page_config(
    page_title="AgenticMind - Autonomous Research Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 0;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .tool-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        margin: 0.25rem;
        background-color: #E3F2FD;
        color: #1565C0;
        border-radius: 12px;
        font-size: 0.875rem;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<p class="main-header">🧠 AgenticMind</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Autonomous Research Assistant powered by Agentic RAG</p>', unsafe_allow_html=True)

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []

if 'agent' not in st.session_state:
    with st.spinner("🔄 Initializing AgenticMind..."):
        try:
            st.session_state.agent = create_agentic_rag()
            st.success("✅ AgenticMind ready!", icon="✅")
        except Exception as e:
            st.error(f"❌ Error initializing agent: {e}")
            st.stop()

# Sidebar
with st.sidebar:
    st.header("📚 About AgenticMind")
    st.write("""
    AgenticMind is an autonomous AI agent that:
    - 🔍 Searches company documents
    - 🌐 Finds current web information
    - 📊 Queries business databases
    - 🧮 Performs calculations
    """)
    
    st.divider()
    
    st.header("💡 Example Queries")
    
    examples = [
        "What were our Q3 sales and how do they compare to industry trends?",
        "Analyze our customer retention policy and calculate financial impact",
        "Research competitor product launches and compare with our roadmap",
        "What's the ROI of our recent marketing campaign based on current data?"
    ]
    
    for example in examples:
        if st.button(example, key=example, use_container_width=True):
            # Add to chat
            st.session_state.messages.append({"role": "user", "content": example})
            st.rerun()
    
    st.divider()
    
    st.header("⚙️ Settings")
    show_thinking = st.checkbox("Show agent thinking process", value=True)
    
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Show tools used if available
        if "tools" in message and message["tools"]:
            st.markdown("**Tools used:**")
            for tool in message["tools"]:
                st.markdown(f'<span class="tool-badge">{tool}</span>', unsafe_allow_html=True)

# Chat input
if prompt := st.chat_input("Ask me anything about your business..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Agent response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        thinking_container = st.container()
        
        tools_used = []
        thinking_steps = []
        
        with st.spinner("🤔 Thinking..."):
            try:
                # Stream agent response
                for chunk in st.session_state.agent.stream(
                    {"messages": [HumanMessage(content=prompt)]}
                ):
                    # Check for agent reasoning
                    if "agent" in chunk:
                        agent_message = chunk["agent"]["messages"][0]
                        
                        if show_thinking:
                            if hasattr(agent_message, "content") and agent_message.content:
                                thinking_steps.append(f"💭 {agent_message.content}")
                        
                        # Check for tool calls
                        if hasattr(agent_message, "tool_calls") and agent_message.tool_calls:
                            for tc in agent_message.tool_calls:
                                tool_name = tc["name"]
                                tools_used.append(tool_name)
                                if show_thinking:
                                    thinking_steps.append(f"🔧 Using tool: **{tool_name}**")
                    
                    # Show tool results
                    if "tools" in chunk and show_thinking:
                        for tool_msg in chunk["tools"]["messages"]:
                            thinking_steps.append(f"📋 Tool result received")
                
                # Display thinking process
                if show_thinking and thinking_steps:
                    with thinking_container:
                        with st.expander("🧠 Agent Thinking Process", expanded=False):
                            for step in thinking_steps:
                                st.markdown(step)
                
                # Get final result
                final_result = st.session_state.agent.invoke(
                    {"messages": [HumanMessage(content=prompt)]}
                )
                
                final_answer = final_result["messages"][-1].content
                
                # Display final answer
                message_placeholder.markdown(final_answer)
                
                # Add to history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": final_answer,
                    "tools": list(set(tools_used))
                })
            
            except Exception as e:
                st.error(f"Error: {str(e)}")

# Footer
st.divider()
st.markdown("""
<div style='text-align: center; color: #666; font-size: 0.875rem;'>
    Built with LangGraph | Powered by GPT-4 | Made for DataVibes Interview 🚀
</div>
""", unsafe_allow_html=True)