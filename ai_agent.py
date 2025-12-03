# ai_agent.py
from dotenv import load_dotenv
import os

from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch  # CORRECT: Current non-deprecated tool
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# Correct import for LangGraph (no deprecation in current versions)
from langgraph.prebuilt import create_react_agent

load_dotenv()

# Optional: Suppress tracing if you see extra logs
os.environ["LANGCHAIN_TRACING_V2"] = "false"

def get_response(llm_id: str, query: str, allow_search: bool, system_prompt: str, provider: str):
    try:
        # Select LLM
        if provider == "Groq":
            llm = ChatGroq(model=llm_id, temperature=0.7)
        elif provider == "OpenAI":
            llm = ChatOpenAI(model=llm_id, temperature=0.7)
        else:
            raise ValueError("Provider must be 'Groq' or 'OpenAI'")

        # Tools: Use TavilySearch (current standard)
        tools = [TavilySearch(max_results=3)] if allow_search else []

        # Create ReAct agent
        agent_executor = create_react_agent(llm, tools)

        # Prepare messages
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=query)
        ]

        # Invoke
        response = agent_executor.invoke({"messages": messages})

        # Extract final AI response
        ai_messages = [
            msg.content for msg in response["messages"]
            if isinstance(msg, AIMessage)
        ]

        return ai_messages[-1] if ai_messages else "No response from agent."
    
    except Exception as e:
        return f"Error generating response: {str(e)}"


# Test
if __name__ == "__main__":
    reply = get_response(
        llm_id="gpt-4o-mini",
        query="Latest trends in cryptocurrency markets right now?",
        allow_search=True,
        system_prompt="You are a helpful and knowledgeable crypto analyst.",
        provider="OpenAI"
    )
    print(reply)