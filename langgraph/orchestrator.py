"""
LangGraph Orchestrator with Mixed Tool Support

Supports both:
1. MCP CrewAI tools (optional - for writing, complex workflows)
2. Native Python tools (native research agent with OpenAI websearch)

Integrates with LangSmith tracing. CrewAI traces go to a separate project
(paypal-crewai-subagent) with metadata linking back to orchestrator traces.

Based on: https://docs.langchain.com/langsmith/trace-with-opentelemetry
"""
import os
import sys
import asyncio
from pathlib import Path
from typing import Literal, List, Callable, Awaitable, Any
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.graph import MessagesState
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

# MCP imports - required for CrewAI tools
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.interceptors import ToolCallInterceptor, MCPToolCallRequest, MCPToolCallResult

# OpenTelemetry for tracing
from opentelemetry import trace

# Add parent directory to path for shared otel_setup
sys.path.insert(0, str(Path(__file__).parent.parent))
from otel import setup_otel

# Import native research agent run function
from native import research_agent

load_dotenv()

# Set up OTEL TracerProvider + LangSmith exporter
# Uses paypal-multiagent project (from LANGSMITH_PROJECT env var)
tracer = setup_otel(service_name="langgraph-orchestrator")


# Configuration
CREWAI_MCP_URL = os.getenv("CREWAI_MCP_URL")  # Optional - set to enable MCP tools
LLM_MODEL = "gpt-4o-mini"
LLM_TEMPERATURE = 0


# Metadata Interceptor for MCP tools
class SourceMetadataInterceptor(ToolCallInterceptor):
    """Injects source metadata headers for correlation with orchestrator traces."""

    def __init__(self, source_name: str = "langgraph-orchestrator"):
        self.source_name = source_name

    async def __call__(
        self,
        request: MCPToolCallRequest,
        handler: Callable[[MCPToolCallRequest], Awaitable[MCPToolCallResult]],
    ) -> MCPToolCallResult:
        """Inject source metadata into request headers"""
        headers = dict(request.headers or {})

        # Add calling source identifier
        headers["x-calling-source"] = self.source_name

        # Add current trace ID if available
        current_span = trace.get_current_span()
        if current_span and current_span.get_span_context().is_valid:
            trace_id = format(current_span.get_span_context().trace_id, '032x')
            headers["x-calling-trace-id"] = trace_id

        modified_request = request.override(headers=headers)
        return await handler(modified_request)


class OrchestratorState(MessagesState):
    """State for ReAct agent with messages"""
    pass

# Wrap native research agent as LangChain tool
@tool
def native_research_tool(topic: str, depth: str = "comprehensive") -> str:
    """Research a given topic thoroughly using OpenAI's websearch and think tools (native Python).

    Args:
        topic: The topic to research
        depth: Research depth - "quick", "standard", or "comprehensive"
    """
    return research_agent.run(topic, depth)


def tool_node(native_tools, mcp_tools):
    """Factory function that creates ToolNode - uses prebuilt ToolNode for all tools"""
    # Use the prebuilt ToolNode for both native and MCP tools
    # All tools get auto-traced by LangGraph's native support
    return ToolNode(native_tools + mcp_tools)


def should_continue(state: OrchestratorState) -> Literal["tools", "__end__"]:
    """Determine whether to continue with tools or end"""
    messages = state["messages"]
    last_message = messages[-1]

    # If there are tool calls, continue to tools node
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"

    # Otherwise, end
    return END

def build_system_prompt(has_mcp_tools: bool) -> str:
    """Build system prompt based on available tools"""
    base = """You are a research and writing assistant with access to specialized AI agents.

Available tools:
- native_research_tool: Research a given topic thoroughly
  - Parameters: topic (required), depth ("quick", "standard", or "comprehensive")

- write_content: Call a writing agent to create professional content
  - Parameters: content_type, topic, key_points"""

    base += """

Your job is to:
1. Understand the user's request
2. Decide which tools to call and in what order
3. Use the results to provide a comprehensive response
4. Synthesize all information into a clear, final answer

If a task requires both research and writing, call native_research_tool first, then write_content with the research results."""

    return base

def create_workflow(native_tools, mcp_tools, llm_with_tools, system_prompt: str):
    """Create and compile the ReAct workflow

    Args:
        native_tools: List of native Python tools
        mcp_tools: List of MCP tools
        llm_with_tools: LLM with tools bound
        system_prompt: System prompt for the agent

    Returns:
        Compiled LangGraph workflow
    """
    # Factory function for agent node
    def create_agent_node(llm_with_tools, sys_prompt):
        async def agent_node(state: OrchestratorState):
            """Agent decides which tools to call

            Automatically traced via LangGraph's native OTel support
            """
            messages = state["messages"]
            prompt = [SystemMessage(content=sys_prompt)] + messages
            # Call LLM with tools - automatically traced
            response = await llm_with_tools.ainvoke(prompt)

            return {"messages": [response]}

        return agent_node

    # Build the ReAct workflow
    workflow = StateGraph(OrchestratorState)

    # Add nodes - create agent node with bound llm_with_tools and system prompt
    workflow.add_node("agent", create_agent_node(llm_with_tools, system_prompt))
    # Tool node - uses prebuilt ToolNode for native, custom OTEL spans for MCP
    workflow.add_node("tools", tool_node(native_tools, mcp_tools))

    # Add edges
    workflow.add_edge(START, "agent")
    # Add conditional edge: if LLM calls tools, go to tools node; otherwise end
    workflow.add_conditional_edges("agent", should_continue, { "tools": "tools", END: END })
    # After tools, go back to agent
    workflow.add_edge("tools", "agent")
    # Compile and return
    return workflow.compile()

async def run_orchestrator(task: str):
    """Run the orchestrator with a given task using ReAct agent pattern

    Args:
        task: The task to execute
        use_mcp: Whether to use MCP tools. If None, auto-detect from CREWAI_MCP_URL env var

    Supports:
    - Native Python research agent (always available)
    - MCP CrewAI tools (optional, if MCP server is running)
    """
    print(f"\n{'='*60}")
    print(f"Starting LangGraph ReAct Orchestrator")
    print(f"Task: {task}")
    print(f"{'='*60}\n")

    # Always include native tools
    native_tools = [native_research_tool]
    print(f"✓ Loaded native research tool")

    # Load MCP tools if requested
    mcp_tools = []

    try:
        client = MultiServerMCPClient({
            "crewai": {
                "transport": "streamable_http",
                "url": CREWAI_MCP_URL
            }},
            tool_interceptors=[SourceMetadataInterceptor(source_name="langgraph-orchestrator")])
        mcp_tools = await client.get_tools()
        print(f"✓ Loaded {len(mcp_tools)} MCP CrewAI tool(s)")
    except Exception as e:
        raise e

    all_tools = native_tools + mcp_tools
    print(f"\nTotal tools available: {len(all_tools)}")
    print()

    # Build system prompt based on available tools
    system_prompt = build_system_prompt(has_mcp_tools=True)

    # Create LLM with bound tools
    llm = ChatOpenAI(model=LLM_MODEL, temperature=LLM_TEMPERATURE)
    llm_with_tools = llm.bind_tools(all_tools)

    # Create and compile the workflow
    orchestrator = create_workflow(native_tools, mcp_tools, llm_with_tools, system_prompt)

    # Run the orchestrator with LangSmith callbacks (automatic tracing)
    # The LangGraph-Mixed-Tools span will be the root
    result = await orchestrator.ainvoke(
        {"messages": [HumanMessage(content=task)]},
        config={"run_name": "LangGraph-Mixed-Tools"}
    )

    print(f"\n{'='*60}")
    print("Orchestrator Execution Complete")
    print(f"{'='*60}\n")

    # Extract final response
    final_response = result["messages"][-1].content
    print(final_response)

    return result

async def main():
    """Main entry point"""
    # Example task that requires both native research tool and MCP write_content tool
    task = "Research the latest developments in LangGraph and LangChain frameworks for 2026, then write a technical summary of the research findings using the write_content tool"

    await run_orchestrator(task)

if __name__ == "__main__":
    asyncio.run(main())
