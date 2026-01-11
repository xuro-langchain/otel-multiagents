"""
LangGraph Orchestrator with Mixed Tool Support

Supports both:
1. MCP CrewAI tools (optional - for writing, complex workflows)
2. Native Python tools (native research agent with OpenAI websearch)

Integrates with LangSmith tracing via wrap_openai().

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

# OpenTelemetry for distributed tracing
from opentelemetry import trace
from opentelemetry.propagate import inject

# Add parent directory to path for shared otel_setup
sys.path.insert(0, str(Path(__file__).parent.parent))
from otel import setup_otel

# Import native research agent run function
from native import research_agent

load_dotenv()

# Set up OTEL TracerProvider + LangSmith exporter
tracer = setup_otel(service_name="langgraph-orchestrator")


# Configuration
CREWAI_MCP_URL = os.getenv("CREWAI_MCP_URL")  # Optional - set to enable MCP tools
LLM_MODEL = "gpt-4o-mini"
LLM_TEMPERATURE = 0


# OTEL Context Propagation Interceptor for MCP tools
class OTELContextPropagationInterceptor(ToolCallInterceptor):
    """Injects OpenTelemetry trace context into HTTP headers for distributed tracing."""

    async def __call__(
        self,
        request: MCPToolCallRequest,
        handler: Callable[[MCPToolCallRequest], Awaitable[MCPToolCallResult]],
    ) -> MCPToolCallResult:
        """Inject OTEL trace context into request headers"""
        headers = dict(request.headers or {})
        inject(headers)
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
    """Factory function that creates ToolNode - uses prebuilt ToolNode for native, custom for MCP"""

    # If we only have native tools, use the prebuilt ToolNode (it handles @tool decorated functions)
    if not mcp_tools:
        return ToolNode(native_tools)

    # If we have MCP tools, we need custom handling with OTEL spans
    async def mixed_tool_node(state: OrchestratorState, config: RunnableConfig):
        """Execute tool calls - native tools get auto-traced, MCP tools get explicit OTEL spans"""
        messages = state["messages"]
        tool_calls = messages[-1].tool_calls

        results = []
        for tc in tool_calls:
            tool = next((t for t in native_tools + mcp_tools if t.name == tc["name"]), None)
            if tool:
                # MCP tools need an explicit span for distributed tracing
                if tool in mcp_tools:
                    with tracer.start_as_current_span(tc["name"]):
                        tool_result = await tool.ainvoke(tc["args"], config=config)
                else:
                    # Native tools already traced by @tool decorator
                    tool_result = await tool.ainvoke(tc["args"], config=config)

                results.append(ToolMessage(
                    content=str(tool_result),
                    tool_call_id=tc["id"]
                ))
        return {"messages": results}
    return mixed_tool_node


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
            tool_interceptors=[OTELContextPropagationInterceptor()])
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


    tracer = trace.get_tracer("langgraph-orchestrator")

    with tracer.start_as_current_span("orchestrator") as span:
        # Set input for the orchestrator span
        span.set_attribute("input.value", task)
        span.set_attribute("langsmith.metadata.task", "orchestration")

        tool_config = {
            "native_tools": [t.name for t in native_tools],
            "mcp_tools": [t.name for t in mcp_tools],
            "llm_model": LLM_MODEL,
            "llm_temperature": LLM_TEMPERATURE,
            "total_tool_count": len(all_tools)
        }
        span.add_event("custom.set_config", attributes=tool_config)

        # Run the orchestrator with LangSmith callbacks (automatic tracing)
        result = await orchestrator.ainvoke(
            {"messages": [HumanMessage(content=task)]},
            config={"run_name": "LangGraph-Mixed-Tools"}
        )

        # Set output for the orchestrator span
        final_message = result["messages"][-1].content
        span.set_attribute("output.value", final_message)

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
