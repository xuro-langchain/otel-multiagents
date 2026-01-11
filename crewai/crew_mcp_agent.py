"""
CrewAI MCP Server with OpenTelemetry Tracing

This MCP server exposes CrewAI crews as tools via HTTP.
Traces are sent to a separate LangSmith project (paypal-crewai-subagent) for clean separation.
Includes metadata to reference the calling orchestrator for correlation.

Based on: https://docs.langchain.com/langsmith/trace-with-opentelemetry
"""
import asyncio
import sys
import os
from pathlib import Path
from typing import Any
from dotenv import load_dotenv

from mcp.server.fastmcp import FastMCP, Context
from mcp.types import TextContent

# OpenTelemetry for tracing
from opentelemetry import trace

from openinference.instrumentation.crewai import CrewAIInstrumentor

# Add parent directory to path for shared otel_setup
sys.path.insert(0, str(Path(__file__).parent.parent))
from otel import setup_otel

load_dotenv()

# CRITICAL: Set up OTEL TracerProvider + LangSmith exporter BEFORE importing CrewAI
# Use dedicated project for CrewAI traces
tracer = setup_otel(service_name="crewai-mcp-server", project_name="paypal-crewai-subagent")

# Instrument CrewAI with OpenInference, passing our tracer provider to avoid conflicts
tracer_provider = trace.get_tracer_provider()
CrewAIInstrumentor().instrument(tracer_provider=tracer_provider)

print("[CREWAI] Instrumented CrewAI with OpenInference", file=sys.stderr)

# NOW import CrewAI after OTEL is configured
from crewai import Agent, Task, Crew, Process
from crewai.tools import tool
from langchain_openai import ChatOpenAI

# Configuration
LLM_MODEL = "gpt-4o-mini"
LLM_TEMPERATURE = 0
SERVER_PORT = 8000

# Initialize FastMCP server
mcp = FastMCP("crewai-mcp-server")

# LLM instance
llm = ChatOpenAI(model=LLM_MODEL, temperature=LLM_TEMPERATURE)


# Trace crew execution with metadata for source tracking
async def trace_crew(
    crew_name: str,
    tool_name: str,
    inputs: dict,
    agent: Agent,
    task: Task,
    ctx: Context
) -> str:
    """
    Execute crew with tracing. Adds metadata to reference calling orchestrator.

    Creates a new trace in paypal-crewai-subagent project with metadata
    linking back to the orchestrator trace.
    """
    # Extract calling source metadata from headers if present
    calling_source = None
    calling_trace_id = None

    request = ctx.request_context.request
    if request:
        headers = dict(request.headers)
        # Look for custom headers from orchestrator
        calling_source = headers.get("x-calling-source", "unknown")
        calling_trace_id = headers.get("x-calling-trace-id")

    # Start a new trace (not connected to orchestrator)
    with tracer.start_as_current_span(f"crewai.{tool_name}") as span:
        # Add clean metadata for LangSmith UI using their convention
        span.set_attribute("langsmith.metadata.crew_name", crew_name)
        span.set_attribute("langsmith.metadata.tool_name", tool_name)
        span.set_attribute("langsmith.metadata.calling_source", calling_source)
        if calling_trace_id:
            span.set_attribute("langsmith.metadata.orchestrator_trace_id", calling_trace_id)
            span.set_attribute("langsmith.metadata.orchestrator_project", "paypal-multiagent")

        # Set clean inputs for LangSmith UI
        span.set_attribute("input.value", str(inputs))

        # Add individual input fields for better display
        for key, value in inputs.items():
            span.set_attribute(f"langsmith.metadata.input_{key}", str(value))

        crew = Crew(
            agents=[agent],
            tasks=[task],
            process=Process.sequential,
            verbose=True,
            name=crew_name
        )

        result = crew.kickoff(inputs=inputs)

        # Set clean output for LangSmith UI
        output = result.raw if hasattr(result, 'raw') else str(result)
        span.set_attribute("output.value", output)  # Full output

        # Add summary for quick viewing
        output_preview = output[:200] + "..." if len(output) > 200 else output
        span.set_attribute("langsmith.metadata.output_preview", output_preview)
        span.set_attribute("langsmith.metadata.output_length", len(output))

        return output


# Define CrewAI tool for tracking agent thinking
@tool("Think")
def think(thought: str) -> str:
    """Records a thought, plan, or observation during task execution.

    IMPORTANT: Use this tool sparingly - MAXIMUM 1-2 times per task.
    Only use when you have a critical insight or need to note a major decision.

    Good use cases:
    - Recording your overall strategy at the start (1 time)
    - Noting a critical insight or decision point (1 time max)

    Do NOT use for:
    - Every small step or observation
    - Routine information gathering
    - Minor details or facts

    Args:
        thought: Your thought, plan, observation, or note about the current task

    Returns:
        Confirmation that the thought was recorded
    """
    return f"Thought recorded: {thought}"


@mcp.tool()
async def write_content(subject: str, ctx: Context, style: str = "professional") -> str:
    """Write engaging content on a given subject.

    Args:
        subject: The subject to write about
        ctx: MCP context with request headers for distributed tracing
        style: Writing style (e.g., formal, casual, technical)
    """
    # Configure writer agent
    writer = Agent(
        role="Content Writer",
        goal="Create engaging and informative content",
        backstory="You are a skilled writer who creates clear, compelling content.",
        llm=llm,
        verbose=True,
        tools=[think]
    )

    task = Task(
        description=f"Write {style} content about: {subject}",
        expected_output=f"Well-written {style} content",
        agent=writer
    )

    return await trace_crew(crew_name="Writing Crew", tool_name="write_content", inputs={"subject": subject, "style": style}, agent=writer, task=task, ctx=ctx)


if __name__ == "__main__":
    # Run as HTTP server using streamable HTTP transport
    print(f"✓ Starting CrewAI MCP HTTP Server on http://localhost:{SERVER_PORT}", file=sys.stderr)
    mcp.run(transport="streamable-http")

