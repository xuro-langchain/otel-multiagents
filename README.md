# Multi-Agent Orchestration with OpenTelemetry Tracing

A multi-agent orchestration system that combines LangGraph, CrewAI, and native Python agents with full distributed tracing via OpenTelemetry and LangSmith.

## Features

- **Hybrid Agent Architecture**: Orchestrate multiple AI frameworks (LangGraph, CrewAI, native Python) in a single workflow
- **Distributed Tracing**: End-to-end observability across all agent interactions using OpenTelemetry with LangSmith export
- **MCP Protocol**: CrewAI agents exposed as tools via Model Context Protocol over HTTP
- **ReAct Pattern**: LangGraph-based orchestrator using the ReAct (Reasoning + Acting) agent pattern
- **Native Research Agent**: Direct OpenAI integration with websearch capabilities, no framework dependencies

## Architecture

```
┌─────────────────────────────────────────┐
│   LangGraph Orchestrator (ReAct Agent)  │
│   - Coordinates tool execution          │
│   - OpenTelemetry tracing               │
└───────────┬─────────────────────────────┘
            │
            ├──────────────┬──────────────┐
            │              │              │
            ▼              ▼              ▼
    ┌───────────┐  ┌──────────────┐  ┌──────────┐
    │  Native   │  │  CrewAI MCP  │  │   Other  │
    │ Research  │  │    Server    │  │ MCP Tools│
    │   Agent   │  │  (FastMCP)   │  │          │
    └───────────┘  └──────────────┘  └──────────┘
         │                │
         │                │
         └────────┬───────┘
                  ▼
          ┌──────────────┐
          │  LangSmith   │
          │   (OTLP)     │
          └──────────────┘
```

## Components

### 1. LangGraph Orchestrator (`langgraph/orchestrator.py`)
- Coordinates task execution using ReAct agent pattern
- Binds and manages multiple tools (native + MCP)
- Propagates OpenTelemetry context across service boundaries
- Automatic tracing via LangGraph's native OTEL support

### 2. CrewAI MCP Server (`crewai/crew_mcp_agent.py`)
- Exposes CrewAI agents as MCP tools over HTTP
- Implements distributed tracing with context extraction
- Provides `write_content` tool for content generation tasks
- Instrumented with OpenInference for detailed CrewAI tracing

### 3. Native Research Agent (`native/research_agent.py`)
- Direct OpenAI integration using Responses API with websearch
- Multi-iteration research with continuation support
- Minimal dependencies (no LangChain/LangGraph)
- LangSmith tracing via `wrap_openai()`

### 4. OpenTelemetry Setup (`otel.py`)
- Shared OTEL configuration for all services
- Exports traces to LangSmith via OTLP HTTP exporter
- Handles TracerProvider lifecycle management

### 5. Debug Tools (`debug/`)
- `query_traces.py`: Query and analyze traces from LangSmith
- `test_span_order.py`: Validate span ordering and relationships
- `check_metadata.py`: Inspect trace metadata and attributes

## Setup

1. Clone the repository and create virtual environments:

```bash
# Create virtual environments for each component
cd langgraph && python -m venv .venv && source .venv/bin/activate
pip install -e .
deactivate

cd ../crewai && python -m venv .venv && source .venv/bin/activate
pip install -e .
deactivate
```

2. Configure environment variables:

```bash
cp .env.example .env
# Edit .env with your API keys:
# - OPENAI_API_KEY
# - LANGSMITH_API_KEY
# - LANGSMITH_PROJECT
```

3. Set up tracing (optional but recommended):

The system automatically exports traces to LangSmith when configured. Environment variables:
- `LANGSMITH_TRACING=true`: Enable LangSmith tracing
- `LANGSMITH_OTEL_ENABLED=true`: Use OpenTelemetry for tracing
- `LANGSMITH_OTEL_ONLY=true`: Skip LangSmith SDK, use OTEL only

## Usage

### Run the full system

```bash
./run.sh
```

This script:
1. Starts the CrewAI MCP server on `localhost:8000`
2. Runs the LangGraph orchestrator with both native and MCP tools
3. Handles graceful shutdown of all services

### Run components individually

**Native Research Agent:**
```bash
cd native
python research_agent.py
```

**CrewAI MCP Server:**
```bash
cd crewai
source .venv/bin/activate
python crew_mcp_agent.py
```

**LangGraph Orchestrator:**
```bash
cd langgraph
source .venv/bin/activate
python orchestrator.py
```

### Example Tasks

Modify the task in `langgraph/orchestrator.py` or pass as argument:

```python
# Research only (uses native_research_tool)
task = "Research the latest developments in LangGraph"

# Research + Writing (uses both native_research_tool and write_content)
task = "Research AI agent frameworks and write a technical summary"

# Writing only (uses write_content MCP tool)
task = "Write a professional blog post about distributed tracing"
```

## Tracing and Observability

All agent interactions are traced with OpenTelemetry and exported to LangSmith:

- View traces at https://smith.langchain.com
- Each span includes rich metadata (inputs, outputs, tool calls)
- Distributed traces show end-to-end execution across services
- Automatic span ordering and parent-child relationships

### Trace Hierarchy

```
orchestrator (LangGraph)
├── agent (ReAct reasoning)
├── tools (tool execution)
│   ├── native_research_tool
│   │   ├── research_iteration
│   │   │   ├── OpenAI Responses API call
│   │   │   └── websearch calls
│   │   └── research_iteration (if multi-iteration)
│   └── crewai.write_content (MCP)
│       └── CrewAI spans (auto-instrumented)
│           ├── crew execution
│           ├── agent thinking
│           └── task completion
└── agent (final synthesis)
```

## Configuration

### LLM Settings
- Model: `gpt-4o-mini` (orchestrator, CrewAI)
- Research: `gpt-4o` with Responses API
- Temperature: 0 (deterministic)

### Research Depths
- `quick`: 1 iteration, 2-3 key points
- `standard`: 2 iterations, 5-7 key points
- `comprehensive`: 3 iterations, extensive analysis

### MCP Server
- Default port: 8000
- Transport: Streamable HTTP
- Tools: `write_content` (expandable)

## Requirements

- Python 3.11+
- OpenAI API key
- LangSmith API key (for tracing)
- Dependencies managed via `pyproject.toml` in each component directory

## License

See LICENSE file for details.
