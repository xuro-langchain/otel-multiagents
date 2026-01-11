"""
Native Python research agent using OpenAI's websearch and think tools.
No LangChain dependencies - only langsmith.wrappers.wrap_openai() for tracing.
"""

import os
from openai import OpenAI
from langsmith import wrappers, traceable, get_current_run_tree


@traceable(run_type="chain", name="research_iteration")
def research_iteration(
    client: OpenAI,
    topic: str,
    instructions: str,
    previous_findings: str = None,
    iteration_num: int = 1,
    max_output_tokens: int = 4000
) -> dict:
    """
    Single research iteration - makes one API call to gather information.

    Args:
        client: Wrapped OpenAI client
        topic: The topic to research
        instructions: System instructions for the research
        previous_findings: Results from previous iterations (if any)
        iteration_num: Current iteration number
        max_output_tokens: Maximum tokens for this iteration

    Returns:
        Dict with 'output', 'is_complete', and 'metadata'
    """
    
    run = get_current_run_tree()
    if run and run.metadata is not None:
        run.metadata["continuation_research"] = previous_findings is not None
    
    # Define the tools for OpenAI Responses API
    tools = [
        {
            "type": "web_search_preview_2025_03_11"
        },
        {
            "type": "function",
            "name": "research_complete",
            "description": "Call this when you have gathered sufficient information and the research is complete. Only use when you are confident the research comprehensively addresses the topic.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Brief explanation of why the research is complete"
                    }
                },
                "required": ["reason"],
                "additionalProperties": False
            }
        }
    ]

    # Build the input based on whether we have previous findings
    if previous_findings:
        input_text = f"""Continue researching: {topic}

Previous findings (iteration {iteration_num - 1}):
{previous_findings}

For this iteration ({iteration_num}), focus on:
- Filling in gaps or expanding on key points
- Adding more sources and evidence
- Exploring different perspectives
- Refining the analysis"""
    else:
        input_text = f"Research this topic: {topic}"

    # Make the API call
    response = client.responses.create(
        model="gpt-4o",
        instructions=instructions,
        input=input_text,
        tools=tools,
        temperature=0.1,
        max_output_tokens=max_output_tokens,
    )

    # Extract the response content and check for research_complete call
    # The response.output is a list of items (web_search_call, message, function_call, etc.)
    output_text = ""
    is_complete = False
    completion_reason = None

    if hasattr(response, 'output') and response.output:
        for item in response.output:
            item_type = getattr(item, 'type', None)

            # Extract text from message items
            if item_type == 'message':
                if hasattr(item, 'content') and item.content:
                    for content_item in item.content:
                        if hasattr(content_item, 'type') and content_item.type == 'output_text':
                            if hasattr(content_item, 'text'):
                                output_text += content_item.text

            # Check for function_call to research_complete
            elif item_type == 'function_call':
                if hasattr(item, 'name') and item.name == 'research_complete':
                    if hasattr(item, 'status') and item.status == 'completed':
                        is_complete = True
                        # Extract reason from arguments
                        if hasattr(item, 'arguments'):
                            try:
                                import json
                                args = json.loads(item.arguments)
                                completion_reason = args.get('reason', 'Research complete')
                            except:
                                completion_reason = 'Research complete'

    return {
        "output": output_text or "No content returned",
        "is_complete": is_complete,
        "metadata": {
            "iteration": iteration_num,
            "response_id": getattr(response, 'id', None),
            "completion_reason": completion_reason
        }
    }


@traceable(run_type="chain", name="research_agent")
def run(topic: str, depth: str = "comprehensive") -> str:
    # Wrap OpenAI client with LangSmith tracing
    client = wrappers.wrap_openai(
        OpenAI(api_key=os.environ.get("OPENAI_API_KEY")),
        tracing_extra={"metadata": {"agent": "native_research_agent"}},
        chat_name="OpenAI"
    )

    # Build the research prompt based on depth
    # Depth determines number of iterations
    depth_config = {
        "quick": {
            "description": "Provide a brief overview with 2-3 key points and sources.",
            "iterations": 1
        },
        "standard": {
            "description": "Provide a balanced analysis with 5-7 key points, supporting evidence, and sources.",
            "iterations": 2
        },
        "comprehensive": {
            "description": "Provide thorough, detailed analysis with multiple perspectives, extensive evidence, and comprehensive sources.",
            "iterations": 3
        }
    }

    config = depth_config.get(depth, depth_config["comprehensive"])
    max_iterations = config["iterations"]

    system_instructions = f"""You are an expert research analyst. Your task is to research the given topic thoroughly.

Research approach:
1. Use the websearch tool to gather information from multiple reliable sources
2. Use the think tool sparingly to record your research strategy and key insights
3. Synthesize findings into a clear, well-structured report
4. Include sources and citations
5. Call the research_complete tool when you have comprehensively covered the topic and gathered sufficient information

Depth level: {config['description']}

Guidelines:
- Prioritize authoritative and recent sources
- Present multiple perspectives when relevant
- Be objective and fact-based
- Cite sources clearly
- Organize information logically
- You can continue researching across multiple iterations if needed
- Only call research_complete when you are confident the research fully addresses the topic"""

    # Run research iterations
    all_findings = []
    previous_output = None

    for iteration in range(1, max_iterations + 1):
        result = research_iteration(
            client=client,
            topic=topic,
            instructions=system_instructions,
            previous_findings=previous_output,
            iteration_num=iteration,
            max_output_tokens=4000  # Fixed token limit for all depths
        )

        all_findings.append(result["output"])
        previous_output = result["output"]

        # If research is complete, break early
        if result["is_complete"] and iteration < max_iterations:
            break

    # For multiple iterations, combine the findings
    # For now with 1 iteration, just return the single result
    if len(all_findings) == 1:
        return all_findings[0]
    else:
        # Combine multiple iterations
        combined = "\n\n---\n\n".join([
            f"### Research Iteration {i+1}\n{finding}"
            for i, finding in enumerate(all_findings)
        ])
        return combined


if __name__ == "__main__":
    # Test the research agent
    result = run("Latest developments in LangGraph and LangChain", depth="standard")
    print(result)
