"""
Shared OpenTelemetry setup for distributed tracing
Based on: https://docs.langchain.com/langsmith/trace-with-opentelemetry
"""
import os
import sys
import logging
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter


logging.getLogger('opentelemetry.attributes').setLevel(logging.ERROR)


def setup_otel(service_name: str = "default-service", project_name: str = None):
    """
    Set up OpenTelemetry with LangSmith exporter

    Args:
        service_name: Name of the service for the tracer
        project_name: LangSmith project name (defaults to LANGSMITH_PROJECT env var)
    """
    # Check if a provider already exists
    existing_provider = trace.get_tracer_provider()

    # Use provided project_name or fall back to env var
    langsmith_project = project_name or os.getenv("LANGSMITH_PROJECT", "default")

    # Only create and set a new provider if one doesn't exist yet
    # or if it's the default ProxyTracerProvider
    if existing_provider.__class__.__name__ == "ProxyTracerProvider":
        print(f"[OTEL] Creating new TracerProvider for {service_name}", file=sys.stderr)
        print(f"[OTEL] LangSmith Project: {langsmith_project}", file=sys.stderr)
        # Create provider
        provider = TracerProvider()
        trace.set_tracer_provider(provider)

        # OTLP exporter to LangSmith
        otlp_exporter = OTLPSpanExporter(
            endpoint="https://api.smith.langchain.com/otel/v1/traces",
            headers={
                "x-api-key": os.getenv("LANGSMITH_API_KEY"),
                "Langsmith-Project": langsmith_project
            }
        )

        # Add exporter after provider is set
        processor = BatchSpanProcessor(otlp_exporter)
        provider.add_span_processor(processor)

    else:
        print(f"[OTEL] Using existing TracerProvider: {existing_provider.__class__.__name__}", file=sys.stderr)
        provider = existing_provider

    # Return tracer
    return trace.get_tracer(service_name)
