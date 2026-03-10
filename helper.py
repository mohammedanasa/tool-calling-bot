import json
from typing import Any
from tools import tools
from tools.tools_helper import TOOLS
from google import genai
from google.genai import types
import sys

def build_gemini_tools() -> types.Tool:
    """Convert the TOOLS registry into a Gemini Tool definition."""
    function_declarations = [
        {
            "name":        t["definition"]["function"]["name"],
            "description": t["definition"]["function"]["description"],
            "parameters":  t["definition"]["function"]["parameters"],
        }
        for t in TOOLS.values()
    ]
    return types.Tool(function_declarations=function_declarations)



def _proto_to_python(value) -> Any:
    """Recursively convert proto MapComposite / ListComposite to plain Python."""
    # Handles: MapComposite → dict, ListComposite → list, scalars → as-is
    if hasattr(value, "items"):          # MapComposite (dict-like)
        return {k: _proto_to_python(v) for k, v in value.items()}
    if hasattr(value, "__iter__") and not isinstance(value, (str, bytes)):
        return [_proto_to_python(v) for v in value]
    return value

import time
from google.genai.errors import ClientError


def run_conversation(
    client: genai.Client,
    initial_prompt: str,
    model: str = "gemini-2.0-flash",
    max_retries: int = 3,
) -> None:
    """Run the agentic conversation loop with the Gemini model."""
    contents = [types.Content(role="user", parts=[types.Part(text=initial_prompt)])]
    config = types.GenerateContentConfig(
        tools=[build_gemini_tools()],
        system_instruction=(
            "You are a helpful assistant with access to file system tools. "
            "When asked to write, create, or save content, always use the Write tool to persist it to a file, then confirm the filename to the user. "
            "When asked to read, check, or review a file, always use the Read tool to fetch its contents before responding."
        ),
    )

    while True:
        # ── API call with retry on 429 ────────────────────────────────────────
        response = None
        for attempt in range(max_retries):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
                break  # success — exit retry loop

            except ClientError as e:
                if e.code == 429:
                    # Parse the suggested retry delay from the error if available
                    retry_delay = _parse_retry_delay(e) or (10 * (attempt + 1))
                    print(f"Rate limited. Retrying in {retry_delay}s... (attempt {attempt + 1}/{max_retries})")
                    time.sleep(retry_delay)
                else:
                    print(f"API error {e.code}: {e.message}", file=sys.stderr)
                    return

        if response is None:
            print("Max retries exceeded. Please check your quota.", file=sys.stderr)
            return

        # ── Guard against empty responses ─────────────────────────────────────
        if not response.candidates:
            print("No candidates in response.", file=sys.stderr)
            return

        model_turn = response.candidates[0].content
        contents.append(model_turn)

        function_call_parts = [
            p for p in model_turn.parts
            if p.function_call and p.function_call.name
        ]

        if not function_call_parts:
            print(response.text)
            break

        # ── Execute tool calls ─────────────────────────────────────────────────
        tool_results = []
        for part in function_call_parts:
            fc = part.function_call
            args = _proto_to_python(fc.args)

            if fc.name not in TOOLS:
                print(f"Warning: model called unknown tool '{fc.name}'", file=sys.stderr)
                result = f"Unknown function: {fc.name}"
            else:
                try:
                    result = TOOLS[fc.name]["handler"](**args)
                except Exception as e:
                    result = f"Tool error in '{fc.name}': {e}"
                    print(result, file=sys.stderr)

            tool_results.append(
                types.Part(
                    function_response=types.FunctionResponse(
                        name=fc.name,
                        response={"result": result},
                    )
                )
            )

        contents.append(types.Content(role="user", parts=tool_results))


def _parse_retry_delay(error: ClientError) -> int | None:
    """Extract the suggested retryDelay (in seconds) from a 429 ClientError."""
    try:
        details = error.details.get("error", {}).get("details", [])
        for detail in details:
            if detail.get("@type", "").endswith("RetryInfo"):
                delay_str = detail.get("retryDelay", "")  # e.g. "26s"
                return int(delay_str.rstrip("s"))
    except Exception:
        pass
    return None