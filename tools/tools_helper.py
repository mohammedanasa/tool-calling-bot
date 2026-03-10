import inspect
import sys
import types
import typing
from typing import Any, Callable, Literal, Optional, Union, get_args, get_origin, get_type_hints


TOOLS: dict[str, dict[str,Any]] = {}

# ---------------------------------------------------------------------------
# Type mapping helpers
# ---------------------------------------------------------------------------

PYTHON_TO_JSON_TYPES = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def _python_type_to_json_schema(tp: Any) -> dict[str, Any]:
    """
    Recursively convert a Python type annotation to a JSON Schema fragment.

    Handles:
      - Primitives:          str, int, float, bool  → {"type": "..."}
      - Optional[T]:         T | None               → unwraps T, marks nullable
      - Union[A, B, ...]:                            → {"anyOf": [...]}  (non-nullable)
      - Literal["a","b"]:                            → {"type":"string","enum":[...]}
      - list[T]:                                     → {"type":"array","items":{...}}
      - dict[K, V]:                                  → {"type":"object","additionalProperties":{...}}
      - Bare list / dict:                            → {"type":"array"} / {"type":"object"}
      - Fallback:                                    → {"type":"string"}
    """
    origin = get_origin(tp)
    args = get_args(tp)

    # ── Literal["a", "b", 1] ────────────────────────────────────────────────
    if origin is Literal:
        # Infer JSON type from the first literal value; fall back to string.
        first = args[0] if args else ""
        json_type = PYTHON_TO_JSON_TYPES.get(type(first), "string")
        return {"type": json_type, "enum": list(args)}

    # ── Optional[T]  ==  Union[T, None] ─────────────────────────────────────
    if origin is Union or origin is types.UnionType:
        non_none = [a for a in args if a is not type(None)]
        nullable = len(non_none) < len(args)            # True when NoneType present

        if len(non_none) == 1:
            # Simple Optional[T]
            schema = _python_type_to_json_schema(non_none[0])
            if nullable:
                # JSON Schema draft-07 style used by most LLM APIs
                schema = {"anyOf": [schema, {"type": "null"}]}
            return schema

        # Union of multiple real types
        any_of = [_python_type_to_json_schema(a) for a in non_none]
        if nullable:
            any_of.append({"type": "null"})
        return {"anyOf": any_of}

    # ── list[T] ──────────────────────────────────────────────────────────────
    if origin is list:
        schema: dict[str, Any] = {"type": "array"}
        if args:
            schema["items"] = _python_type_to_json_schema(args[0])
        return schema

    # ── dict[K, V] ───────────────────────────────────────────────────────────
    if origin is dict:
        schema = {"type": "object"}
        if len(args) >= 2:
            schema["additionalProperties"] = _python_type_to_json_schema(args[1])
        return schema

    # ── Primitives ───────────────────────────────────────────────────────────
    if tp in PYTHON_TO_JSON_TYPES:
        return {"type": PYTHON_TO_JSON_TYPES[tp]}

    # ── Bare generics without args (list, dict) ──────────────────────────────
    if tp is list:
        return {"type": "array"}
    if tp is dict:
        return {"type": "object"}

    # ── Fallback ─────────────────────────────────────────────────────────────
    return {"type": "string"}


# ---------------------------------------------------------------------------
# Docstring parser
# ---------------------------------------------------------------------------

def _parse_param_docs(func: Callable) -> dict[str, str]:
    """
    Extract per-parameter descriptions from a docstring.

    Supports two common styles:

    Sphinx / reStructuredText::

        :param name: Single-line or
            multi-line description.

    Google style::

        Args:
            name: Description that may
                continue here.
    """
    if not func.__doc__:
        return {}

    lines = func.__doc__.expandtabs().splitlines()
    param_docs: dict[str, str] = {}

    # ── Sphinx / reST  (:param name: ...) ────────────────────────────────────
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith(":param ") and ":" in line[7:]:
            # ":param foo: description text"
            after_tag = line[7:]                      # "foo: description text"
            name, _, text = after_tag.partition(":")
            name = name.strip()
            parts = [text.strip()]
            # Collect indented continuation lines
            i += 1
            while i < len(lines):
                cont = lines[i]
                stripped = cont.strip()
                if stripped and not stripped.startswith(":") and cont.startswith("    "):
                    parts.append(stripped)
                    i += 1
                else:
                    break
            param_docs[name] = " ".join(p for p in parts if p)
            continue
        i += 1

    if param_docs:
        return param_docs

    # ── Google style  (Args:\n    name: ...) ─────────────────────────────────
    in_args = False
    current_param: str | None = None
    current_parts: list[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped in ("Args:", "Arguments:", "Parameters:"):
            in_args = True
            continue
        if in_args:
            if not stripped or (stripped.endswith(":") and not line.startswith(" " * 6)):
                # New section or blank line → stop
                break
            # Top-level param line has 4-space indent; deeper = continuation
            if line.startswith("    ") and not line.startswith("        "):
                if current_param:
                    param_docs[current_param] = " ".join(current_parts)
                name, _, text = stripped.partition(":")
                current_param = name.strip()
                current_parts = [text.strip()] if text.strip() else []
            elif line.startswith("        ") and current_param:
                current_parts.append(stripped)

    if current_param:
        param_docs[current_param] = " ".join(current_parts)

    return param_docs


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------

def build_tool_definition(func: Callable) -> dict[str, Any]:
    """Build a tool definition from a function's type hints and docstring."""

    hints = get_type_hints(func, include_extras=True)
    hints.pop("return", None)

    sig = inspect.signature(func)
    param_docs = _parse_param_docs(func)

    properties: dict[str, Any] = {}
    for param_name, param_type in hints.items():
        schema = _python_type_to_json_schema(param_type)
        doc = param_docs.get(param_name, "")
        if doc:
            schema["description"] = doc
        properties[param_name] = schema

    # A param is required when it has a type annotation AND no default value.
    required = [
        name
        for name, param in sig.parameters.items()
        if name in hints and param.default is inspect.Parameter.empty
    ]

    # Use the first non-empty line of the docstring as the tool description.
    description = ""
    if func.__doc__:
        for line in func.__doc__.splitlines():
            stripped = line.strip()
            if stripped:
                description = stripped
                break

    return {
        "type": "function",
        "function": {
            "name": func.__name__,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }



def tool(func: Callable) -> Callable:
    TOOLS[func.__name__] = {"definition": build_tool_definition(func), "handler": func}
    return func