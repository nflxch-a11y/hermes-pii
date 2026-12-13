"""S4: map tool results to tool names and withhold ``memory`` tool results on cloud routes.

The host's ``memory`` tool result echoes entry text (``patched_entries``, ``replaced_entries``,
``current_entries`` on overflow, ``closest_entries``). On cloud routes the whole result is replaced
with a fixed line that keeps only the write status, read from a top-level boolean ``success``
when the result parses as JSON.

Mapping per request shape:
- Chat Completions: ``tool`` message ``tool_call_id`` -> assistant ``tool_calls[].id`` / ``function.name``
- Anthropic Messages: ``tool_result.tool_use_id`` -> ``tool_use.id`` / ``tool_use.name``
- Responses: ``function_call_output.call_id`` -> ``function_call.call_id`` / ``function_call.name``
Results whose call cannot be resolved are left to the ordinary tool-output redaction.
"""
import json

MEMORY_TOOL_NAME = "memory"


def memory_result_marker(status):
    return f"[hermes-pii: memory tool result withheld on cloud routes — the write status is: {status}]"


MEMORY_RESULT_MARKERS = frozenset(memory_result_marker(s) for s in ("ok", "error", "unknown"))


def _content_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces = []
        for part in content:
            if isinstance(part, str):
                pieces.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                pieces.append(part["text"])
        return "".join(pieces)
    return None


def write_status(content):
    """``ok`` / ``error`` from a top-level JSON ``success`` boolean, else ``unknown``."""
    text = _content_text(content)
    if not text:
        return "unknown"
    try:
        parsed = json.loads(text)
    except (ValueError, TypeError):
        return "unknown"
    if isinstance(parsed, dict) and isinstance(parsed.get("success"), bool):
        return "ok" if parsed["success"] else "error"
    return "unknown"


def memory_call_ids(request, tool_name=MEMORY_TOOL_NAME):
    ids = set()
    for key in ("messages", "input"):
        items = request.get(key)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            calls = item.get("tool_calls")
            if isinstance(calls, list):  # Chat Completions
                for call in calls:
                    function = call.get("function") if isinstance(call, dict) else None
                    if isinstance(function, dict) and function.get("name") == tool_name:
                        ids.add(call.get("id"))
            if item.get("type") == "function_call" and item.get("name") == tool_name:  # Responses
                ids.add(item.get("call_id"))
            content = item.get("content")
            if isinstance(content, list):  # Anthropic Messages
                for part in content:
                    if (isinstance(part, dict) and part.get("type") == "tool_use"
                            and part.get("name") == tool_name):
                        ids.add(part.get("id"))
    return {value for value in ids if isinstance(value, str) and value}


def replace_memory_results(request):
    """Copy of ``request`` with every resolvable ``memory`` tool result replaced. ``(request, count)``."""
    ids = memory_call_ids(request)
    if not ids:
        return request, 0
    count = 0
    updated = dict(request)
    for key in ("messages", "input"):
        items = updated.get(key)
        if not isinstance(items, list):
            continue
        new_items = list(items)
        for index, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            if item.get("role") == "tool" and item.get("tool_call_id") in ids and "content" in item:
                new_items[index] = {**item, "content": memory_result_marker(write_status(item["content"]))}
                count += 1
            elif item.get("type") == "function_call_output" and item.get("call_id") in ids and "output" in item:
                new_items[index] = {**item, "output": memory_result_marker(write_status(item["output"]))}
                count += 1
            elif isinstance(item.get("content"), list):
                parts = list(item["content"])
                changed = False
                for part_index, part in enumerate(parts):
                    if (isinstance(part, dict) and part.get("type") == "tool_result"
                            and part.get("tool_use_id") in ids):
                        parts[part_index] = {**part, "content": memory_result_marker(write_status(part.get("content")))}
                        changed = True
                        count += 1
                if changed:
                    new_items[index] = {**item, "content": parts}
        updated[key] = new_items
    return updated, count
