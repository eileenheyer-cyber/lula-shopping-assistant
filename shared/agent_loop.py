# agent_loop.py is the tool-calling loop every LUANDLA agent uses.
#
# run_agent() works the same for any agent; only the instructions
# (system prompt) and the tools differ:
# 1. Send the message, the instructions and the available tools
#    to the model.
# 2. If the model asks for a tool, run it and send the result back.
# 3. Repeat until the model writes its final answer.
#
# previous_response_id lets OpenAI keep the conversation history,
# so follow-up questions ("und etwas günstiger?") work.
#
# Tracing (shared/observability.py): the OpenAI client comes from
# Langfuse's wrapper, so every model call is recorded with model,
# tokens and cost. Each tool call is recorded as its own step.

import json
import os
from collections.abc import Callable

from dotenv import load_dotenv
from langfuse.openai import OpenAI

from shared.observability import langfuse

load_dotenv()

# Chat model: set OPENAI_MODEL in .env to switch without code changes
MODEL = os.getenv("OPENAI_MODEL", "gpt-6.1-terra")

# Reasoning depth for GPT-5 and later models (low = faster answers).
# Older models such as gpt-4.1 do not accept this setting.
REASONING_EFFORT = os.getenv("OPENAI_REASONING_EFFORT", "low")

# Safety limit: maximum tool rounds per message
MAX_TOOL_ROUNDS = 4

_client = None


def get_client() -> OpenAI:
    """Create the OpenAI client on first use (not at import time)."""
    global _client
    if _client is None:
        _client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    return _client


def _readable(text: str):
    """JSON text as data (easier to read in a trace), other text as is."""
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return text


def _run_tool_traced(run_tool: Callable[[str, str], str], call) -> str:
    """Run one tool call and record it as a 'tool' step in the trace.
    call_id links the step to the model output that requested it.
    A tool error is marked as a warning, so failing calls are easy to find."""
    name, arguments = call.name, call.arguments
    with langfuse.start_as_current_observation(
        as_type="tool",
        name=name,
        input=_readable(arguments),
        metadata={"call_id": call.call_id},
    ) as step:
        result = run_tool(name, arguments)
        output = _readable(result)
        step.update(output=output)
        if isinstance(output, dict) and "error" in output:
            step.update(level="WARNING", status_message=str(output["error"]))
    return result


def model_options() -> dict:
    if MODEL.startswith(("gpt-5", "gpt-6", "o")):
        return {"reasoning": {"effort": REASONING_EFFORT}}
    return {}


def run_agent(
    message: str,
    *,
    instructions: str,
    tools: list,
    run_tool: Callable[[str, str], str],
    previous_response_id: str | None = None,
    reminder: str | None = None,
    max_rounds: int = MAX_TOOL_ROUNDS,
    client: OpenAI | None = None,
) -> dict:
    """
    Run one message through an agent and return:

    - answer: the agent's reply
    - response_id: pass this back as previous_response_id
      to continue the conversation
    - tool_calls: the tools the agent ran (for testing and logs)

    instructions: the agent's system prompt
    tools:        tool definitions the model may call
    run_tool:     function(name, arguments_json) -> result_json
    reminder:     optional fixed developer note sent after each tool
                  round (never put user text in it: that would give
                  the user's words more authority)
    """

    client = client or get_client()
    tool_log = []

    def create(input_items, previous_id, **extra):
        return client.responses.create(
            name="generate-response",  # step name in the trace (read by Langfuse, not sent to OpenAI)
            model=MODEL,
            instructions=instructions,
            input=input_items,
            tools=tools,
            previous_response_id=previous_id,
            **model_options(),
            **extra,
        )

    def with_reminder(items):
        if reminder:
            items.append({"role": "developer", "content": reminder})
        return items

    response = create(message, previous_response_id)

    for _ in range(max_rounds):

        calls = [item for item in response.output if item.type == "function_call"]
        if not calls:
            break

        tool_outputs = []
        for call in calls:
            tool_log.append({"tool": call.name, "arguments": call.arguments})
            tool_outputs.append({
                "type": "function_call_output",
                "call_id": call.call_id,
                "output": _run_tool_traced(run_tool, call),
            })

        # Send the tool results back; the model continues from there
        response = create(with_reminder(tool_outputs), response.id)

    # Round limit reached while the model still wants tools: ask for
    # a final answer without tools, so the user never gets an empty reply
    pending = [item for item in response.output if item.type == "function_call"]
    if pending:
        closing = [
            {
                "type": "function_call_output",
                "call_id": item.call_id,
                "output": '{"error": "Tool limit reached for this message."}',
            }
            for item in pending
        ]
        response = create(with_reminder(closing), response.id, tool_choice="none")

    return {
        "answer": response.output_text,
        "response_id": response.id,
        "tool_calls": tool_log,
    }
