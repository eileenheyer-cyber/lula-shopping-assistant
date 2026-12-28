"""
Checks for the shared tool-calling loop (shared/agent_loop.py) with a
fake OpenAI client: free, no network, no API key needed.

    python -m tests.test_agent_loop
"""

import os
import sys
from types import SimpleNamespace

# Free test with a fake model: never send traces to Langfuse.
# Set before the import below, which creates the Langfuse client.
os.environ["LANGFUSE_TRACING_ENABLED"] = "false"

from shared.agent_loop import run_agent

failures = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"{'PASS' if condition else 'FAIL'}  {name}" + (f"  ({detail})" if detail and not condition else ""))
    if not condition:
        failures.append(name)


def function_call(call_id: str) -> SimpleNamespace:
    return SimpleNamespace(type="function_call", name="search_products",
                           arguments='{"query": "Kerze"}', call_id=call_id)


def reply(response_id: str, output: list, text: str = "") -> SimpleNamespace:
    return SimpleNamespace(id=response_id, output=output, output_text=text)


class FakeClient:
    """Returns prepared responses in order and records every request."""

    def __init__(self, responses: list):
        self.queue = list(responses)
        self.requests = []
        self.responses = SimpleNamespace(create=self.create)

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return self.queue.pop(0)


def fake_tool(name: str, arguments: str) -> str:
    return '{"products": []}'


# 1. Normal flow: one tool round, then an answer
client = FakeClient([
    reply("r1", [function_call("c1")]),
    reply("r2", [SimpleNamespace(type="message")], "Hier sind Kerzen."),
])
result = run_agent("Kerzen?", instructions="test", tools=[], run_tool=fake_tool,
                   reminder="Answer in the customer's language.", client=client)
check("Answer comes from the final response", result["answer"] == "Hier sind Kerzen.")
check("The tool call is logged", len(result["tool_calls"]) == 1)
second = client.requests[1]["input"]
check("Tool result is sent back with its call_id",
      second[0]["type"] == "function_call_output" and second[0]["call_id"] == "c1")
check("Reminder is a fixed developer note, not the user's message",
      second[-1] == {"role": "developer", "content": "Answer in the customer's language."})
check("Conversation continues from the previous response",
      client.requests[1]["previous_response_id"] == "r1")

# 2. Round limit: the model keeps asking for tools
client = FakeClient([
    reply("r1", [function_call("c1")]),
    reply("r2", [function_call("c2")]),
    reply("r3", [SimpleNamespace(type="message")], "Final answer."),
])
result = run_agent("Kerzen?", instructions="test", tools=[], run_tool=fake_tool,
                   max_rounds=1, client=client)
last = client.requests[-1]
check("At the limit, a final call is made without tools", last.get("tool_choice") == "none")
check("Pending tool calls are closed before the final call", last["input"][0]["call_id"] == "c2")
check("The user still gets an answer", result["answer"] == "Final answer.")

print("-" * 60)
print(f"{len(failures)} failed" if failures else "All checks passed")
sys.exit(1 if failures else 0)
