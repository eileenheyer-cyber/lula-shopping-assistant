# Lula, a shopping assistant built not to invent products

Lula is an AI shopping assistant for [LUANDLA](https://luandla.de), my own small German online shop for gifts and home products. The model understands the customer and writes the answer. Products, prices and budget limits come from code and live shop data.

**[Read the project page](https://eileenheyer-cyber.github.io/lula-shopping-assistant/)**: how I decided what the model may do, how search and knowledge work, how I tested it, and what I don't know yet.

![Lula recommends two candles under 30 euros](lula.jpg)

## Status

Built and tested. A one-month trial in the shop is planned for January 2027, so there are no results from real customers yet.

## What is in this repository

| File | What it shows |
|---|---|
| `index.html` | The project page |
| `shared/agent_loop.py` | The tool-calling loop: the model asks for a tool, the code runs it, for at most four rounds |
| `shared/observability.py` | Monitoring with Langfuse; email addresses and phone numbers are masked before anything is sent |
| `tests/test_agent_loop.py` | Tests for the loop with a fake model |

This is a selection. The full project stays private because it belongs to a running shop: Lula's instructions, the shop knowledge and the protection of the public chat. I'm happy to walk through it on a call.

## Run the test

It is free and needs no API key.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m tests.test_agent_loop
```

## How it was built

I set the goals and shop rules, structured the knowledge, approved the test questions, judged the answers and made the final decisions. The code was written with Claude Code as an AI coding assistant.

## Contact

Yuanyuan Zhang, [LinkedIn](https://www.linkedin.com/in/yuanyuan-zhang-876176242/)
