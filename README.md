# Lula, a shopping assistant built to understand customer questions and drive sales

Lula is an AI shopping assistant for [LUANDLA](https://luandla.de), my own small German online shop for gifts and home products. The model understands the customer and writes the answer. Products, prices and budget limits come from code and live shop data.

**[Read the case study](https://eileenheyer-cyber.github.io/Yuanyuan_zhang.github.io/lula/)** ([auf Deutsch](https://eileenheyer-cyber.github.io/Yuanyuan_zhang.github.io/lula/de.html)): what went wrong on the way, what I changed, how I tested and deployed it, and what I don't know yet.

![Lula recommends two candles under 30 euros](lula.jpg)

## Status

Live on [luandla.de](https://luandla.de) since 1 January 2027, as a one-month trial. It has only just started, so there are no results from real customers yet.

## What is in this repository

| File | What it shows |
|---|---|
| `index.html` | Forwards the old link to the case study |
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
