# DevPilot: an AI engineering teammate for a Python codebase

## What it does
Answers questions about a Python repo with citations, triages GitHub issues,
investigates bugs, and drafts fix PRs that a human approves.
I'm building this to learn production AI engineering.

## Stack
- Python 3.11, FastAPI, Postgres + pgvector (Docker Compose)
- LLMs via FREE APIs only, through the `openai` Python SDK pointed at
  OpenAI-compatible endpoints:
  - Chat/agents: Groq (base_url https://api.groq.com/openai/v1)
  - Embeddings: Gemini gemini-embedding-001
    (base_url https://generativelanguage.googleapis.com/v1beta/openai/)
- LangGraph for agents (later phases)
- Python's `ast` module for code chunking (tree-sitter later for other languages)
- pytest for tests

## Hard rules
- NEVER use the Anthropic API or any paid API in the app code.
- Model names, base URLs and keys come from .env via config.py. Never hardcode them.
- Never read, print or commit .env. Only .env.example is committed.
- Free tiers have strict rate limits: batch embedding requests, cache results in
  Postgres, never re-embed unchanged code, and retry 429 errors with backoff.
- Tests must NOT call real APIs. Mock the LLM client in tests.
- Never push to git or run commands that call external APIs without asking me.
- Agents that change code write to a branch and open a PR, never to main.

## How to work with me
- I'm learning FastAPI and Docker. Explain new routes, Docker lines and
  compose services in 1-2 plain sentences before I approve them.
- Propose a short plan first and wait for my OK.
- Small steps: one feature per change. Run pytest after each change.
- Read docs/specs/<phase>.md before building a phase.

## Commands
- Start: docker compose up -d --build
- Tests: docker compose exec api pytest
- Logs: docker compose logs api

## Status
Phase 3 done, Phase 4 done
