#!/usr/bin/env python3
"""Shared provider routing and run-confirmation helpers for Kali GPT.

Two concerns live here so the standalone entry points can share them:

1. Provider routing. A model id that starts with ``claude`` is served by
   Anthropic (``anthropic.Anthropic`` + ``messages.create``); every other id
   keeps the existing OpenAI chat-completions path. The system prompt is passed
   separately so it can map to Anthropic's top-level ``system=`` argument while
   still being prepended as a ``system`` message for OpenAI.

2. A 3-way ``[y/n/(a)uto]`` run confirmation. ``y`` runs once, ``n`` skips, and
   ``a`` sets a session-wide auto-accept flag so no further confirmations are
   asked. Auto-accept also covers the destructive-command confirmation: this is
   a test environment, so no separate forced confirm survives auto mode.

Clients are built lazily (only when a request is actually sent) so importing
this module never requires an API key — the OpenAI client raises at
construction time when no key is present.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

from rich.console import Console
from rich.prompt import Prompt

# Default model for the assistant: Anthropic Claude Opus 4.8.
DEFAULT_MODEL = "claude-opus-4-8"


def is_anthropic_model(model: Optional[str]) -> bool:
    """Return True when the model id selects the Anthropic provider."""
    return bool(model) and model.lower().startswith("claude")


def required_api_key_env(model: Optional[str]) -> str:
    """Name of the environment variable that must hold the key for ``model``."""
    return "ANTHROPIC_API_KEY" if is_anthropic_model(model) else "OPENAI_API_KEY"


def missing_api_key(model: Optional[str]) -> Optional[str]:
    """Return the missing key's env-var name, or None when the key is present."""
    env_name = required_api_key_env(model)
    return None if os.getenv(env_name) else env_name


# --- Lazy client factories (patched in tests) -----------------------------

def _make_openai_client():
    """Build an OpenAI client. Raises if OPENAI_API_KEY is unset."""
    from openai import OpenAI

    return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def _make_anthropic_client():
    """Build an Anthropic client. Reads ANTHROPIC_API_KEY from the environment."""
    import anthropic

    return anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))


def chat(
    model: str,
    system: str,
    messages: List[Dict[str, str]],
    temperature: float = 0.7,
    max_tokens: int = 2000,
) -> str:
    """Send a chat request to the provider selected by ``model``; return text.

    ``messages`` holds the conversation turns as
    ``{"role": "user"|"assistant", "content": str}`` without the system prompt;
    ``system`` is the system prompt, mapped to Anthropic's ``system=`` keyword
    or prepended as a ``system`` message for OpenAI.
    """
    if is_anthropic_model(model):
        client = _make_anthropic_client()
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system,
            messages=messages,
        )
        return response.content[0].text

    client = _make_openai_client()
    oai_messages = [{"role": "system", "content": system}] + list(messages)
    response = client.chat.completions.create(
        model=model,
        messages=oai_messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content


class RunConfirmer:
    """Session-wide ``[y/n/(a)uto]`` run confirmation.

    Once auto-accept is enabled -- either because the user answered ``a`` or
    because the config preset it (``require_confirmation: false``) -- every
    later confirmation returns True without prompting, the destructive-command
    confirmation included.
    """

    def __init__(self, auto_accept: bool = False):
        self.auto_accept = bool(auto_accept)

    def confirm(self, question: str = "Run this command?",
                console: Optional[Console] = None) -> bool:
        """Return True to run. Prompt ``y/n/(a)uto`` unless auto-accept is on."""
        if self.auto_accept:
            return True

        ask_kwargs = {
            "choices": ["y", "n", "a"],
            "default": "y",
            "show_choices": False,
        }
        if console is not None:
            ask_kwargs["console"] = console

        answer = Prompt.ask(f"{question} [y/n/(a)uto]", **ask_kwargs)
        answer = (answer or "y").strip().lower()
        if answer == "a":
            self.auto_accept = True
            return True
        return answer == "y"
