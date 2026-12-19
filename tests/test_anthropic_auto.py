#!/usr/bin/env python3
"""Tests for Anthropic provider routing and the 3-way run confirmation.

Runs with plain Python (no pytest required):
    python3 tests/test_anthropic_auto.py

Also works under pytest if installed:
    pytest tests/test_anthropic_auto.py

No real API calls are made: the provider clients are replaced with fakes.
"""

import importlib.util
import sys
from pathlib import Path

# Make the project importable regardless of where this is run from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import llm_providers  # noqa: E402

# A plain marker, not a secret-shaped literal, so secret scanners stay quiet.
FAKE_REPLY = "FAKE-PROVIDER-REPLY"


class _FakeAnthropicMessages:
    def __init__(self, recorder):
        self._recorder = recorder

    def create(self, **kwargs):
        self._recorder["provider"] = "anthropic"
        self._recorder["kwargs"] = kwargs
        block = type("Block", (), {"text": FAKE_REPLY})()
        return type("Resp", (), {"content": [block]})()


class _FakeAnthropicClient:
    def __init__(self, recorder):
        self.messages = _FakeAnthropicMessages(recorder)


class _FakeOpenAICompletions:
    def __init__(self, recorder):
        self._recorder = recorder

    def create(self, **kwargs):
        self._recorder["provider"] = "openai"
        self._recorder["kwargs"] = kwargs
        msg = type("Msg", (), {"content": FAKE_REPLY})()
        choice = type("Choice", (), {"message": msg})()
        return type("Resp", (), {"choices": [choice]})()


class _FakeOpenAIClient:
    def __init__(self, recorder):
        self.chat = type("Chat", (), {"completions": _FakeOpenAICompletions(recorder)})()


def _patch_clients(monkey_recorder):
    llm_providers._make_anthropic_client = lambda: _FakeAnthropicClient(monkey_recorder)
    llm_providers._make_openai_client = lambda: _FakeOpenAIClient(monkey_recorder)


# --- Tests -----------------------------------------------------------------

def test_routing_claude_goes_to_anthropic():
    rec = {}
    _patch_clients(rec)
    out = llm_providers.chat(
        model="claude-opus-4-8",
        system="sys",
        messages=[{"role": "user", "content": "hi"}],
        temperature=0.3,
        max_tokens=100,
    )
    assert rec["provider"] == "anthropic", rec
    assert out == FAKE_REPLY
    # Anthropic gets the system prompt via the top-level system= kwarg.
    assert rec["kwargs"]["system"] == "sys"
    assert rec["kwargs"]["model"] == "claude-opus-4-8"
    # The system prompt is NOT folded into messages for Anthropic.
    assert all(m["role"] != "system" for m in rec["kwargs"]["messages"])


def test_routing_gpt_goes_to_openai():
    rec = {}
    _patch_clients(rec)
    out = llm_providers.chat(
        model="gpt-4o",
        system="sys",
        messages=[{"role": "user", "content": "hi"}],
    )
    assert rec["provider"] == "openai", rec
    assert out == FAKE_REPLY
    # OpenAI gets the system prompt prepended as a system message.
    assert rec["kwargs"]["messages"][0] == {"role": "system", "content": "sys"}


def test_is_anthropic_model_and_key_env():
    assert llm_providers.is_anthropic_model("claude-opus-4-8")
    assert not llm_providers.is_anthropic_model("gpt-4o")
    assert llm_providers.required_api_key_env("claude-opus-4-8") == "ANTHROPIC_API_KEY"
    assert llm_providers.required_api_key_env("gpt-4o") == "OPENAI_API_KEY"


def test_three_way_auto_enables_and_bypasses_destructive(monkeypatch=None):
    calls = {"n": 0}

    def fake_ask(prompt, **kwargs):
        calls["n"] += 1
        return "a"  # the user picks (a)uto

    orig = llm_providers.Prompt.ask
    llm_providers.Prompt.ask = staticmethod(fake_ask)
    try:
        c = llm_providers.RunConfirmer()
        assert c.auto_accept is False
        # First prompt: user answers "a" -> True and enables auto-accept.
        assert c.confirm("Run this command?") is True
        assert c.auto_accept is True
        assert calls["n"] == 1
        # Subsequent confirms auto-return True WITHOUT prompting, including a
        # destructive-command confirmation.
        assert c.confirm("This command could be destructive. Sure?") is True
        assert c.confirm("Run this command?") is True
        assert calls["n"] == 1  # Prompt.ask was never called again
    finally:
        llm_providers.Prompt.ask = orig


def test_three_way_yes_and_no():
    answers = iter(["y", "n"])

    def fake_ask(prompt, **kwargs):
        return next(answers)

    orig = llm_providers.Prompt.ask
    llm_providers.Prompt.ask = staticmethod(fake_ask)
    try:
        c = llm_providers.RunConfirmer()
        assert c.confirm("Run?") is True
        assert c.auto_accept is False  # plain yes does not enable auto
        assert c.confirm("Run?") is False
        assert c.auto_accept is False
    finally:
        llm_providers.Prompt.ask = orig


def test_require_confirmation_false_presets_auto():
    # Mirrors the entry point: auto_accept = not require_confirmation.
    c = llm_providers.RunConfirmer(auto_accept=not False)
    assert c.auto_accept is True
    # Never prompts; returns True immediately.
    assert c.confirm("Run this command?") is True


def _load_advanced_module(tmp_home):
    """Import kali-gpt-advanced.py (hyphenated name) from its file path."""
    import os
    os.environ["HOME"] = str(tmp_home)  # CONFIG_DIR is Path.home()/.kali-gpt
    path = PROJECT_ROOT / "kali-gpt-advanced.py"
    spec = importlib.util.spec_from_file_location("kali_gpt_advanced_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_advanced_presets_auto_from_config_and_renders_menu(tmp_path=None):
    import tempfile
    tmp_home = tmp_path or Path(tempfile.mkdtemp())
    mod = _load_advanced_module(tmp_home)

    # Config with require_confirmation False must preset the auto-accept flag.
    mod.KaliGPTAdvanced.load_config = lambda self: {
        **mod.DEFAULT_CONFIG,
        "require_confirmation": False,
    }
    app = mod.KaliGPTAdvanced()
    assert app.run_confirmer.auto_accept is True
    assert app.run_confirmer.confirm("Run this command?") is True

    # The default model is Claude Opus 4.8.
    assert mod.DEFAULT_CONFIG["model"] == "claude-opus-4-8"

    # Exercise the CLI far enough to render the main menu without error.
    app.display_main_menu()


def _run_all():
    import tempfile
    failures = []
    tests = [
        test_routing_claude_goes_to_anthropic,
        test_routing_gpt_goes_to_openai,
        test_is_anthropic_model_and_key_env,
        test_three_way_auto_enables_and_bypasses_destructive,
        test_three_way_yes_and_no,
        test_require_confirmation_false_presets_auto,
        lambda: test_advanced_presets_auto_from_config_and_renders_menu(
            Path(tempfile.mkdtemp())
        ),
    ]
    for t in tests:
        name = getattr(t, "__name__", "test_advanced_presets_auto_from_config_and_renders_menu")
        try:
            t()
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001
            failures.append((name, exc))
            print(f"FAIL {name}: {exc}")
    if failures:
        print(f"\n{len(failures)} failed")
        return 1
    print("\nAll tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(_run_all())
