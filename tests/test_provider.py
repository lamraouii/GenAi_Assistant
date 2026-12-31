"""Choosing the chat model from the settings (no network call is made)."""
import pytest
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from app import config
from app.retriever import make_llm


def use(monkeypatch, **settings):
    for name, value in settings.items():
        monkeypatch.setattr(config, name, value)


def test_local(monkeypatch):
    use(monkeypatch, CHAT_PROVIDER="ollama")
    assert isinstance(make_llm(), ChatOllama)


def test_hosted(monkeypatch):
    use(monkeypatch, CHAT_PROVIDER="hosted", HOSTED_MODEL="m", HOSTED_API_KEY="sk-secret",
        HOSTED_BASE_URL="https://example.test/v1")
    llm = make_llm()
    assert isinstance(llm, ChatOpenAI)
    assert (llm.model_name, llm.openai_api_base) == ("m", "https://example.test/v1")
    assert "sk-secret" not in repr(llm)


@pytest.mark.parametrize("settings, text", [
    ({"CHAT_PROVIDER": "hosted", "HOSTED_MODEL": "m", "HOSTED_API_KEY": ""}, "HOSTED_API_KEY"),
    ({"CHAT_PROVIDER": "hosted", "HOSTED_MODEL": "", "HOSTED_API_KEY": "k"}, "HOSTED_MODEL"),
    ({"CHAT_PROVIDER": "typo"}, "ollama or hosted"),
])
def test_bad_settings_are_explained(monkeypatch, settings, text):
    use(monkeypatch, **settings)
    with pytest.raises(RuntimeError, match=text):
        make_llm()
