"""Step 7: OpenAI-compatible and Anthropic adapters, factory per provider, model inheritance
checks, start-up configuration check and the settings / import guards.

No network: the adapters run the real SDK over an httpx2.MockTransport (the HTTP request is
inspected and the response is scripted), or get a fake SDK client object.
"""

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import httpx2
import pytest

from qgen.config import Settings
from qgen.llm import factory, retry
from qgen.llm.adapters import anthropic as anthropic_adapter
from qgen.llm.adapters import openai_compatible as openai_adapter
from qgen.llm.adapters._http import parse_retry_after
from qgen.llm.adapters.anthropic import AnthropicLLM
from qgen.llm.adapters.gemini import GeminiEmbedder, GeminiLLM
from qgen.llm.adapters.openai_compatible import OpenAICompatEmbedder, OpenAICompatLLM
from qgen.llm.base import EmbeddingClient, LLMClient, LLMResponse
from qgen.llm.errors import LLMConfigError, LLMError, LLMTimeoutError, OutputTruncatedError, ProviderError, RateLimitError
from tests.fakes import FakeLLM

REPO = Path(__file__).resolve().parent.parent
QGEN = REPO / "qgen"


@pytest.fixture(autouse=True)
def _fresh_factory_cache():
    factory.clear_cache()
    yield
    factory.clear_cache()


# --- HTTP mock helpers ----------------------------------------------------------------

class MockServer:
    """Records requests and answers them with scripted responses (or raises)."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        step = self.responses.pop(0)
        if isinstance(step, type) and issubclass(step, Exception):
            raise step("scripted", request=request)
        return step

    @property
    def body(self):
        return json.loads(self.requests[-1].content)

    def http_client(self):
        return httpx2.Client(transport=httpx2.MockTransport(self))


def _openai_sdk(server, base_url="http://llm:8001/v1", api_key=""):
    # The SDK module through the adapter: tests must not import vendor libraries either.
    return openai_adapter.openai.OpenAI(
        base_url=base_url,
        api_key=api_key or openai_adapter.PLACEHOLDER_API_KEY,
        max_retries=0,
        http_client=server.http_client(),
    )


def _anthropic_sdk(server):
    return anthropic_adapter.anthropic.Anthropic(api_key="test-key", max_retries=0, http_client=server.http_client())


CHAT_OK = httpx2.Response(200, json={
    "id": "c1", "object": "chat.completion", "created": 1, "model": "served-model",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "[1]"}}],
    "usage": {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14},
})
EMBED_OK = httpx2.Response(200, json={
    "object": "list", "model": "emb",
    "data": [  # out of order on purpose: the adapter sorts by index
        {"object": "embedding", "index": 1, "embedding": [3.0, 4.0]},
        {"object": "embedding", "index": 0, "embedding": [1.0, 2.0]},
    ],
    "usage": {"prompt_tokens": 2, "total_tokens": 2},
})
MESSAGE_OK = httpx2.Response(200, json={
    "id": "m1", "type": "message", "role": "assistant", "model": "claude-test",
    "content": [{"type": "text", "text": "[1, "}, {"type": "text", "text": "2]"}],
    "stop_reason": "end_turn", "stop_sequence": None,
    "usage": {"input_tokens": 9, "output_tokens": 4},
})


def _status(code, headers=None):
    return httpx2.Response(code, headers=headers or {}, json={"error": {"message": "scripted"}})


# --- OpenAI-compatible adapter --------------------------------------------------------

def test_openai_generate_request():
    server = MockServer(CHAT_OK)
    llm = OpenAICompatLLM(client=_openai_sdk(server))
    response = llm.generate("prompt text", model="qwen-27b", json_mode=True)
    request = server.requests[0]
    assert request.method == "POST" and str(request.url) == "http://llm:8001/v1/chat/completions"
    assert request.headers["authorization"] == f"Bearer {openai_adapter.PLACEHOLDER_API_KEY}"
    assert server.body == {
        "model": "qwen-27b",
        "messages": [{"role": "user", "content": "prompt text"}],
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
    }
    assert response == LLMResponse("[1]", "served-model", {"input_tokens": 11, "output_tokens": 3, "total_tokens": 14})


def test_openai_sends_max_tokens_and_temperature_when_given():
    server = MockServer(CHAT_OK)
    OpenAICompatLLM(client=_openai_sdk(server)).generate("p", model="m", temperature=0.7, max_tokens=500)
    assert server.body["temperature"] == 0.7 and server.body["max_tokens"] == 500


def test_openai_json_mode_maps_to_response_format():
    """Step 13: every prompt asks for a JSON object, so json_object mode is on."""
    server = MockServer(CHAT_OK, CHAT_OK)
    llm = OpenAICompatLLM(client=_openai_sdk(server))
    llm.generate("p", model="m", json_mode=True)
    assert server.body["response_format"] == {"type": "json_object"}
    llm.generate("p", model="m", json_mode=False)
    assert "response_format" not in server.body


def test_openai_finish_reason_length_is_truncated():
    cut = httpx2.Response(200, json={
        "id": "c", "object": "chat.completion", "created": 1, "model": "m",
        "choices": [{"index": 0, "finish_reason": "length", "message": {"role": "assistant", "content": '{"items": ['}}],
    })
    with pytest.raises(OutputTruncatedError):
        OpenAICompatLLM(client=_openai_sdk(MockServer(cut))).generate("p", model="m")


def test_openai_empty_answer_is_empty_text():
    empty = httpx2.Response(200, json={
        "id": "c", "object": "chat.completion", "created": 1, "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": None}}],
    })
    response = OpenAICompatLLM(client=_openai_sdk(MockServer(empty))).generate("p", model="m")
    assert response.text == "" and response.usage == {}


def test_openai_embed_request_and_order():
    server = MockServer(EMBED_OK)
    embedder = OpenAICompatEmbedder(client=_openai_sdk(server, base_url="http://emb:9000/v1", api_key="real-key"))
    assert embedder.embed(["a", "b"], model="emb") == [[1.0, 2.0], [3.0, 4.0]]
    request = server.requests[0]
    assert str(request.url) == "http://emb:9000/v1/embeddings"
    assert request.headers["authorization"] == "Bearer real-key"
    assert server.body == {"model": "emb", "input": ["a", "b"], "encoding_format": "float"}
    assert embedder.embed([], model="emb") == [] and len(server.requests) == 1


class LimitedEmbedServer:
    """Embedding server like vLLM with a short max_model_len: an input longer than `limit`
    characters -> HTTP 400 "maximum context length"; else vector [len(text), 1.0]."""

    def __init__(self, limit):
        self.limit = limit
        self.inputs = []

    def __call__(self, request):
        texts = json.loads(request.content)["input"]
        self.inputs.append(texts)
        if any(len(t) > self.limit for t in texts):
            return httpx2.Response(400, json={"error": {
                "message": "This model's maximum context length is 2048 tokens. However, your prompt contains at least 2049 input tokens",
                "type": "BadRequestError", "code": 400}})
        return httpx2.Response(200, json={"object": "list", "model": "emb", "data": [
            {"object": "embedding", "index": i, "embedding": [float(len(t)), 1.0]} for i, t in enumerate(texts)]})

    def http_client(self):
        return httpx2.Client(transport=httpx2.MockTransport(self))


def _unit(vector):
    norm = sum(v * v for v in vector) ** 0.5
    return [v / norm for v in vector]


def test_split_text_keeps_every_word_and_respects_the_limit():
    text = " ".join(f"slovo{i}" for i in range(400))
    pieces = openai_adapter.split_text(text, 100)
    assert all(len(piece) <= 100 for piece in pieces) and len(pieces) > 1
    assert " ".join(pieces).split() == text.split()
    assert openai_adapter.split_text("kratky", 100) == ["kratky"]
    assert openai_adapter.split_text("x" * 250, 100) == ["x" * 100, "x" * 100, "x" * 50]


def test_combine_vectors_is_length_weighted_unit_mean():
    assert openai_adapter.combine_vectors(["abc"], [[3.0, 4.0]]) == [3.0, 4.0]  # one piece unchanged
    combined = openai_adapter.combine_vectors(["a" * 30, "b" * 10], [[1.0, 0.0], [0.0, 2.0]])
    assert combined == pytest.approx(_unit([30.0, 10.0]))


def test_openai_embed_splits_long_text_before_the_call():
    server = LimitedEmbedServer(limit=60)
    embedder = OpenAICompatEmbedder(client=_openai_sdk(server), max_chars=50)
    long_text = " ".join(["word"] * 40)  # 199 characters
    vectors = embedder.embed(["short", long_text], model="emb")
    assert len(server.inputs) == 1  # one call, no HTTP 400
    sent = server.inputs[0]
    assert sent[0] == "short" and all(len(t) <= 50 for t in sent)
    assert " ".join(sent[1:]).split() == long_text.split()  # whole text embedded, nothing cut
    assert vectors[0] == [5.0, 1.0]  # short text unchanged
    assert vectors[1] == pytest.approx(openai_adapter.combine_vectors(sent[1:], [[float(len(t)), 1.0] for t in sent[1:]]))


def test_openai_embed_context_error_splits_and_embeds_everything():
    server = LimitedEmbedServer(limit=40)
    embedder = OpenAICompatEmbedder(client=_openai_sdk(server))  # no max_chars: only the 400 fallback
    long_text = " ".join(["word"] * 40)
    vectors = embedder.embed(["a", "bb", long_text], model="emb")
    assert len(vectors) == 3
    assert vectors[0] == [1.0, 1.0] and vectors[1] == [2.0, 1.0]
    accepted = [texts for texts in server.inputs if all(len(t) <= 40 for t in texts)]
    long_pieces = [t for texts in accepted for t in texts if t not in ("a", "bb")]
    assert " ".join(long_pieces).split() == long_text.split()


def test_openai_embed_other_bad_request_is_not_split():
    server = MockServer(httpx2.Response(400, json={"error": {"message": "unknown model", "code": 400}}))
    with pytest.raises(ProviderError) as info:
        OpenAICompatEmbedder(client=_openai_sdk(server), max_chars=50).embed(["a"], model="e")
    assert not info.value.retryable and len(server.requests) == 1


def test_factory_passes_embed_max_chars():
    settings = Settings(
        _env_file=None, embed_provider="openai_compatible", embed_base_url="http://emb:9000/v1",
        embed_model="Qwen/Qwen3-Embedding-0.6B", embed_max_chars=2500,
    )
    factory.clear_cache()
    assert factory.get_embedder(settings)._max_chars == 2500
    factory.clear_cache()


def test_openai_embed_wrong_count_is_an_error():
    with pytest.raises(ProviderError) as info:
        OpenAICompatEmbedder(client=_openai_sdk(MockServer(EMBED_OK))).embed(["only one"], model="emb")
    assert not info.value.retryable


def test_openai_build_client_settings():
    client = openai_adapter.build_client("http://llm:8001/v1", "", 120)
    assert client.api_key == openai_adapter.PLACEHOLDER_API_KEY  # empty key -> placeholder
    assert str(client.base_url).rstrip("/") == "http://llm:8001/v1"
    assert client.max_retries == 0 and client.timeout == 120
    assert openai_adapter.build_client("https://api.openai.com/v1", "sk-x", 30).api_key == "sk-x"
    with pytest.raises(LLMConfigError):
        openai_adapter.build_client("", "key", 30)


@pytest.mark.parametrize("call", ["generate", "embed"])
def test_openai_429_with_retry_after(call):
    server = MockServer(_status(429, {"retry-after": "7"}))
    client = _openai_sdk(server)
    with pytest.raises(RateLimitError) as info:
        if call == "generate":
            OpenAICompatLLM(client=client).generate("p", model="m")
        else:
            OpenAICompatEmbedder(client=client).embed(["a"], model="e")
    assert info.value.retry_after == 7 and info.value.retryable
    assert "prompt" not in str(info.value) and "scripted" not in str(info.value)  # no body in the message


def test_openai_429_retry_after_ms_wins():
    server = MockServer(_status(429, {"retry-after-ms": "1500", "retry-after": "9"}))
    with pytest.raises(RateLimitError) as info:
        OpenAICompatLLM(client=_openai_sdk(server)).generate("p", model="m")
    assert info.value.retry_after == 1.5


@pytest.mark.parametrize("code, retryable", [(400, False), (401, False), (403, False), (404, False),
                                             (408, True), (500, True), (503, True)])
def test_openai_http_errors(code, retryable):
    with pytest.raises(ProviderError) as info:
        OpenAICompatLLM(client=_openai_sdk(MockServer(_status(code)))).generate("p", model="m")
    assert info.value.status == code and info.value.retryable is retryable
    assert not isinstance(info.value, RateLimitError)


def test_openai_timeout_and_network_errors():
    with pytest.raises(LLMTimeoutError):
        OpenAICompatLLM(client=_openai_sdk(MockServer(httpx2.ReadTimeout))).generate("p", model="m")
    with pytest.raises(ProviderError) as info:
        OpenAICompatEmbedder(client=_openai_sdk(MockServer(httpx2.ConnectError))).embed(["a"], model="e")
    assert info.value.retryable and not isinstance(info.value, LLMTimeoutError)


def test_openai_translate_keeps_unknown_errors():
    other = KeyError("x")
    assert openai_adapter.translate_error(other) is other


# --- degenerated answer (whitespace run) and streaming ---------------------------------

WHITESPACE = "\n" + " " * 12


def _chat_response(content, finish_reason="stop"):
    return httpx2.Response(200, json={
        "id": "c", "object": "chat.completion", "created": 1, "model": "m",
        "choices": [{"index": 0, "finish_reason": finish_reason, "message": {"role": "assistant", "content": content}}],
    })


def _sse(*contents, finish_reason="stop", usage=True, model="served-model"):
    """Streamed chat completion: one chunk per content piece, then the finish reason and usage."""
    def chunk(delta, finish=None, with_usage=None):
        return {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], "usage": with_usage}

    events = [chunk({"role": "assistant", "content": ""})]
    events += [chunk({"content": text}) for text in contents]
    events.append(chunk({}, finish_reason))
    if usage:
        events.append({"id": "c", "object": "chat.completion.chunk", "created": 1, "model": model, "choices": [],
                       "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12}})
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())


def test_openai_cut_off_answer_of_whitespace_is_degenerate():
    """Gemma 4 on 01.pdf: a broken first question, then whitespace up to the token limit."""
    from qgen.llm.errors import DegenerateOutputError

    stuck = _chat_response('{"items": [{"lo_id": 22, "name": "X", "choices": [{"text": "20+", "}, {"'
                           + WHITESPACE * 100, finish_reason="length")
    with pytest.raises(DegenerateOutputError) as info:
        OpenAICompatLLM(client=_openai_sdk(MockServer(stuck))).generate("p", model="m")
    assert info.value.retryable
    # a short whitespace run at the end stays an ordinary cut-off answer (not retried)
    with pytest.raises(OutputTruncatedError):
        OpenAICompatLLM(client=_openai_sdk(MockServer(_chat_response('{"items": [' + WHITESPACE, "length")))
                        ).generate("p", model="m")


def test_openai_stream_request_and_answer():
    server = MockServer(_sse('{"items": ', "[1]", "}"))
    llm = OpenAICompatLLM(client=_openai_sdk(server), stream=True)
    response = llm.generate("prompt text", model="gemma", json_mode=True, max_tokens=100)
    assert server.body == {
        "model": "gemma",
        "messages": [{"role": "user", "content": "prompt text"}],
        "temperature": 0.2,
        "max_tokens": 100,
        "response_format": {"type": "json_object"},
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    assert response == LLMResponse('{"items": [1]}', "served-model",
                                   {"input_tokens": 5, "output_tokens": 7, "total_tokens": 12})


def test_openai_stream_without_usage():
    response = OpenAICompatLLM(client=_openai_sdk(MockServer(_sse("[1]", usage=False))), stream=True
                               ).generate("p", model="m")
    assert response.text == "[1]" and response.usage == {}


def test_openai_stream_stops_a_degenerated_answer_early():
    """The stream is stopped at the whitespace limit, long before the (scripted) end."""
    from qgen.llm.errors import DegenerateOutputError

    pieces = ['{"items": [{"lo_id": 1, "name": "', "X", '", "}, {"'] + [WHITESPACE] * 1000 + ["never read"]
    llm = OpenAICompatLLM(client=_openai_sdk(MockServer(_sse(*pieces))), stream=True, max_whitespace_run=100)
    with pytest.raises(DegenerateOutputError) as info:
        llm.generate("p", model="m")
    assert "stream stopped" in str(info.value) and "never" not in str(info.value)


def test_openai_stream_indentation_is_not_degenerate():
    pretty = json.dumps({"items": [{"lo_id": i, "name": "x" * 20} for i in range(50)]}, indent=12)
    pieces = [pretty[i:i + 7] for i in range(0, len(pretty), 7)]
    response = OpenAICompatLLM(client=_openai_sdk(MockServer(_sse(*pieces))), stream=True, max_whitespace_run=50
                               ).generate("p", model="m")
    assert response.text == pretty


def test_openai_stream_finish_reason_length_is_truncated():
    llm = OpenAICompatLLM(client=_openai_sdk(MockServer(_sse('{"items": [', finish_reason="length"))), stream=True)
    with pytest.raises(OutputTruncatedError):
        llm.generate("p", model="m")


def test_openai_stream_total_timeout(monkeypatch):
    """The SDK timeout is per read; the adapter stops a stream that runs too long in total."""
    clock = iter([0.0, 5.0, 11.0, 20.0, 30.0, 40.0])
    monkeypatch.setattr(openai_adapter.time, "monotonic", lambda: next(clock))
    llm = OpenAICompatLLM(client=_openai_sdk(MockServer(_sse("a", "b", "c", "d"))), stream=True, timeout_s=10)
    with pytest.raises(LLMTimeoutError):
        llm.generate("p", model="m")


def test_openai_stream_http_errors_are_translated():
    with pytest.raises(RateLimitError):
        OpenAICompatLLM(client=_openai_sdk(MockServer(_status(429, {"retry-after": "2"}))), stream=True
                        ).generate("p", model="m")
    with pytest.raises(LLMTimeoutError):
        OpenAICompatLLM(client=_openai_sdk(MockServer(httpx2.ReadTimeout)), stream=True).generate("p", model="m")


def test_retry_layer_repeats_a_degenerated_stream(monkeypatch):
    """End to end: stuck answer -> DegenerateOutputError -> qgen.llm.retry calls again."""
    monkeypatch.setattr(retry, "_sleep", lambda s: None)
    server = MockServer(_sse("{", *[WHITESPACE] * 100), _sse('{"items": [1]}'))
    llm = OpenAICompatLLM(client=_openai_sdk(server), stream=True, max_whitespace_run=200)
    settings = Settings.model_construct()
    assert retry.generate_json(llm, "p", role="questions", model="m", settings=settings, items_key="items") == [1]
    assert len(server.requests) == 2


def test_retry_layer_degenerate_after_all_attempts(monkeypatch):
    monkeypatch.setattr(retry, "_sleep", lambda s: None)
    server = MockServer(*[_sse("{", *[WHITESPACE] * 100) for _ in range(3)])
    llm = OpenAICompatLLM(client=_openai_sdk(server), stream=True, max_whitespace_run=200)
    with pytest.raises(LLMError) as info:
        retry.generate_text(llm, "p", role="questions", model="m", settings=Settings.model_construct(llm_retries=3))
    assert info.value.degenerate and not info.value.truncated and info.value.attempts == 3


def test_factory_passes_stream_and_whitespace_limit():
    settings = Settings.model_construct(llm_provider="openai_compatible", llm_base_url="http://llm:8001/v1",
                                        llm_model="gemma", llm_model_eval="gemma", llm_stream=True,
                                        llm_max_whitespace_run=321)
    llm = factory.get_llm("questions", settings)
    assert llm._stream is True and llm._max_whitespace_run == 321
    off = factory.get_llm("questions", settings.model_copy(update={"llm_stream": False}))
    assert off._stream is False


def test_whitespace_run_guard_counts_across_chunks():
    from qgen.llm.degenerate import WhitespaceRunGuard, trailing_whitespace_run

    guard = WhitespaceRunGuard(10)
    assert not guard.feed('{"a": 1,   ')       # run 3
    assert not guard.feed("    ")              # run 7
    assert not guard.feed('"b"\n ')            # text resets: run 2
    assert not guard.feed("      ")            # run 8
    assert guard.feed("  ")                    # run 10
    assert trailing_whitespace_run("x \n\t ") == 4 and trailing_whitespace_run("") == 0


# --- Anthropic adapter ----------------------------------------------------------------

def test_anthropic_generate_request():
    server = MockServer(MESSAGE_OK)
    llm = AnthropicLLM(client=_anthropic_sdk(server), max_tokens=4096)
    response = llm.generate("prompt text", model="claude-test", json_mode=True, temperature=0.9)
    request = server.requests[0]
    assert str(request.url).endswith("/v1/messages")
    # anthropic 2.x sends the key as a Bearer token; older versions used x-api-key.
    assert "test-key" in (request.headers.get("x-api-key") or request.headers.get("authorization", ""))
    assert server.body == {
        "model": "claude-test",
        "max_tokens": 4096,
        "messages": [{"role": "user", "content": "prompt text"}],
        "system": anthropic_adapter.JSON_SYSTEM_INSTRUCTION,
    }
    # temperature is never sent (decision of step 13), also not through extra_body
    assert "temperature" not in server.body
    assert response == LLMResponse("[1, 2]", "claude-test", {"input_tokens": 9, "output_tokens": 4, "total_tokens": 13})


def test_anthropic_max_tokens_and_json_mode_off():
    server = MockServer(MESSAGE_OK, MESSAGE_OK)
    llm = AnthropicLLM(client=_anthropic_sdk(server))
    llm.generate("p", model="claude-test", json_mode=False)
    assert server.body["max_tokens"] == anthropic_adapter.DEFAULT_MAX_TOKENS == 8192
    assert "system" not in server.body
    llm.generate("p", model="claude-test", max_tokens=100)  # the caller's value wins
    assert server.body["max_tokens"] == 100


def test_anthropic_stop_reason_max_tokens_is_truncated():
    cut = httpx2.Response(200, json={
        "id": "m1", "type": "message", "role": "assistant", "model": "claude-test",
        "content": [{"type": "text", "text": '{"items": ['}],
        "stop_reason": "max_tokens", "stop_sequence": None,
        "usage": {"input_tokens": 9, "output_tokens": 4},
    })
    with pytest.raises(OutputTruncatedError):
        AnthropicLLM(client=_anthropic_sdk(MockServer(cut))).generate("p", model="claude-test", max_tokens=4)


def test_anthropic_cut_off_answer_of_whitespace_is_degenerate():
    from qgen.llm.errors import DegenerateOutputError

    stuck = httpx2.Response(200, json={
        "id": "m1", "type": "message", "role": "assistant", "model": "claude-test",
        "content": [{"type": "text", "text": '{"items": [' + WHITESPACE * 100}],
        "stop_reason": "max_tokens", "stop_sequence": None,
        "usage": {"input_tokens": 9, "output_tokens": 4},
    })
    with pytest.raises(DegenerateOutputError):
        AnthropicLLM(client=_anthropic_sdk(MockServer(stuck))).generate("p", model="claude-test")


def test_anthropic_answer_without_text_is_empty():
    fake = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: SimpleNamespace(content=[], usage=None)))
    response = AnthropicLLM(client=fake).generate("p", model="claude-test")
    assert response.text == "" and response.model == "claude-test" and response.usage == {}


def test_anthropic_build_client_settings():
    client = anthropic_adapter.build_client("key", 45)
    assert client.max_retries == 0 and client.timeout == 45 and client.api_key == "key"
    with pytest.raises(LLMConfigError):
        anthropic_adapter.build_client("", 45)


@pytest.mark.parametrize("code, retryable", [(400, False), (401, False), (403, False), (404, False),
                                             (500, True), (529, True)])
def test_anthropic_http_errors(code, retryable):
    with pytest.raises(ProviderError) as info:
        AnthropicLLM(client=_anthropic_sdk(MockServer(_status(code)))).generate("p", model="claude-test")
    assert info.value.status == code and info.value.retryable is retryable


def test_anthropic_429_timeout_and_network():
    with pytest.raises(RateLimitError) as info:
        AnthropicLLM(client=_anthropic_sdk(MockServer(_status(429, {"retry-after": "12"})))).generate("p", model="c")
    assert info.value.retry_after == 12
    with pytest.raises(LLMTimeoutError):
        AnthropicLLM(client=_anthropic_sdk(MockServer(httpx2.ReadTimeout))).generate("p", model="c")
    with pytest.raises(ProviderError) as network:
        AnthropicLLM(client=_anthropic_sdk(MockServer(httpx2.ConnectError))).generate("p", model="c")
    assert network.value.retryable


def test_retry_layer_retries_a_translated_429(monkeypatch):
    """End to end: SDK 429 -> RateLimitError -> qgen.llm.retry waits Retry-After and repeats."""
    waits = []
    monkeypatch.setattr(retry, "_sleep", waits.append)
    server = MockServer(_status(429, {"retry-after": "4"}), CHAT_OK)
    llm = OpenAICompatLLM(client=_openai_sdk(server))
    assert retry.generate_json(llm, "p", role="check", model="m", settings=Settings.model_construct()) == [1]
    assert waits == [4.0] and len(server.requests) == 2


def test_retry_layer_does_not_retry_401(monkeypatch):
    monkeypatch.setattr(retry, "_sleep", lambda s: None)
    llm = AnthropicLLM(client=_anthropic_sdk(MockServer(_status(401))))
    with pytest.raises(LLMError) as info:
        retry.generate_text(llm, "p", role="lo", model="c", settings=Settings.model_construct())
    assert info.value.attempts == 1 and info.value.cause.status == 401


def test_parse_retry_after_forms():
    from datetime import datetime, timezone

    now = lambda: datetime(2026, 11, 4, 12, 0, 0, tzinfo=timezone.utc)  # noqa: E731
    assert parse_retry_after({"retry-after": "3"}) == 3
    assert parse_retry_after({"retry-after": "Wed, 04 Nov 2026 12:00:30 GMT"}, now=now) == 30
    assert parse_retry_after({"retry-after": "soon"}) is None
    assert parse_retry_after({}) is None and parse_retry_after(None) is None


# --- factory --------------------------------------------------------------------------

def _settings(**values):
    """Settings without .env. With another provider than gemini the eval model inherits
    QGEN_LLM_MODEL (empty QGEN_LLM_MODEL_EVAL), unless the test sets it: its code default
    gemini-3.5-flash would be rejected for that provider."""
    base = {"gemini_api_key": "g-key"}
    if values.get("llm_provider", "gemini") != "gemini":
        base["llm_model_eval"] = ""
    base.update(values)
    return Settings(_env_file=None, **base)


@pytest.fixture
def clean_env(monkeypatch):
    import os

    for name in list(os.environ):
        if name.upper().startswith("QGEN_") or name.upper() in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY"):
            monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_factory_selects_adapter_by_provider(clean_env):
    assert isinstance(factory.get_llm("lo", _settings()), GeminiLLM)
    vllm = _settings(llm_provider="openai_compatible", llm_base_url="http://gpu-server:8001/v1", llm_model="qwen")
    assert isinstance(factory.get_llm("check", vllm), OpenAICompatLLM)
    claude = _settings(llm_provider="anthropic", anthropic_api_key="a-key", llm_model="claude-test")
    assert isinstance(factory.get_llm("eval", claude), AnthropicLLM)
    for client in (factory.get_llm("lo", vllm), factory.get_llm("lo", claude)):
        assert isinstance(client, LLMClient)


def test_factory_builds_one_client_per_provider_and_settings(clean_env):
    s = _settings(llm_provider="openai_compatible", llm_base_url="http://a/v1", llm_model="m")
    assert factory.get_llm("lo", s) is factory.get_llm("questions", s) is factory.get_llm("lo", s)
    other_url = _settings(llm_provider="openai_compatible", llm_base_url="http://b/v1", llm_model="m")
    assert factory.get_llm("lo", other_url) is not factory.get_llm("lo", s)
    assert factory.get_embedder(_settings()) is factory.get_embedder(_settings())


def test_factory_passes_settings_to_the_adapter(clean_env):
    s = _settings(llm_provider="anthropic", anthropic_api_key="a-key", llm_model="claude-test",
                  llm_max_tokens=2048, llm_timeout_s=33)
    llm = factory.get_llm("lo", s)
    assert llm._max_tokens == 2048 and llm._client.timeout == 33
    o = _settings(llm_provider="openai_compatible", llm_base_url="http://a/v1", llm_api_key="k", llm_model="m")
    client = factory.get_llm("lo", o)._client
    assert client.api_key == "k" and client.timeout == 120


def test_embedder_is_independent_of_the_llm_provider(clean_env):
    vllm_gemini = _settings(llm_provider="openai_compatible", llm_base_url="http://gpu-server:8001/v1",
                            llm_model="qwen", embed_provider="gemini")
    assert isinstance(factory.get_llm("lo", vllm_gemini), OpenAICompatLLM)
    assert isinstance(factory.get_embedder(vllm_gemini), GeminiEmbedder)
    claude_gemini = _settings(llm_provider="anthropic", anthropic_api_key="a", llm_model="claude-test")
    assert isinstance(factory.get_embedder(claude_gemini), GeminiEmbedder)
    gemini_local = _settings(embed_provider="openai_compatible", embed_base_url="http://llm:11434/v1",
                             embed_model="nomic-embed-text")
    assert isinstance(factory.get_llm("lo", gemini_local), GeminiLLM)
    embedder = factory.get_embedder(gemini_local)
    assert isinstance(embedder, OpenAICompatEmbedder) and isinstance(embedder, EmbeddingClient)
    assert str(embedder._client.base_url).startswith("http://llm:11434/v1")


def test_embed_api_key_falls_back_to_llm_api_key(clean_env):
    base = {"embed_provider": "openai_compatible", "embed_base_url": "http://e/v1", "embed_model": "e"}
    shared = _settings(llm_api_key="llm-key", **base)
    assert factory.get_embedder(shared)._client.api_key == "llm-key"
    own = _settings(llm_api_key="llm-key", embed_api_key="embed-key", **base)
    assert factory.get_embedder(own)._client.api_key == "embed-key"
    assert factory.get_embedder(own) is not factory.get_embedder(shared)  # key is part of the cache key
    # local vLLM without a key + cloud embeddings with their own key
    split = _settings(llm_provider="openai_compatible", llm_base_url="http://gpu-server:8001/v1",
                      llm_model="qwen", embed_api_key="embed-key", **base)
    assert factory.get_llm("lo", split)._client.api_key == openai_adapter.PLACEHOLDER_API_KEY
    assert factory.get_embedder(split)._client.api_key == "embed-key"
    assert _settings(**base).effective_embed_api_key == ""


def test_embed_api_key_from_env(clean_env):
    clean_env.setenv("QGEN_EMBED_API_KEY", "env-embed-key")
    s = Settings(_env_file=None)
    assert s.effective_embed_api_key == "env-embed-key"
    assert "env-embed-key" not in repr(s)


def test_anthropic_embeddings_are_rejected_at_start(clean_env):
    s = _settings(llm_provider="anthropic", anthropic_api_key="a", llm_model="claude-test",
                  embed_provider="anthropic")
    with pytest.raises(LLMConfigError, match="Anthropic has no embedding API"):
        factory.check_config(s)
    with pytest.raises(LLMConfigError, match="Anthropic has no embedding API"):
        factory.get_embedder(s)


@pytest.mark.parametrize("values, expected", [
    ({"gemini_api_key": ""}, "needs GEMINI_API_KEY"),
    ({"llm_provider": "openai_compatible", "llm_model": "m"}, "needs QGEN_LLM_BASE_URL"),
    ({"llm_provider": "anthropic", "llm_model": "c"}, "needs ANTHROPIC_API_KEY"),
    ({"embed_provider": "openai_compatible", "embed_model": "e"}, "needs QGEN_EMBED_BASE_URL"),
])
def test_missing_key_or_base_url_fails_at_start(clean_env, values, expected):
    s = _settings(**values)
    with pytest.raises(LLMConfigError, match=expected):
        factory.check_config(s)


def test_check_config_lists_every_problem(clean_env):
    s = Settings(_env_file=None, llm_provider="anthropic", embed_provider="openai_compatible")
    with pytest.raises(LLMConfigError) as info:
        factory.check_config(s)
    message = str(info.value)
    for part in ("ANTHROPIC_API_KEY", "QGEN_LLM_MODEL=", "QGEN_EMBED_BASE_URL", "QGEN_EMBED_MODEL=",
                 "QGEN_LLM_MODEL_EVAL=gemini-3.5-flash"):  # own default, not inherited
        assert part in message
    assert "QGEN_LLM_MODEL_LO" not in message  # inherited from QGEN_LLM_MODEL, reported there


def test_openai_compatible_key_may_be_empty(clean_env):
    factory.check_config(_settings(llm_provider="openai_compatible", llm_base_url="http://llm:8001/v1",
                                   llm_model="qwen"))


def test_check_config_skips_replaced_parts(clean_env):
    no_keys = Settings(_env_file=None)
    factory.check_config(no_keys, llm=False, embedder=False)
    with pytest.raises(LLMConfigError, match="GEMINI_API_KEY"):
        factory.check_config(no_keys, llm=False)


def test_check_config_builds_the_clients(clean_env):
    s = _settings()
    factory.check_config(s)
    assert factory._llm_cache and factory._embedder_cache


def test_gemini_model_with_other_provider_is_rejected(clean_env):
    # The usual mistake: the provider changed, the default Gemini model stayed.
    with pytest.raises(LLMConfigError, match="QGEN_LLM_MODEL=gemini-3.1-flash-lite is a Gemini model"):
        factory.get_llm("lo", _settings(llm_provider="openai_compatible", llm_base_url="http://a/v1"))
    # A role model set to a Gemini model (as in .env.example) is named by its own variable.
    s = _settings(llm_provider="anthropic", anthropic_api_key="a", llm_model="claude-test",
                  llm_model_eval="gemini-3.5-flash")
    with pytest.raises(LLMConfigError) as info:
        factory.check_config(s)
    assert "QGEN_LLM_MODEL_EVAL=gemini-3.5-flash" in str(info.value)
    assert "QGEN_LLM_MODEL=" not in str(info.value)  # the base model is fine
    # Inherited role models are reported once, as QGEN_LLM_MODEL.
    s = _settings(llm_provider="openai_compatible", llm_base_url="http://a/v1", llm_model="gemini-x")
    with pytest.raises(LLMConfigError) as info:
        factory.check_config(s)
    assert str(info.value).count("is a Gemini model") == 1
    # With gemini everything is fine; another embed provider with a Gemini model is not.
    factory.check_config(_settings())
    with pytest.raises(LLMConfigError, match="QGEN_EMBED_MODEL=gemini-embedding-001"):
        factory.get_embedder(_settings(embed_provider="openai_compatible", embed_base_url="http://e/v1"))


def test_env_example_with_another_provider_needs_the_eval_model_changed(clean_env):
    """The line QGEN_LLM_MODEL_EVAL=gemini-3.5-flash must be changed with the provider."""
    s = Settings(_env_file=REPO / ".env.example", llm_provider="openai_compatible",
                 llm_base_url="http://a/v1", llm_model="qwen")
    assert s.llm_model_lo == s.llm_model_questions == "qwen"
    with pytest.raises(LLMConfigError, match="QGEN_LLM_MODEL_EVAL"):
        factory.check_config(s, embedder=False)


def test_role_models_follow_inheritance(clean_env):
    s = _settings(llm_model="base", llm_model_questions="q-model")
    assert [factory.model_for_role(r, s) for r in ("lo", "prereq", "questions", "eval", "check", "topics", "split")] == [
        "base", "base", "q-model", "gemini-3.5-flash", "base", "base", "base"]
    inherit_eval = _settings(llm_model="base", llm_model_eval="")
    assert factory.model_for_role("eval", inherit_eval) == "base"


def test_factory_and_retry_require_settings():
    with pytest.raises(TypeError):
        factory.get_llm("lo", None)
    with pytest.raises(TypeError):
        factory.get_embedder(None)
    with pytest.raises(TypeError):
        factory.model_for_role("lo", None)
    with pytest.raises(TypeError):
        retry.generate_json(FakeLLM(["[1]"]), "p", role="lo", model="m", settings=None)
    with pytest.raises(TypeError):
        retry.embed_texts(None, ["a"], model="e", settings=None)


# --- guards ---------------------------------------------------------------------------

ENTRY_POINTS = {"config.py", "cli.py"}  # plus service/ and tools/, which are outside qgen/


def _get_settings_uses(path: Path) -> list[int]:
    """Lines where the code (not a docstring or comment) imports or calls get_settings."""
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "get_settings":
            lines.append(node.lineno)
        elif isinstance(node, ast.Attribute) and node.attr == "get_settings":
            lines.append(node.lineno)
        elif isinstance(node, ast.ImportFrom) and any(alias.name == "get_settings" for alias in node.names):
            lines.append(node.lineno)
    return lines


def test_get_settings_only_in_config_and_entry_points():
    offenders = {
        path.relative_to(QGEN).as_posix(): _get_settings_uses(path)
        for path in QGEN.rglob("*.py")
        if "__pycache__" not in path.parts and path.relative_to(QGEN).as_posix() not in ENTRY_POINTS
    }
    assert {name: lines for name, lines in offenders.items() if lines} == {}


def test_guard_finds_a_call(tmp_path):
    sample = tmp_path / "sample.py"
    sample.write_text('"""get_settings() in a docstring is fine."""\nfrom qgen.config import get_settings\nx = get_settings()\n',
                      encoding="utf-8")
    assert _get_settings_uses(sample) == [2, 3]


def test_vendor_sdks_are_imported_in_their_adapters():
    import re

    adapters = QGEN / "llm" / "adapters"
    assert re.search(r"^import openai\b", (adapters / "openai_compatible.py").read_text(encoding="utf-8"), re.M)
    assert re.search(r"^import anthropic\b", (adapters / "anthropic.py").read_text(encoding="utf-8"), re.M)


def test_vendor_sdks_are_loaded_only_by_the_factory_on_demand():
    """qgen.llm.factory imports an adapter only for the chosen provider (lazy import)."""
    source = (QGEN / "llm" / "factory.py").read_text(encoding="utf-8")
    top_level = [node for node in ast.parse(source).body if isinstance(node, (ast.Import, ast.ImportFrom))]
    assert not any("adapters" in (getattr(node, "module", "") or "") for node in top_level)
