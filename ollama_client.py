"""Send JSON requests to the local Ollama service and return text and timings.

The client uses Python's standard library and connects only to the Mac's loopback port.
"""

from http.client import HTTPConnection, HTTPException
import json
from time import perf_counter


HOST = "127.0.0.1"
PORT = 11434
MODEL = "qwen2.5:3b"


class OllamaError(RuntimeError):
    """A local service, model, or chat error suitable for the run trace."""


def request_json(path, body=None, timeout=5):
    """Read a JSON object from a fixed local address, without a proxy or redirect."""
    connection = HTTPConnection(HOST, PORT, timeout=timeout)
    encoded = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    try:
        connection.request("POST" if encoded is not None else "GET", path, encoded, {"Content-Type": "application/json"})
        with connection.getresponse() as response:
            status = response.status
            raw = response.read()
    except TimeoutError as error:
        raise OllamaError(f"Ollama {path} timed out after {timeout} seconds at http://{HOST}:{PORT}.") from error
    except (OSError, HTTPException) as error:
        raise OllamaError(f"Cannot reach Ollama at http://{HOST}:{PORT} ({error}). Start the Ollama app or run ollama serve.") from error
    finally:
        connection.close()

    try:
        result = json.loads(raw)
    except (ValueError, UnicodeError) as error:
        raise OllamaError(f"Ollama {path} returned invalid JSON (HTTP {status}).") from error
    if not isinstance(result, dict):
        raise OllamaError(f"Ollama {path} returned a response other than a JSON object.")
    if status == 404 and body and body.get("model") and "not found" in str(result.get("error", "")).lower():
        raise OllamaError(f"The model {body['model']} is missing. Run ollama pull {body['model']}.")
    if status != 200 or "error" in result:
        raise OllamaError(f"Ollama {path} failed (HTTP {status}): {result.get('error', 'no detail returned')}")
    return result


def model_info():
    """Verify that the confirmed model is installed and record its local identity."""
    server = request_json("/api/version")
    models = request_json("/api/tags").get("models", [])
    matches = [row for row in models if row.get("name") == MODEL and row.get("digest")]
    if not matches:
        raise OllamaError(f"The model {MODEL} is missing. Run ollama pull {MODEL}, then check ollama list.")
    model = matches[0]
    return {"name": MODEL, "digest": model["digest"], "size_bytes": model.get("size"),
            "details": model.get("details", {}), "ollama_version": server.get("version")}


def chat(payload, digest):
    """Run one nonstreaming chat call and return its content, status, and measured timing."""
    # Ollama lists the models resident in memory. Check before the timed request
    # to tell a warm call from one that has to load the weights.
    residents = request_json("/api/ps").get("models", [])
    warm = any(row.get("digest") == digest for row in residents)
    start = perf_counter()
    reply = request_json("/api/chat", payload, timeout=180)
    wall_seconds = perf_counter() - start
    message = reply.get("message")
    text = message.get("content") if isinstance(message, dict) else None

    # Server durations are in nanoseconds. Wall time includes local overhead.
    timings = {"wall_seconds": wall_seconds, "resident_before_request": warm,
               "input_characters": sum(len(message["content"]) for message in payload["messages"]),
               "output_characters": len(text) if isinstance(text, str) else None,
               "input_tokens": reply.get("prompt_eval_count"), "output_tokens": reply.get("eval_count")}
    for field in ("total", "load", "prompt_eval", "eval"):
        duration = reply.get(f"{field}_duration")
        timings[f"{field}_seconds"] = duration / 1_000_000_000 if isinstance(duration, (int, float)) else None
    return {"text": text, "done": reply.get("done"), "done_reason": reply.get("done_reason"), "timings": timings}
