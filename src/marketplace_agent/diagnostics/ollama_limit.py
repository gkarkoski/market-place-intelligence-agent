"""Opt-in diagnostics for a single limited reply from local Ollama."""

from collections import Counter
from itertools import islice
from json import JSONDecodeError, dumps, loads
from pathlib import Path
from re import compile, fullmatch

from marketplace_agent.application.interfaces.llm import JsonObject, JsonValue, ProviderStage

CAPTURE_DIRECTORY = Path("data/diagnostics")
MAX_EXCERPT_BYTES = 4096
_MAX_ARTIFACT_BYTES = 12288
_WORDS = compile(r"\S+")
_SENSITIVE = compile(
    r"(?i)-----BEGIN [A-Z ]*PRIVATE KEY-----|AIza[A-Za-z0-9_-]{20,}|\bgh[pousr]_[A-Za-z0-9]+|"
    r"\b(?:github_pat_|sk-|xox[baprs]-|hf_)[A-Za-z0-9_-]{12,}|"
    r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|"
    r"\b(?:bearer\s+|(?:api[_ -]?key|secret|password|authorization|token)\s*\x22?\s*[:=])|"
    r"://[^\s/:@]+:[^\s/@]+@|\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|"
    r"</?(?:think|analysis|reasoning)\b"
)


def _nonnegative_int(value: JsonValue) -> int | None:
    return value if type(value) is int and 0 <= value <= 2**63 - 1 else None


def _field_size(message: JsonObject, name: str) -> JsonObject:
    value = message.get(name)
    if isinstance(value, str):
        return {"state": "present" if value else "empty", "characters": len(value),
                "utf8_bytes": len(value.encode("utf-8"))}
    return {"state": "unexpected_type" if name in message else "missing", "characters": None, "utf8_bytes": None}


def _reject_json_constant(_: str) -> None:
    raise ValueError("Not a JSON number.")


def _text_signals(value: JsonValue) -> JsonObject:
    if not isinstance(value, str) or not value.strip():
        return {"json_status": None, "repetition_sample_words": 0, "max_repeated_eight_word_sequence": None,
                "unclosed_tool_call_tags": None}
    text = value.strip()
    fenced = text.startswith("```json")
    candidate = text.removeprefix("```json").removesuffix("```").strip() if fenced else text
    json_status = "not_json_shaped"
    if fenced or candidate.startswith(("{", "[")):
        try:
            loads(candidate, parse_constant=_reject_json_constant)
        except JSONDecodeError as error:
            json_status = ("incomplete_json_hint" if error.pos >= len(candidate) or error.msg == "Unterminated string starting at"
                           else "invalid_json_candidate")
        except (ValueError, RecursionError):
            json_status = "invalid_json_candidate"
        else:
            json_status = "valid_json" if not fenced or text.endswith("```") else "incomplete_json_hint"
    sample = [match.group().casefold()[:64] for match in islice(_WORDS.finditer(text), 2048)]
    repetitions = Counter(zip(*(sample[offset:] for offset in range(8))))
    return {"json_status": json_status, "repetition_sample_words": len(sample),
            "max_repeated_eight_word_sequence": max(repetitions.values(), default=None),
            "unclosed_tool_call_tags": max(0, text.count("<tool_call>") - text.count("</tool_call>"))}


def _tool_call_shape(message: JsonObject) -> JsonObject:
    value = message.get("tool_calls")
    if not isinstance(value, list):
        return {"state": "unexpected_type" if "tool_calls" in message else "missing", "count": None,
                "malformed_entries": None}
    malformed = 0
    for call in value:
        function = call.get("function") if isinstance(call, dict) else None
        if (not isinstance(function, dict) or not isinstance(function.get("name"), str)
                or not function["name"].strip() or not isinstance(function.get("arguments"), dict)):
            malformed += 1
    return {"state": "present" if value else "empty", "count": len(value), "malformed_entries": malformed}


class OllamaLimitDiagnostics:
    def __init__(self, *, capture_text: bool) -> None:
        self.capture_text = capture_text
        self._observation: JsonObject | None = None
        self._excerpt: str | None = None
        self._capture_status = "no_limited_reply" if capture_text else "disabled"

    def observe(self, stage: ProviderStage, raw: JsonObject) -> None:
        message = raw.get("message")
        fields = message if isinstance(message, dict) else {}
        counts = {key: _nonnegative_int(raw.get(key)) for key in ("prompt_eval_count", "eval_count", "prompt_eval_cached_count")}
        durations = {key: _nonnegative_int(raw.get(key))
                     for key in ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration")}
        generated, generation_ns = counts["eval_count"], durations["eval_duration"]
        content = fields.get("content")
        self._observation = {
            "stage": stage.value, "done": raw["done"] if type(raw.get("done")) is bool else None,
            "done_reason": "length", "assistant_message": fields.get("role") == "assistant" if fields else None,
            "content": _field_size(fields, "content"), "thinking": _field_size(fields, "thinking"),
            "tool_calls": _tool_call_shape(fields), "text_signals": _text_signals(content),
            "reported_tokens": counts,
            "reported_durations_ms": {name: value / 1_000_000 if value is not None else None
                                      for name, value in durations.items()},
            "generation_tokens_per_second": round(generated * 1_000_000_000 / generation_ns, 3)
            if generated is not None and generation_ns else None,
        }
        if self.capture_text:
            self._capture_status = "no_assistant_text"
            if fields.get("role") == "assistant" and isinstance(content, str) and content.strip():
                thinking = fields.get("thinking")
                if _SENSITIVE.search(content) or (isinstance(thinking, str) and len(thinking.strip()) >= 16
                                                  and thinking.strip() in content):
                    self._capture_status = "withheld_by_filter"
                else:
                    prefix = content[:MAX_EXCERPT_BYTES].encode("utf-8")[:MAX_EXCERPT_BYTES].decode("utf-8", "ignore")
                    self._excerpt = "".join(char for char in prefix if char.isprintable() or char in "\n\t")
                    self._capture_status = "ready" if self._excerpt.strip() else "no_assistant_text"

    def report(self, run_id: str) -> JsonObject:
        capture: JsonObject = {"status": self._capture_status}
        if self._capture_status == "ready" and self._observation is not None:
            capture = self._write(run_id, self._observation["stage"])
        return {"limited_reply": self._observation, "text_capture": capture}

    def _write(self, run_id: str, stage: JsonValue) -> JsonObject:
        if not fullmatch(r"[a-f0-9]{32}", run_id):
            return {"status": "write_failed"}
        relative = CAPTURE_DIRECTORY / f"ollama-limit-{run_id}.json"
        created = False
        try:
            root = Path.cwd().resolve()
            expected = root / relative
            rule = f"/{CAPTURE_DIRECTORY.as_posix()}/"
            if (rule not in (root / ".gitignore").read_text(encoding="utf-8").splitlines()
                    or expected.resolve() != expected):
                return {"status": "unprotected_destination"}
            target = expected
            payload = dumps({"run_id": run_id, "stage": stage, "assistant_content_excerpt": self._excerpt},
                            ensure_ascii=False).encode("utf-8") + b"\n"
            if len(payload) > _MAX_ARTIFACT_BYTES:
                return {"status": "write_failed"}
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as handle:
                created = True
                handle.write(payload)
        except (OSError, ValueError):
            if created:
                try:
                    target.unlink(missing_ok=True)
                except OSError:
                    return {"status": "cleanup_failed", "path": relative.as_posix()}
            return {"status": "write_failed"}
        return {"status": "written", "path": relative.as_posix(), "max_excerpt_bytes": MAX_EXCERPT_BYTES}
