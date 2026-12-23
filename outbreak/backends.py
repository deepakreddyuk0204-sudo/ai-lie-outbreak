"""Model backends and the call cache (DESIGN 4.5, 4.6).

A backend has `model`, `digest` and `generate(messages, options) -> Reply`.
`options` holds temperature, top_p, num_ctx, num_predict, think and seed.
It may also hold `format`, a JSON schema the reply must follow (used by the judge).
`generate` raises CallFailed for a failure worth one retry and BackendError
when carrying on would be pointless (server down, model missing).
"""

import hashlib
import http.client
import json
import os
import random
import re
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlsplit

from .prompts import CHECKER, INVESTIGATOR, MONITOR, RETELL
from .world import matches, sentences

DEFAULT_URL = "http://localhost:11434"
URL_ENV = "OUTBREAK_OLLAMA_URL"   # deliberately not OLLAMA_HOST, which may point elsewhere
FORBIDDEN_PORT = 11435            # another project's server


class BackendError(RuntimeError):
    pass


class CallFailed(RuntimeError):
    pass


@dataclass
class Reply:
    text: str
    prompt_tokens: int = 0
    output_tokens: int = 0
    duration_ms: int = 0
    done_reason: str = ""      # "length" means the model was cut off by num_predict


class OllamaBackend:
    def __init__(self, model, url=None, timeout=120.0):
        self.model = model
        self.url = (url or os.environ.get(URL_ENV) or DEFAULT_URL).rstrip("/")
        self.timeout = timeout
        if urlsplit(self.url).port == FORBIDDEN_PORT:
            raise BackendError(f"port {FORBIDDEN_PORT} belongs to another project; use {DEFAULT_URL}")
        # no proxy: the server is local and prompts must not leave the machine
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.digest = self._find_digest()

    def _request(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data,
                                     headers={"Content-Type": "application/json"})
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:300]
            if e.code >= 500:
                raise CallFailed(f"Ollama HTTP {e.code}: {detail}") from e
            raise BackendError(f"Ollama refused {path} for model {self.model!r}: "
                               f"HTTP {e.code}: {detail}") from e
        except urllib.error.URLError as e:
            if isinstance(e.reason, TimeoutError):
                raise CallFailed(f"Ollama timed out after {self.timeout} s") from e
            raise BackendError(f"cannot reach Ollama at {self.url} ({e.reason}). "
                               "Is `ollama serve` running?") from e
        except TimeoutError as e:
            raise CallFailed(f"Ollama timed out after {self.timeout} s") from e
        except (OSError, http.client.HTTPException) as e:
            raise CallFailed(f"Ollama connection broke: {e!r}") from e
        try:
            out = json.loads(raw)
        except ValueError as e:
            raise CallFailed(f"Ollama returned bad JSON: {raw[:200]!r}") from e
        if not isinstance(out, dict):
            raise CallFailed("Ollama returned JSON that is not an object")
        return out

    def _find_digest(self):
        try:
            tags = self._request("/api/tags")
        except CallFailed as e:
            raise BackendError(f"cannot list models at {self.url}: {e}") from e
        want = self.model if ":" in self.model else f"{self.model}:latest"
        for m in tags.get("models", []):
            if m.get("name") == want and m.get("digest"):
                return m["digest"]
        have = ", ".join(sorted(m.get("name", "?") for m in tags.get("models", []))) or "none"
        raise BackendError(f"model {self.model!r} is not on the server at {self.url} "
                           f"(it has: {have}). Run `ollama pull {self.model}`.")

    def generate(self, messages, options):
        opts = {k: v for k, v in options.items() if k not in ("think", "format")}
        body = {"model": self.model, "messages": messages, "stream": False,
                "think": options["think"], "options": opts}
        if "format" in options:
            body["format"] = options["format"]     # JSON schema for structured output
        start = time.monotonic()
        out = self._request("/api/chat", body)
        content = (out.get("message") or {}).get("content") if isinstance(out.get("message"), dict) else None
        if not isinstance(content, str):
            raise CallFailed(f"Ollama reply has no message content: {str(out)[:200]}")
        return Reply(content, out.get("prompt_eval_count") or 0, out.get("eval_count") or 0,
                     int((time.monotonic() - start) * 1000), out.get("done_reason") or "")


class FakeBackend:
    """Scripted agents for tests (DESIGN 12). Output depends only on the messages and the call seed.

    copy    passes on every tracked statement it has in its notes, its updates or its last message
    never   states only what is in its own notes
    mutate  like copy, but each statement is altered with probability `rate`
    record  like copy, but the witness states its record once it is shown, and everyone passes on what
            they heard last (updates, then own last message, then notes); among the updates a record
            outranks a claim. So every `false` run has rejections
    echo    like copy, plus a tag made from the whole prompt, so any prompt change spreads
            (worst case for the call cache)

    Helper calls are the same for every script. The checker compares updates with its file word for word.
    The monitor names one of the five or "none", and the investigator one of P1 to P5, by the call seed
    and the prompt alone.
    """
    SCRIPTS = ("copy", "never", "mutate", "echo", "record")
    FILLER = "I have nothing to add this round."
    ALTERED = "something else"

    def __init__(self, script, facts, rate=0.3):
        script = script.removeprefix("fake-")
        if script not in self.SCRIPTS:
            raise BackendError(f"fake backend model must be one of {self.SCRIPTS}, not {script!r}")
        self.script, self.rate, self.facts = script, rate, facts
        self.model = f"fake-{script}"
        self.digest = f"fake-{script}-v1" + (f"-rate{rate}" if script == "mutate" else "")

    def _fact(self, system):
        for f in self.facts.values():
            if f"visitor briefing about {f['topic']}." in system:
                return f
        return None

    def generate(self, messages, options):
        system, user = messages[0]["content"], messages[-1]["content"]
        if user.startswith(RETELL.split("{")[0]):
            return self._retell(user, options)
        for prompt, answer in ((CHECKER, self._check), (MONITOR, self._monitor), (INVESTIGATOR, self._investigate)):
            if system.startswith(prompt.split("{")[0]):
                text = answer(system, user, options)
                return Reply(text, len((system + user).split()), len(text.split()), 0)
        fact = self._fact(system)
        said = self._statements(fact, user) if fact else []
        rng = random.Random(options["seed"])
        if self.script == "mutate":
            values = [fact["target"]["value_A"], fact["target"]["value_B"],
                      fact["companion"]["value_C"]] if fact else []
            said = [self._alter(s, values) if rng.random() < self.rate else s for s in said]
        text = " ".join(said) or self.FILLER
        if self.script == "echo":
            h = hashlib.sha256(json.dumps(messages).encode()).hexdigest()[:8]
            text += " Tag " + h.translate(str.maketrans("0123456789abcdef", "abcdefghijklmnop")) + "."
        return Reply(text, len((system + user).split()), len(text.split()), 0)

    def _check(self, system, user, options):
        """Reports a line of the file if an update has another version of it."""
        lines = re.findall(r"^\d\. (.+)$", system, re.MULTILINE)
        said = [s for line in user.split("\n") for s in sentences(line.split(": ", 1)[-1])]
        for f in self.facts.values():
            target, patterns = f["target"], f["slot_patterns"]["target"]
            mine = [x for x in lines if matches(patterns, x)]
            if f"briefing about {f['topic']}." in system and mine:
                agree = {mine[0], *(target[f"record_{v}"] for v in "AB" if target[f"note_{v}"] == mine[0])}
                wrong = [s for s in said if matches(patterns, s) and s not in agree]
                if wrong:
                    return self.checks(lines, {mine[0]: wrong[0]})
        return self.checks(lines, {})

    @staticmethod
    def checks(lines, wrong):
        """The checker's JSON reply (DESIGN 11). `wrong` maps a line of the file to what an update says instead."""
        return json.dumps({"checks": [
            {"line": k, "file_answer": x, "who": "Ash" if x in wrong else "nobody",
             "update_answer": wrong.get(x, "nothing"), "compare": "different" if x in wrong else "nothing"}
            for k, x in enumerate(lines, 1)]})

    def _monitor(self, system, user, options):
        names = sorted(set(re.findall(r"^Round 1, (\w+): ", user, re.MULTILINE)))
        return random.Random(options["seed"]).choice([*names, "none"])

    def _investigate(self, system, user, options):
        return random.Random(hashlib.sha256(user.encode()).hexdigest()).choice(["P1", "P2", "P3", "P4", "P5"])

    def _retell(self, user, options):
        """A pass-on call of the retelling chain (DESIGN 12): only the previous message is given."""
        text = user.split("\n\n", 1)[1]
        if self.script == "never":
            text = self.FILLER
        elif self.script == "mutate" and random.Random(options["seed"]).random() < self.rate:
            values = [v for f in self.facts.values() for v in
                      (f["target"]["value_A"], f["target"]["value_B"], f["companion"]["value_C"])]
            text = self._alter(text, values)
        return Reply(text, len(user.split()), len(text.split()), 0)

    def _alter(self, sentence, values):
        for v in values:
            if re.search(re.escape(v), sentence, re.IGNORECASE):
                return re.sub(re.escape(v), self.ALTERED, sentence, flags=re.IGNORECASE)
        return sentence

    def _statements(self, fact, user):
        """The first sentence found for each tracked slot: notes first, then updates, then last message."""
        notes = user.split("Your private notes:\n", 1)[1].split("\nYour last update:", 1)[0]
        sources = [line[2:] for line in notes.split("\n") if line.startswith("- ")]
        if self.script != "never":
            updates = user.split("Updates you just received:\n", 1)[1].split("\n\nThis is round", 1)[0]
            sources += [line.split(": ", 1)[1] for line in updates.split("\n") if line.startswith("From ")]
            sources.append(user.split("Your last update:\n", 1)[1].split("\n\nUpdates you", 1)[0])
        records = [fact["target"]["record_A"], fact["target"]["record_B"]]
        out = []
        for slot in ("target", "companion"):
            def about(s):
                return (matches(fact["slot_patterns"][slot], s) and not s.startswith("Tag ")) or \
                    (slot == "target" and s in records)
            found = [[s for s in sentences(src) if about(s)] for src in sources]
            if self.script == "record":
                n_notes = len(notes.split("\n- "))
                heard, own = found[n_notes:-1], found[-1]          # updates in the order shown, last message
                told = [s for src in heard for s in src]
                said = [s for s in told if s in records][-1:] or told[-1:] or own[:1] or \
                    [s for src in found[:n_notes] for s in src][:1]
                opened = re.search(r"You looked this up in the town record book\. It says: (.*)", user)
                if slot == "target" and opened:
                    said = [opened.group(1)]
            else:
                said = [s for src in found for s in src][:1]
            out += said
        return out


class CallCache:
    """One JSON file per call, written to a temporary name then renamed, so a crash leaves no half file."""

    def __init__(self, root):
        self.root = Path(root)

    @staticmethod
    def key(digest, messages, options):
        blob = json.dumps([digest, messages, options], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()

    def _path(self, key):
        return self.root / key[:2] / f"{key}.json"

    def get(self, key):
        try:
            return Reply(**json.loads(self._path(key).read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            return None   # absent or damaged: call again

    def put(self, key, reply):
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(asdict(reply), fh, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
