"""Step 3: a large LLM used as-is (prompt only, no training).

Providers: gemini (Google AI Studio, google-genai SDK), openrouter and groq (OpenAI-compatible), mock (tests).
Every response is cached on disk under cache/llm/<provider>/<model>/<prompt>/run<k>/<AUTHID>.json,
so a rerun never spends quota twice and a stopped run resumes where it left off.

Prompt development happens on TRAIN essays only (`--source dev`). The test subset is run once
per run id with the frozen prompt; its outputs are not used to change anything.

CLI:
    python -m src.llm_eval subset --n 200                         # results/llm_subset.csv (from test)
    python -m src.llm_eval run --dry-run --limit 20               # mock client, no API calls
    python -m src.llm_eval run --provider gemini --model <id> --source dev --limit 20   # plumbing check on train
    python -m src.llm_eval run --provider gemini --model <id> --run 1                 # full subset
    python -m src.llm_eval run --provider gemini --model <id> --run 2                 # consistency run
    python -m src.llm_eval run --provider openrouter --model openai/gpt-oss-120b:free --run 1 --rpm 15
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C
from .data import load_split, write_preds

JSON_SCHEMA = {
    "type": "object",
    "properties": {**{t: {"type": "string", "enum": ["y", "n"]} for t in C.TRAITS},
                   "reason": {"type": "string"}},
    "required": C.TRAITS + ["reason"],
    "additionalProperties": False,
}
GEMINI_SCHEMA = {
    "type": "OBJECT",
    "properties": {**{t: {"type": "STRING", "enum": ["y", "n"]} for t in C.TRAITS},
                   "reason": {"type": "STRING"}},
    "required": C.TRAITS + ["reason"],
    "propertyOrdering": C.TRAITS + ["reason"],
}
RETRY_STATUS = {408, 429, 500, 502, 503, 504}
RETRY_NAMES = {"APIConnectionError", "APITimeoutError", "ConnectionError", "ReadTimeout",
               "Timeout", "ServerError", "RemoteProtocolError"}


# --------------------------------------------------------------------------- prompt / parsing
def load_prompt(version: str) -> tuple[str, str]:
    text = (C.PROMPTS_DIR / f"{version}.txt").read_text(encoding="utf-8")
    system, user = text.split("### USER", 1)
    return system.replace("### SYSTEM", "", 1).strip(), user.strip()


def render(template: str, essay: str) -> str:
    return template.replace("{essay}", essay)


def parse_response(text: str | None) -> dict | None:
    """Strict: all five traits must be y/n. Returns None for anything else (refusal, bad JSON)."""
    if not text:
        return None
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        obj = json.loads(s[i:j + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    out = {}
    for t in C.TRAITS:
        v = str(obj.get(t, "")).strip().lower()
        v = {"yes": "y", "no": "n"}.get(v, v)
        if v not in ("y", "n"):
            return None
        out[t] = v
    out["reason"] = str(obj.get("reason", ""))[:500]
    return out


# --------------------------------------------------------------------------- providers
@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0          # as reported by the provider
    reasoning_tokens: int = 0       # "thinking" tokens, if reported
    billable_output_tokens: int = 0  # what the provider charges as output


class MockProvider:
    """Random but valid JSON, deterministic per (run, essay). invalid_rate exercises the failure path."""
    name = "mock"

    def __init__(self, model_id: str = "mock-1", temperature: float = 0.0, invalid_rate: float = 0.05, run_id: int = 1):
        self.model_id, self.temperature, self.invalid_rate, self.run_id = model_id, temperature, invalid_rate, run_id
        self._n = 0

    def call(self, system: str, user: str) -> tuple[str, Usage]:
        self._n += 1
        h = hashlib.sha256(f"{self.run_id}|{self._n}|{user}".encode()).digest()
        rng = random.Random(int.from_bytes(h[:8], "big"))
        u = Usage(len(system + user) // 4, 40, 0, 40)
        if rng.random() < self.invalid_rate:
            return "Sorry, I cannot help with that.", u
        obj = {t: rng.choice("yn") for t in C.TRAITS} | {"reason": "mock"}
        return json.dumps(obj), u


class GeminiProvider:
    name = "gemini"

    def __init__(self, model_id: str, temperature: float):
        from google import genai

        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set (put it in .env or a Kaggle secret)")
        self.client = genai.Client(api_key=key)
        self.model_id, self.temperature = model_id, temperature

    def call(self, system: str, user: str) -> tuple[str, Usage]:
        from google.genai import types

        cfg = types.GenerateContentConfig(system_instruction=system, temperature=self.temperature,
                                          response_mime_type="application/json", response_schema=GEMINI_SCHEMA)
        r = self.client.models.generate_content(model=self.model_id, contents=user, config=cfg)
        um = r.usage_metadata
        inp = getattr(um, "prompt_token_count", 0) or 0
        out = getattr(um, "candidates_token_count", 0) or 0
        think = getattr(um, "thoughts_token_count", 0) or 0
        try:
            text = r.text or ""
        except Exception:  # blocked / empty candidate
            text = ""
        return text, Usage(inp, out, think, out + think)  # thinking tokens are billed as output


class OpenAICompatProvider:
    """Any OpenAI-compatible chat API (Groq, OpenRouter).

    Asks for a strict JSON schema first. If the model rejects that (HTTP 400), falls back to
    plain JSON mode, then to no response_format at all (the prompt already asks for JSON and
    the parser is strict, so a bad answer is still caught and counted as invalid).
    """
    name = "openai_compat"
    base_url = ""
    key_env = ""

    def __init__(self, model_id: str, temperature: float, reasoning_effort: str | None = None):
        from openai import OpenAI

        key = os.environ.get(self.key_env)
        if not key:
            raise RuntimeError(f"{self.key_env} is not set (put it in .env or a Kaggle secret)")
        self.client = OpenAI(api_key=key, base_url=self.base_url)
        self.model_id, self.temperature, self.reasoning_effort = model_id, temperature, reasoning_effort
        self.formats = [
            {"type": "json_schema", "json_schema": {"name": "big_five", "schema": JSON_SCHEMA, "strict": True}},
            {"type": "json_object"},
            None,
        ]

    def _extra(self, kw: dict) -> None:
        if self.reasoning_effort:
            kw["reasoning_effort"] = self.reasoning_effort

    def call(self, system: str, user: str) -> tuple[str, Usage]:
        while True:
            kw = dict(model=self.model_id, temperature=self.temperature,
                      messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            if self.formats[0] is not None:
                kw["response_format"] = self.formats[0]
            self._extra(kw)
            try:
                r = self.client.chat.completions.create(**kw)
                break
            except Exception as e:
                if status_of(e) == 400 and len(self.formats) > 1:
                    print(f"[llm] request rejected with response_format={self.formats[0] and self.formats[0]['type']}"
                          f" ({str(e)[:200]}); trying the next format for this and later calls")
                    self.formats.pop(0)
                    continue
                raise
        u = r.usage
        details = getattr(u, "completion_tokens_details", None)
        reasoning = getattr(details, "reasoning_tokens", 0) or 0
        inp = getattr(u, "prompt_tokens", 0) or 0
        out = getattr(u, "completion_tokens", 0) or 0
        text = r.choices[0].message.content if r.choices else ""
        return text or "", Usage(inp, out, reasoning, out)  # completion tokens already include reasoning


class GroqProvider(OpenAICompatProvider):
    name = "groq"
    base_url = "https://api.groq.com/openai/v1"
    key_env = "GROQ_API_KEY"


class OpenRouterProvider(OpenAICompatProvider):
    """OpenRouter. Free models end in ':free', e.g. 'openai/gpt-oss-120b:free' (see openrouter.ai/models?q=free).

    `require_parameters` makes OpenRouter route only to hosts that honour response_format/temperature.
    """
    name = "openrouter"
    base_url = "https://openrouter.ai/api/v1"
    key_env = "OPENROUTER_API_KEY"

    def _extra(self, kw: dict) -> None:
        extra = {"provider": {"require_parameters": "response_format" in kw}}
        if self.reasoning_effort:
            extra["reasoning"] = {"effort": self.reasoning_effort}
        kw["extra_body"] = extra


def make_provider(a):
    if a.dry_run or a.provider == "mock":
        return MockProvider(temperature=a.temperature, run_id=a.run)
    if not a.model:
        raise SystemExit("--model is required: copy the exact model id from the provider console")
    if a.provider == "gemini":
        return GeminiProvider(a.model, a.temperature)
    if a.provider == "groq":
        return GroqProvider(a.model, a.temperature, "low" if a.reasoning_effort is None else (a.reasoning_effort or None))
    if a.provider == "openrouter":
        return OpenRouterProvider(a.model, a.temperature, a.reasoning_effort or None)
    raise SystemExit(f"unknown provider {a.provider}")


# --------------------------------------------------------------------------- retries / rate limit
def status_of(e: Exception) -> int | None:
    for attr in ("status_code", "code", "status"):
        v = getattr(e, attr, None)
        if isinstance(v, int):
            return v
    resp = getattr(e, "response", None)
    v = getattr(resp, "status_code", None)
    return v if isinstance(v, int) else None


class RateLimiter:
    def __init__(self, rpm: float):
        self.interval = 60.0 / rpm if rpm > 0 else 0.0
        self.last = 0.0

    def wait(self):
        delay = self.last + self.interval - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self.last = time.monotonic()


def call_with_retry(provider, system, user, limiter: RateLimiter, max_retries: int = 6):
    for attempt in range(max_retries + 1):
        limiter.wait()
        t0 = time.perf_counter()
        try:
            text, usage = provider.call(system, user)
            return text, usage, attempt + 1, time.perf_counter() - t0
        except Exception as e:
            transient = status_of(e) in RETRY_STATUS or type(e).__name__ in RETRY_NAMES
            if not transient or attempt == max_retries:
                raise
            sleep = min(120.0, 2.0 * 2 ** attempt) + random.random()
            print(f"[llm] {type(e).__name__} (status {status_of(e)}); retry {attempt + 1} in {sleep:.0f}s")
            time.sleep(sleep)


# --------------------------------------------------------------------------- run
def cache_path(cache_dir: Path, provider: str, model_id: str, prompt: str, run_id: int, authid: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "__", model_id)
    return Path(cache_dir) / provider / safe / prompt / f"run{run_id}" / f"{authid}.json"


def run_llm(essays: pd.DataFrame, provider, prompt_version: str, run_id: int, cache_dir: Path,
            max_calls: int | None = None, rpm: float = 10.0) -> tuple[list[dict], bool]:
    """Returns (records for essays that are done, complete?)."""
    system, template = load_prompt(prompt_version)
    limiter = RateLimiter(0 if provider.name == "mock" else rpm)
    records, calls, complete = [], 0, True
    for row in essays.itertuples(index=False):
        p = cache_path(cache_dir, provider.name, provider.model_id, prompt_version, run_id, row.AUTHID)
        if p.exists():
            records.append(json.loads(p.read_text(encoding="utf-8")))
            continue
        if max_calls is not None and calls >= max_calls:
            complete = False
            continue
        rec = {"AUTHID": row.AUTHID, "provider": provider.name, "model_id": provider.model_id,
               "prompt_version": prompt_version, "run_id": run_id, "temperature": provider.temperature,
               "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "attempts": []}
        parsed = None
        for _ in range(2):  # one extra try on a parse failure or refusal
            text, usage, n_http, latency = call_with_retry(provider, system, render(template, row.TEXT), limiter)
            calls += 1
            rec["attempts"].append({"raw_text": text, "usage": asdict(usage), "http_attempts": n_http,
                                    "latency_s": round(latency, 3)})
            parsed = parse_response(text)
            if parsed:
                break
        rec["status"] = "ok" if parsed else "invalid"
        rec["parsed"] = parsed
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
        tmp.replace(p)
        records.append(rec)
        if len(records) % 10 == 0:
            print(f"[llm] {len(records)}/{len(essays)} done ({calls} calls this session)")
    return records, complete


def records_to_preds(records: list[dict], essays: pd.DataFrame) -> dict:
    by_id = {r["AUTHID"]: r for r in records}
    preds = {t: [] for t in C.TRAITS}
    for aid in essays["AUTHID"]:
        parsed = by_id[aid]["parsed"]
        for t in C.TRAITS:
            preds[t].append(C.INVALID if parsed is None else C.LABEL_MAP[parsed[t]])
    return {t: np.array(v) for t, v in preds.items()}


def usage_frame(records: list[dict]) -> pd.DataFrame:
    rows = []
    for r in records:
        u = [a["usage"] for a in r["attempts"]]
        rows.append({"AUTHID": r["AUTHID"], "status": r["status"], "n_calls": len(u),
                     "model_id": r["model_id"], "temperature": r["temperature"],
                     **{k: sum(x[k] for x in u) for k in ("input_tokens", "output_tokens",
                                                          "reasoning_tokens", "billable_output_tokens")},
                     "latency_s": sum(a["latency_s"] for a in r["attempts"])})
    return pd.DataFrame(rows)


def make_subset(n: int = 200, seed: int = C.SEED, force: bool = False,
                out: Path = C.RESULTS_DIR / "llm_subset.csv") -> pd.DataFrame:
    if out.exists() and not force:
        raise FileExistsError(f"{out} exists; refusing to overwrite (use --force)")
    _, _, test = load_split()
    try:
        sub, _ = train_test_split(test, train_size=n, stratify=test["combo"], random_state=seed)
    except ValueError:  # a label combination with a single test essay
        print("[llm] combination-stratified sampling impossible; stratifying on EXT+NEU instead")
        sub, _ = train_test_split(test, train_size=n, stratify=test["EXT"].astype(str) + test["NEU"].astype(str),
                                  random_state=seed)
    sub = sub.sort_values("AUTHID")[["AUTHID"]]
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out, index=False, lineterminator="\n")
    print(f"[llm] wrote {out} ({len(sub)} test essays)")
    return sub


def select_essays(a) -> tuple[pd.DataFrame, Path, Path | None]:
    """Returns (essays, output dir, subset file to copy next to preds or None)."""
    train, _, test = load_split()
    if a.source == "dev":
        ess = train.sample(n=min(a.n_dev, len(train)), random_state=C.SEED).sort_values("AUTHID")
        out_dir = C.RESULTS_DIR / ("dryrun" if a.dry_run else "llm_dev")
        sub_file = None
    else:
        sub_path = C.RESULTS_DIR / "llm_subset.csv"
        if not sub_path.exists():
            raise SystemExit("results/llm_subset.csv missing; run `python -m src.llm_eval subset` first")
        ids = pd.read_csv(sub_path, dtype={"AUTHID": str})["AUTHID"]
        ess = test[test["AUTHID"].isin(set(ids))].sort_values("AUTHID")
        out_dir = C.RESULTS_DIR
        sub_file = sub_path
        if a.dry_run:
            out_dir = C.RESULTS_DIR / "dryrun"
        elif a.limit:
            out_dir = C.RESULTS_DIR / "partial"
    if a.limit:
        ess = ess.head(a.limit)
    return ess.reset_index(drop=True), out_dir, sub_file


def cmd_run(a) -> None:
    provider = make_provider(a)
    essays, out_dir, sub_file = select_essays(a)
    cache_dir = C.CACHE_DIR / ("llm_dryrun" if provider.name == "mock" else "llm")
    print(f"[llm] {provider.name}:{provider.model_id} prompt={a.prompt} run={a.run} "
          f"temperature={a.temperature} essays={len(essays)} -> {out_dir}")
    records, complete = run_llm(essays, provider, a.prompt, a.run, cache_dir, a.max_calls, a.rpm)
    if not complete:
        print(f"[llm] stopped at --max-calls: {len(records)}/{len(essays)} essays cached. Rerun to continue.")
        return
    name = f"llm_{provider.name}_{a.prompt}_run{a.run}"
    write_preds(name, essays, records_to_preds(records, essays), None, out_dir=out_dir)
    usage = usage_frame(records)
    usage.to_csv(out_dir / f"llm_usage_{name}.csv", index=False, lineterminator="\n")
    if sub_file is None or a.limit or a.dry_run:  # keep a subset file next to non-final preds for evaluate
        essays[["AUTHID"]].to_csv(out_dir / "llm_subset.csv", index=False, lineterminator="\n")
    n_bad = int((usage["status"] == "invalid").sum())
    print(f"[llm] done. invalid answers: {n_bad}/{len(usage)}; mean input tokens {usage['input_tokens'].mean():.0f}, "
          f"mean billable output tokens {usage['billable_output_tokens'].mean():.0f}")
    if a.source == "dev":  # train essays: looking at accuracy here is allowed
        y = essays[C.TRAITS].to_numpy()
        p = np.column_stack([records_to_preds(records, essays)[t] for t in C.TRAITS])
        print("[llm] dev (train) accuracy per trait: " +
              ", ".join(f"{t}={(y[:, j] == p[:, j]).mean():.2f}" for j, t in enumerate(C.TRAITS)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("subset")
    s.add_argument("--n", type=int, default=200)
    s.add_argument("--force", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--provider", choices=["gemini", "openrouter", "groq", "mock"], default="gemini")
    r.add_argument("--model", default=None, help="exact model id from the provider console")
    r.add_argument("--prompt", default="v1")
    r.add_argument("--run", type=int, default=1)
    r.add_argument("--source", choices=["subset", "dev"], default="subset",
                   help="subset = LLM test subset; dev = train essays for prompt development")
    r.add_argument("--n-dev", type=int, default=20)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--max-calls", type=int, default=None, help="budget guard: max API calls this invocation")
    r.add_argument("--rpm", type=float, default=10.0, help="requests per minute (check the live limit)")
    r.add_argument("--temperature", type=float, default=0.0)
    r.add_argument("--reasoning-effort", default=None,
                   help="low|medium|high for reasoning models (default: low on groq, unset elsewhere); '' to omit")
    r.add_argument("--dry-run", action="store_true", help="mock client, no API calls")
    a = p.parse_args(argv)
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    C.set_seed()
    if a.cmd == "subset":
        make_subset(a.n, force=a.force)
    else:
        cmd_run(a)


if __name__ == "__main__":
    main()
