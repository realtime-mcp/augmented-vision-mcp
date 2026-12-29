"""Dual-Mode Lip-Reading Steered-LLM Applet (`realtime-vision-lip-applet`).

Runs both:
1. Live Browser Mode (`video_footer` slot): Dynamically binds to an upstream
   `realtime-vision-mcp` SSE stream (`POST /v1/bind-stream`), consumes
   `event: lip_candidates` word lattices, calls Coordinator's OpenAI-compatible
   primary chat model proxy (`/v1/serving/models/default/v1/chat/completions` +
   `/tokenize`, or any configured `modelAlias` / external `YPIPE_LLM_BASE_URL`),
   and streams `draft` -> `committed` subtitles via `GET /events` (SSE).
2. Headless SmartPipes Mode (`POST /v1/process`): Accepts a batch lattice JSON
   payload and returns the rescored sentence synchronously with zero UI.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import queue
import secrets
import sys
import threading
import time
from typing import Any
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("augmented_vision_mcp.lip_applet")

MIN_BIAS = -10.0
MAX_BIAS = 6.0
MAX_BIASED_PHRASES = 64
MAX_SUBTITLE_TOKENS = 64
DEFAULT_DEBUG_TRACE_PATH = Path.home() / ".cache" / "realtime-vision-mcp" / "logs" / "lip_applet_trace.jsonl"


def _resolve_debug_trace_path() -> Path | None:
    raw = os.environ.get("LIP_APPLET_DEBUG_LOG", "").strip()
    if raw.lower() in ("0", "false", "off", "none"):
        return None
    return Path(raw) if raw else DEFAULT_DEBUG_TRACE_PATH


def _append_debug_trace(entry: dict[str, Any]) -> None:
    path = _resolve_debug_trace_path()
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


def derive_model_root_url(llm_base_url: str) -> str:
    """Derives the model root URL (parent of `/v1`) where llama-server exposes `/tokenize`."""
    cleaned = (llm_base_url or "").strip().rstrip("/")
    if cleaned.endswith("/v1"):
        return cleaned[:-3]
    return cleaned


def _escape_gbnf_literal(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ").replace("\r", " ").strip()


_SILENCE_NOISE_WORDS = frozenset({"the", "you", "i", "a", "it", "s", "'", "and", "no", "we", "to"})
_BROKEN_CONTRACTION_TOKENS = frozenset(
    {"doesn", "didn", "don", "won", "can", "isn", "aren", "wasn", "weren", "wouldn", "couldn", "shouldn", "ing"}
)


def _is_clean_hypothesis_text(text: str) -> bool:
    words = [w.strip(".,!?;:\"'()[]{}").lower() for w in (text or "").split() if w.strip()]
    if not words:
        return False
    for i, w in enumerate(words):
        if w in _BROKEN_CONTRACTION_TOKENS:
            return False
        if i > 0 and w == words[i - 1]:
            return False
    return True


def _is_silence_hallucination(slots: list[dict[str, Any]], hypotheses: list[dict[str, Any]], raw_top1: str) -> bool:
    """Detects Auto-AVSR's classic resting-mouth 1-word low-confidence noise ('the', 'you', 'it', ''')."""
    norm = raw_top1.strip().lower()
    if not norm:
        return True
    if len(slots) <= 1 and norm in _SILENCE_NOISE_WORDS:
        top_hyp_score = float(hypotheses[0].get("score", 0.0)) if hypotheses and isinstance(hypotheses[0], dict) else 0.0
        if top_hyp_score < 0.36:
            return True
    return False


def build_lattice_gbnf_grammar(
    slots: list[dict[str, Any]],
    hypotheses: list[dict[str, Any]] | None = None,
    domain_hints: list[str] | None = None,
) -> str | None:
    """Builds a lattice-constrained GBNF grammar so llama-server scores ONLY valid candidate paths."""
    clean_slots: list[list[str]] = []
    extra_hints = [_escape_gbnf_literal(str(h)) for h in (domain_hints or [])[:8] if str(h or "").strip()]
    for slot in slots[:40]:
        if not isinstance(slot, dict):
            continue
        words: list[str] = []
        seen: set[str] = set()
        for c in (slot.get("candidates") or [])[:4]:
            if not isinstance(c, dict):
                continue
            w = _escape_gbnf_literal(str(c.get("word") or ""))
            if w and w.lower() not in seen and w.lower() not in _BROKEN_CONTRACTION_TOKENS:
                seen.add(w.lower())
                words.append(w)
        for h in extra_hints:
            if h and h.lower() not in seen:
                seen.add(h.lower())
                words.append(h)
        if words:
            clean_slots.append(words)

    if not clean_slots:
        return None

    rules: list[str] = []
    lattice_expr = ' " " '.join(f"s{i}" for i in range(len(clean_slots)))
    hyp_literals: list[str] = []
    seen_hyps: set[str] = set()
    top_hyp_score = (
        float(hypotheses[0].get("score", 0.0))
        if hypotheses and isinstance(hypotheses[0], dict)
        else 0.0
    )
    for h in (hypotheses or [])[:5]:
        if isinstance(h, dict):
            score = float(h.get("score", 0.0))
            if top_hyp_score > 0.0 and score < (top_hyp_score * 0.42):
                continue
            txt = _escape_gbnf_literal(str(h.get("text") or ""))
            if txt and txt.lower() not in seen_hyps and _is_clean_hypothesis_text(txt):
                seen_hyps.add(txt.lower())
                hyp_literals.append(f'"{txt}"')

    if hyp_literals:
        rules.append("root ::= lattice | " + " | ".join(hyp_literals))
        rules.append(f"lattice ::= {lattice_expr}")
    else:
        rules.append(f"root ::= {lattice_expr}")

    for i, words in enumerate(clean_slots):
        alts = " | ".join(f'"{w}"' for w in words)
        rules.append(f"s{i} ::= {alts}")
    return "\n".join(rules)


class SteeredLipDecoder:
    """Rescores ordered lip-reading word-candidate lattices via standard `/v1/chat/completions` + `/tokenize`."""

    def __init__(
        self,
        coordinator_url: str | None = None,
        llm_base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 15.0,
    ) -> None:
        self.coordinator_url = (
            coordinator_url
            or os.environ.get("YPIPE_COORDINATOR_URL", "http://127.0.0.1:12000")
        ).strip().rstrip("/")
        self.default_llm_base_url = (
            llm_base_url
            or os.environ.get("YPIPE_LLM_BASE_URL", "")
            or f"{self.coordinator_url}/v1/serving/models/default/v1"
        ).strip().rstrip("/")
        self.api_key = (api_key or os.environ.get("YPIPE_LLM_API_KEY", "")).strip()
        self.timeout_s = max(2.0, float(timeout_s))
        self._opener = urllib_request.build_opener(urllib_request.ProxyHandler({}))
        self._tokenize_supported_by_root: dict[str, bool] = {}
        self._soft_mode_by_base: dict[str, tuple[float, bool]] = {}

        # Per-instance LRU cache: (model_root, text) -> tuple[int, ...]
        @lru_cache(maxsize=2048)
        def _cached_tokenize(model_root: str, text: str) -> tuple[int, ...]:
            return self._fetch_tokenize(model_root, text)

        self._cached_tokenize = _cached_tokenize

    def resolve_llm_base_url(self, model_alias: str | None = None, llm_base_url: str | None = None) -> str:
        if llm_base_url and llm_base_url.strip():
            return llm_base_url.strip().rstrip("/")
        if model_alias and model_alias.strip():
            safe_alias = urllib_parse.quote(model_alias.strip(), safe="")
            return f"{self.coordinator_url}/v1/serving/models/{safe_alias}/v1"
        return self.default_llm_base_url

    def _supports_soft_rewrite(self, target_base: str) -> bool:
        """Returns True when the served LLM is >= 1.5B params (capable of soft logit_bias homophene repair)."""
        now_t = time.monotonic()
        cached = self._soft_mode_by_base.get(target_base)
        if cached is not None and (now_t - cached[0]) < 30.0:
            return cached[1]
        is_large = False
        url = f"{target_base}/models"
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            req = urllib_request.Request(url, headers=headers, method="GET")
            with self._opener.open(req, timeout=2.0) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    entries = data.get("data") or data.get("models") or []
                    if isinstance(entries, list) and entries and isinstance(entries[0], dict):
                        first = entries[0]
                        meta = first.get("meta") if isinstance(first.get("meta"), dict) else {}
                        n_params = meta.get("n_params")
                        if isinstance(n_params, (int, float)) and n_params > 0:
                            is_large = n_params >= 1_500_000_000
                        else:
                            ident = str(first.get("id") or first.get("name") or "").lower()
                            is_large = not any(tag in ident for tag in ("0p5b", "0.5b", "0p6b", "0.6b", "0p8b", "0.8b", "1b"))
        except Exception:
            is_large = False
        self._soft_mode_by_base[target_base] = (now_t, is_large)
        return is_large

    def _fetch_tokenize(self, model_root: str, text: str) -> tuple[int, ...]:
        if self._tokenize_supported_by_root.get(model_root) is False:
            return ()
        url = f"{model_root}/tokenize"
        body = json.dumps({"content": text, "add_special": False}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib_request.Request(url, data=body, headers=headers, method="POST")
        try:
            with self._opener.open(req, timeout=min(4.0, self.timeout_s)) as resp:
                if resp.status != 200:
                    self._tokenize_supported_by_root[model_root] = False
                    return ()
                data = json.loads(resp.read().decode("utf-8"))
                toks = data.get("tokens")
                if isinstance(toks, list):
                    self._tokenize_supported_by_root[model_root] = True
                    return tuple(int(t) for t in toks if isinstance(t, int))
        except Exception:
            self._tokenize_supported_by_root[model_root] = False
        return ()

    def build_logit_bias_map(
        self,
        model_root: str,
        slots: list[dict[str, Any]],
        domain_hints: list[str] | None = None,
        bias_strength: float = 2.2,
    ) -> dict[str, float]:
        """Builds first-token-only BPE logit biases for both 'word' and ' word'."""
        strength = max(0.0, min(MAX_BIAS, float(bias_strength)))
        if strength <= 0.0:
            return {}

        word_weights: dict[str, float] = {}
        for slot in slots:
            for cand in slot.get("candidates", [])[:4]:
                w = str(cand.get("word") or "").strip()
                sc = float(cand.get("score") or 0.25)
                if not w:
                    continue
                weight = max(MIN_BIAS, min(MAX_BIAS, round(strength * (0.45 + 0.55 * sc), 2)))
                if w not in word_weights or weight > word_weights[w]:
                    word_weights[w] = weight

        for hint in (domain_hints or [])[:16]:
            w = str(hint or "").strip()
            if w and w not in word_weights:
                word_weights[w] = round(min(MAX_BIAS, strength * 0.65), 2)

        # Keep top MAX_BIASED_PHRASES highest-weight words
        top_words = sorted(word_weights.items(), key=lambda kv: -kv[1])[:MAX_BIASED_PHRASES]
        bias_map: dict[str, float] = {}
        for word, weight in top_words:
            for variant in (word, f" {word}"):
                toks = self._cached_tokenize(model_root, variant)
                if toks:
                    first_id = str(toks[0])
                    if first_id not in bias_map or weight > bias_map[first_id]:
                        bias_map[first_id] = weight
        return bias_map

    def decode_lattice(
        self,
        lattice: dict[str, Any],
        committed_context: str = "",
        domain_context: str = "",
        extra_vocabulary: list[str] | None = None,
        bias_strength: float = 2.2,
        grammar: str | None = None,
        model_alias: str | None = None,
        llm_base_url: str | None = None,
        max_tokens: int = 48,
    ) -> dict[str, Any]:
        """Rescores a lip-reading lattice into a clean natural sentence."""
        t0 = time.monotonic()
        slots = lattice.get("slots") or []
        if not slots and isinstance(lattice.get("utterances"), list):
            slots = [s for u in lattice["utterances"] for s in (u.get("slots") or [])]

        top1_fallback = " ".join(
            str(s["candidates"][0]["word"])
            for s in slots
            if isinstance(s, dict) and s.get("candidates")
        ).strip()

        if not slots:
            return {
                "transcript": "",
                "segments": [],
                "modelUsed": None,
                "steeringApplied": False,
                "fallback": "empty_lattice",
                "latencyMs": 0,
            }

        target_base = self.resolve_llm_base_url(model_alias=model_alias, llm_base_url=llm_base_url)
        model_root = derive_model_root_url(target_base)
        hints = list(lattice.get("domainHints") or []) + list(extra_vocabulary or [])
        hypotheses = lattice.get("hypotheses") if isinstance(lattice.get("hypotheses"), list) else []
        logit_bias = self.build_logit_bias_map(
            model_root=model_root,
            slots=slots,
            domain_hints=hints,
            bias_strength=bias_strength,
        )

        slot_lines = []
        for idx, slot in enumerate(slots[:16], start=1):
            cands = slot.get("candidates") or []
            cand_str = " | ".join(
                f"{c.get('word')} ({float(c.get('score', 0.0)):.2f})" for c in cands[:4]
            )
            slot_lines.append(f"[{idx}] {cand_str}")

        sys_prompt = (
            "You decode silent lip-reading word-candidate lattices into the single most plausible, "
            "natural spoken English phrase. Pick the best word at each slot (or the best full hypothesis) "
            "and output ONLY the reconstructed phrase with no explanation."
        )
        if domain_context.strip():
            sys_prompt += f" Domain context: {domain_context.strip()}"

        user_parts = []
        if committed_context.strip():
            user_parts.append(f"Prior spoken context: {committed_context.strip()[-240:]}")
        if hypotheses:
            hyp_lines = [
                f"{idx}. \"{h.get('text')}\" ({float(h.get('score', 0.0)):.2f})"
                for idx, h in enumerate(hypotheses[:5], start=1)
                if isinstance(h, dict) and h.get("text")
            ]
            if hyp_lines:
                user_parts.append("Top-K VSR phrase hypotheses:\n" + "\n".join(hyp_lines))
        user_parts.append("Ordered word-candidate slots:\n" + "\n".join(slot_lines))
        user_prompt = "\n\n".join(user_parts)

        soft_rewrite = (not (grammar and grammar.strip())) and self._supports_soft_rewrite(target_base)
        rescoring_mode = "soft_logit_bias" if soft_rewrite else "strict_lattice_gbnf"
        plain_english_grammar = 'root ::= [A-Za-z0-9\' ,.?!-]+'

        if soft_rewrite:
            effective_grammar = plain_english_grammar
            sys_prompt = (
                "You are an expert silent lip-reading decoder. The visual model outputs approximate "
                "English words with homophene errors (e.g. p/b/m, f/v, t/d/n, k/g/h look alike on lips). "
                "Reconstruct the single most natural, grammatical English sentence the speaker most likely said, "
                "keeping high-confidence anchor words and fixing obvious homophene/missing-word errors. "
                "Output ONLY the cleaned spoken sentence with no quotes or explanation."
            )
            if domain_context.strip():
                sys_prompt += f" Domain context: {domain_context.strip()}"
        else:
            effective_grammar = (grammar or "").strip() or (
                build_lattice_gbnf_grammar(slots, hypotheses=hypotheses, domain_hints=hints) or ""
            )

        # For tiny (<1.5B) models, use pure LM continuation (/v1/completions) + strict lattice GBNF.
        # For >=1.5B chat models, use /v1/chat/completions + soft logit_bias + plain-English grammar
        # so the LLM stays anchored to ONNX words while freely repairing homophenes.
        cont_parts = []
        if domain_context.strip():
            cont_parts.append(f"Topic: {domain_context.strip()}")
        if committed_context.strip():
            cont_parts.append(f"Spoken transcript: {committed_context.strip()[-240:]}")
        cont_parts.append("Next spoken phrase: ")
        continuation_prompt = "\n".join(cont_parts)

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        resp_body: dict[str, Any] | None = None
        used_prompt_debug: Any = continuation_prompt
        dynamic_max_tokens = max(max_tokens, min(160, len(slots) * 4 + 12))
        if effective_grammar and not soft_rewrite:
            comp_payload: dict[str, Any] = {
                "model": model_alias or "default",
                "prompt": continuation_prompt,
                "temperature": 0.0,
                "max_tokens": dynamic_max_tokens,
                "repeat_penalty": 1.15,
                "cache_prompt": True,
                "id_slot": -1,
                "stream": False,
                "grammar": effective_grammar,
            }
            if logit_bias:
                comp_payload["logit_bias"] = logit_bias
            comp_req = urllib_request.Request(
                f"{target_base}/completions",
                data=json.dumps(comp_payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            try:
                with self._opener.open(comp_req, timeout=self.timeout_s) as resp:
                    resp_body = json.loads(resp.read().decode("utf-8"))
            except (urllib_error.URLError, urllib_error.HTTPError, TimeoutError, OSError, ValueError):
                resp_body = None

        payload: dict[str, Any] = {
            "model": model_alias or "default",
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.15,
            "max_tokens": dynamic_max_tokens,
            "repeat_penalty": 1.15,
            "cache_prompt": True,
            "id_slot": -1,
            "stream": False,
        }
        if logit_bias:
            payload["logit_bias"] = logit_bias
        if effective_grammar:
            payload["grammar"] = effective_grammar

        url = f"{target_base}/chat/completions"
        try:
            if resp_body is None:
                used_prompt_debug = payload["messages"]
                req = urllib_request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                with self._opener.open(req, timeout=self.timeout_s) as resp:
                    resp_body = json.loads(resp.read().decode("utf-8"))
            choices = resp_body.get("choices") or []
            text = ""
            if choices and isinstance(choices[0], dict):
                msg = choices[0].get("message") or {}
                text = str(msg.get("content") or choices[0].get("text") or "").strip()
            raw_llm_text = text
            # Strip accidental reasoning tags, code fences, or quotes
            text = text.strip().strip('"').strip("'").strip()
            if "\n" in text:
                text = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
            # Guard against tiny bootstrap LLMs emitting code/meta-commentary or duplicate words
            cand_vocab = {
                str(c.get("word", "")).strip().lower()
                for s in slots
                if isinstance(s, dict)
                for c in (s.get("candidates") or [])
                if isinstance(c, dict) and c.get("word")
            }
            out_words = [w.strip(".,!?;:\"'()[]{}").lower() for w in text.split() if w.strip()]
            looks_like_noise = (
                not out_words
                or not _is_clean_hypothesis_text(text)
                or len(out_words) > max(12, len(slots) * 3)
                or any(tok in text for tok in ("# -*-", "```", "def ", "import ", "The model is"))
                or (cand_vocab and not any(w in cand_vocab for w in out_words))
            )
            fallback_reason = None
            if looks_like_noise:
                text = top1_fallback
                fallback_reason = "llm_noise_guard"
            return {
                "transcript": text,
                "rawTop1Text": top1_fallback,
                "hypotheses": hypotheses,
                "segments": slots,
                "modelUsed": resp_body.get("model") or model_alias or "default",
                "rescoringMode": rescoring_mode,
                "steeringApplied": (not looks_like_noise) and bool(logit_bias or effective_grammar),
                "grammarConstrained": (not looks_like_noise) and bool(effective_grammar),
                "biasedTokenCount": len(logit_bias),
                "fallback": fallback_reason,
                "latencyMs": int((time.monotonic() - t0) * 1000),
                "_debug": {
                    "biasStrength": bias_strength,
                    "committedContext": committed_context[-240:],
                    "grammar": effective_grammar,
                    "promptMessages": used_prompt_debug,
                    "logitBiasSample": dict(list(logit_bias.items())[:12]),
                    "llmRawResponse": raw_llm_text,
                },
            }
        except (urllib_error.URLError, urllib_error.HTTPError, TimeoutError, OSError, ValueError) as exc:
            logger.debug("LLM endpoint %s unavailable (%s); returning top-1 lattice fallback.", url, exc)
            return {
                "transcript": top1_fallback,
                "rawTop1Text": top1_fallback,
                "hypotheses": hypotheses,
                "segments": slots,
                "modelUsed": None,
                "steeringApplied": False,
                "grammarConstrained": False,
                "biasedTokenCount": 0,
                "fallback": "top1_lattice",
                "error": str(exc),
                "latencyMs": int((time.monotonic() - t0) * 1000),
            }


class LipAppletRuntime:
    """Stateful per-user lip-decoding applet runtime with dynamic SSE binding + /v1/process."""

    def __init__(
        self,
        decoder: SteeredLipDecoder | None = None,
        applet_token: str | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        llm_enabled: bool | None = None,
    ) -> None:
        # By default in live runtime (when decoder is not explicitly injected), collect ONNX top-1
        # most-likely sentences directly without triggering the LLM on every utterance.
        env_llm = os.environ.get("LIP_APPLET_LLM_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")
        self.llm_enabled = bool(llm_enabled) if llm_enabled is not None else (decoder is not None or env_llm)
        self.decoder = decoder or SteeredLipDecoder()
        self.applet_token = (
            applet_token if applet_token is not None else os.environ.get("YPIPE_APPLET_TOKEN", "").strip()
        )
        self.host = host
        self.requested_port = int(port)
        self._lock = threading.Lock()
        self._subscribers: dict[str, queue.Queue[dict[str, Any]]] = {}
        self._vocabulary: list[str] = []
        self._committed_lines: deque[str] = deque(maxlen=12)
        self._raw_history: deque[dict[str, Any]] = deque(maxlen=12)
        self._debug_traces: deque[dict[str, Any]] = deque(maxlen=40)
        self._last_llm_decode_t: float = 0.0
        self._last_llm_draft: str = ""
        self._last_llm_meta: dict[str, Any] = {}
        self._latest_event: dict[str, Any] | None = None
        self._bound_stream_url: str | None = None
        self._bound_monitor_id: str | None = None
        self._upstream_stop: threading.Event | None = None
        self._upstream_thread: threading.Thread | None = None
        self._server: ThreadingHTTPServer | None = None
        self._server_thread: threading.Thread | None = None
        self.port: int = 0

    def is_authorized(self, auth_header: str | None, applet_header: str | None, query_token: str | None) -> bool:
        if not self.applet_token:
            return True
        if applet_header and secrets.compare_digest(applet_header.strip(), self.applet_token):
            return True
        if auth_header and auth_header.startswith("Bearer "):
            if secrets.compare_digest(auth_header[7:].strip(), self.applet_token):
                return True
        if query_token and secrets.compare_digest(query_token.strip(), self.applet_token):
            return True
        return False

    def add_vocabulary(self, words: list[str]) -> list[str]:
        with self._lock:
            existing = {w.lower() for w in self._vocabulary}
            for w in words:
                cleaned = str(w or "").strip()
                if cleaned and cleaned.lower() not in existing:
                    self._vocabulary.append(cleaned)
                    existing.add(cleaned.lower())
            return list(self._vocabulary)

    def broadcast_subtitle(self, payload: dict[str, Any]) -> None:
        with self._lock:
            self._latest_event = payload
            queues = list(self._subscribers.values())
        for q in queues:
            try:
                q.put_nowait(payload)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(payload)
                except Exception:
                    pass

    def handle_lip_candidates_event(self, lattice: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            ctx = " ".join(self._committed_lines)
            vocab = list(self._vocabulary)
            last_llm_t = self._last_llm_decode_t
            last_llm_draft = self._last_llm_draft
            last_llm_meta = dict(self._last_llm_meta)

        slots = lattice.get("slots") if isinstance(lattice.get("slots"), list) else []
        hypotheses = lattice.get("hypotheses") if isinstance(lattice.get("hypotheses"), list) else []
        raw_top1 = str(lattice.get("top1Text") or "").strip()
        if not raw_top1 and slots:
            raw_top1 = " ".join(
                str(s["candidates"][0]["word"])
                for s in slots
                if isinstance(s, dict) and s.get("candidates")
            ).strip()

        is_final = bool(lattice.get("isFinal"))
        now_t = time.monotonic()

        # Drop resting-mouth 1-word low-confidence noise ('the', 'you', 'it', '''); never pollute committed history
        if _is_silence_hallucination(slots, hypotheses, raw_top1):
            with self._lock:
                committed_text = " ".join(self._committed_lines)
                raw_history = list(self._raw_history)
            return {
                "event": "subtitle",
                "monitorId": lattice.get("monitorId") or self._bound_monitor_id,
                "trackId": lattice.get("trackId") or "P1",
                "personLabel": lattice.get("personLabel") or lattice.get("trackId") or "P1",
                "utteranceId": lattice.get("utteranceId") or "utt_001",
                "backend": lattice.get("backend") or "mediapipe_viseme_lattice",
                "isFinal": is_final,
                "draftText": "",
                "committedText": committed_text,
                "latestSentence": "",
                "rawTop1Text": "",
                "rawHistory": raw_history,
                "hypotheses": [],
                "slots": [],
                "buffering": True,
                "llmTriggered": False,
            }

        # Collect ONNX's most likely sentence directly when LLM rescoring is disabled (default).
        most_likely = raw_top1
        if hypotheses and isinstance(hypotheses[0], dict) and str(hypotheses[0].get("text") or "").strip():
            most_likely = str(hypotheses[0]["text"]).strip()

        if not self.llm_enabled:
            with self._lock:
                if is_final and most_likely:
                    self._committed_lines.append(most_likely)
                    self._raw_history.append(
                        {
                            "utteranceId": lattice.get("utteranceId") or "utt",
                            "rawText": raw_top1 or most_likely,
                            "llmText": most_likely,
                            "frameCount": lattice.get("frameCount"),
                            "durationSec": lattice.get("durationSec"),
                        }
                    )
                committed_text = " ".join(self._committed_lines)
                raw_history = list(self._raw_history)
            subtitle_event = {
                "event": "subtitle",
                "monitorId": lattice.get("monitorId") or self._bound_monitor_id,
                "trackId": lattice.get("trackId") or "P1",
                "personLabel": lattice.get("personLabel") or lattice.get("trackId") or "P1",
                "utteranceId": lattice.get("utteranceId") or "utt_001",
                "backend": lattice.get("backend") or "mediapipe_viseme_lattice",
                "isFinal": is_final,
                "frameCount": lattice.get("frameCount"),
                "durationSec": lattice.get("durationSec"),
                "draftText": "" if is_final else most_likely,
                "committedText": committed_text,
                "latestSentence": most_likely,
                "rawTop1Text": raw_top1 or most_likely,
                "rawHistory": raw_history,
                "hypotheses": hypotheses,
                "slots": slots,
                "modelUsed": None,
                "rescoringMode": "onnx_top1_direct",
                "steeringApplied": False,
                "grammarConstrained": False,
                "biasedTokenCount": 0,
                "fallback": None,
                "latencyMs": 0,
                "llmTriggered": False,
                "buffering": False,
            }
            self.broadcast_subtitle(subtitle_event)
            return subtitle_event

        # Buffer words before triggering the LLM (when LIP_APPLET_LLM_ENABLED=true):
        # - Always run LLM on isFinal (pause / end of utterance)
        # - During live speech, only run LLM once >= 3 word slots are buffered AND >= 1.2s since last LLM call
        # - Between LLM triggers, stream raw ONNX words immediately with zero LLM lag!
        should_run_llm = is_final or (len(slots) >= 3 and (now_t - last_llm_t) >= 1.2)

        if should_run_llm:
            decoded = self.decoder.decode_lattice(
                lattice=lattice,
                committed_context=ctx,
                extra_vocabulary=vocab,
            )
            transcript = str(decoded.get("transcript") or "").strip()
            llm_meta = {
                "modelUsed": decoded.get("modelUsed"),
                "rescoringMode": decoded.get("rescoringMode"),
                "steeringApplied": decoded.get("steeringApplied", False),
                "grammarConstrained": decoded.get("grammarConstrained", False),
                "biasedTokenCount": decoded.get("biasedTokenCount", 0),
                "fallback": decoded.get("fallback"),
                "latencyMs": decoded.get("latencyMs", 0),
                "llmTriggered": True,
                "buffering": False,
            }
            with self._lock:
                self._last_llm_decode_t = time.monotonic()
                self._last_llm_meta = llm_meta
                if is_final:
                    if transcript:
                        self._committed_lines.append(transcript)
                    self._last_llm_draft = ""
                    if raw_top1:
                        self._raw_history.append(
                            {
                                "utteranceId": lattice.get("utteranceId") or "utt",
                                "rawText": raw_top1,
                                "llmText": transcript,
                                "frameCount": lattice.get("frameCount"),
                                "durationSec": lattice.get("durationSec"),
                            }
                        )
                else:
                    self._last_llm_draft = transcript
                committed_text = " ".join(self._committed_lines)
                raw_history = list(self._raw_history)
                trace_entry = {
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "monitorId": lattice.get("monitorId") or self._bound_monitor_id,
                    "utteranceId": lattice.get("utteranceId") or "utt_001",
                    "isFinal": is_final,
                    "backend": lattice.get("backend"),
                    "frameCount": lattice.get("frameCount"),
                    "durationSec": lattice.get("durationSec"),
                    "rawTop1Text": raw_top1,
                    "hypotheses": hypotheses,
                    "slots": slots,
                    "finalTranscript": transcript,
                    "modelUsed": decoded.get("modelUsed"),
                    "rescoringMode": decoded.get("rescoringMode"),
                    "steeringApplied": decoded.get("steeringApplied", False),
                    "grammarConstrained": decoded.get("grammarConstrained", False),
                    "biasedTokenCount": decoded.get("biasedTokenCount", 0),
                    "fallback": decoded.get("fallback"),
                    "latencyMs": decoded.get("latencyMs", 0),
                    **(decoded.get("_debug") if isinstance(decoded.get("_debug"), dict) else {}),
                }
                self._debug_traces.append(trace_entry)
            _append_debug_trace(trace_entry)
            draft_text = "" if is_final else transcript
        else:
            # Buffering mode: immediately show raw ONNX words while waiting for >= 3 words or utterance pause
            with self._lock:
                committed_text = " ".join(self._committed_lines)
                raw_history = list(self._raw_history)
            draft_text = last_llm_draft
            transcript = last_llm_draft or raw_top1
            llm_meta = {
                **last_llm_meta,
                "llmTriggered": False,
                "buffering": True,
            }

        subtitle_event = {
            "event": "subtitle",
            "monitorId": lattice.get("monitorId") or self._bound_monitor_id,
            "trackId": lattice.get("trackId") or "P1",
            "personLabel": lattice.get("personLabel") or lattice.get("trackId") or "P1",
            "utteranceId": lattice.get("utteranceId") or "utt_001",
            "backend": lattice.get("backend") or "mediapipe_viseme_lattice",
            "isFinal": is_final,
            "frameCount": lattice.get("frameCount"),
            "durationSec": lattice.get("durationSec"),
            "draftText": draft_text,
            "committedText": committed_text,
            "latestSentence": transcript,
            "rawTop1Text": raw_top1,
            "rawHistory": raw_history,
            "hypotheses": hypotheses,
            "slots": slots,
            **llm_meta,
        }
        self.broadcast_subtitle(subtitle_event)
        return subtitle_event

    def bind_upstream_stream(
        self,
        upstream_sse_url: str,
        upstream_token: str | None = None,
        monitor_id: str | None = None,
    ) -> dict[str, Any]:
        """Dynamically binds or re-binds the background SSE subscriber to an upstream monitor."""
        url = (upstream_sse_url or "").strip()
        if not url:
            raise ValueError("upstreamSseUrl is required.")

        with self._lock:
            if self._upstream_stop is not None:
                self._upstream_stop.set()
            stop_evt = threading.Event()
            self._upstream_stop = stop_evt
            self._bound_stream_url = url
            self._bound_monitor_id = monitor_id

        def _reader() -> None:
            opener = urllib_request.build_opener(urllib_request.ProxyHandler({}))
            headers = {"Accept": "text/event-stream"}
            if upstream_token:
                headers["Authorization"] = f"Bearer {upstream_token}"
            while not stop_evt.is_set():
                try:
                    req = urllib_request.Request(url, headers=headers, method="GET")
                    with opener.open(req, timeout=30.0) as resp:
                        current_event = "message"
                        data_lines: list[str] = []
                        for raw_line in resp:
                            if stop_evt.is_set():
                                break
                            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                            if not line:
                                if data_lines:
                                    raw_json = "\n".join(data_lines)
                                    data_lines = []
                                    if current_event in ("lip_candidates", "message"):
                                        try:
                                            parsed = json.loads(raw_json)
                                            if isinstance(parsed, dict) and (
                                                parsed.get("event") == "lip_candidates"
                                                or isinstance(parsed.get("slots"), list)
                                            ):
                                                self.handle_lip_candidates_event(parsed)
                                        except Exception:
                                            pass
                                current_event = "message"
                                continue
                            if line.startswith("event:"):
                                current_event = line[6:].strip()
                            elif line.startswith("data:"):
                                data_lines.append(line[5:].strip())
                except Exception as exc:
                    if not stop_evt.is_set():
                        logger.debug("Upstream SSE reconnecting (%s): %s", url, exc)
                        stop_evt.wait(1.0)

        t = threading.Thread(target=_reader, name="lip-applet-upstream-sse", daemon=True)
        with self._lock:
            self._upstream_thread = t
        t.start()
        return {
            "status": "bound",
            "monitorId": monitor_id,
            "upstreamSseUrl": url,
        }

    def start(self) -> int:
        runtime = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _parsed(self) -> tuple[str, dict[str, list[str]]]:
                u = urllib_parse.urlsplit(self.path)
                return u.path, urllib_parse.parse_qs(u.query)

            def _send_json(self, code: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0:
                    return {}
                raw = self.rfile.read(length)
                parsed = json.loads(raw.decode("utf-8"))
                return parsed if isinstance(parsed, dict) else {}

            def _check_auth(self, query: dict[str, list[str]]) -> bool:
                qtok = query.get("token", [None])[0]
                if not runtime.is_authorized(
                    self.headers.get("Authorization"),
                    self.headers.get("X-YPipe-Applet-Token"),
                    qtok,
                ):
                    self._send_json(401, {"error": "unauthorized"})
                    return False
                return True

            def do_GET(self) -> None:  # noqa: N802
                path, query = self._parsed()
                if path == "/health":
                    trace_path = _resolve_debug_trace_path()
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "applet": "lip-decoder",
                            "boundMonitorId": runtime._bound_monitor_id,
                            "llmBaseUrl": runtime.decoder.default_llm_base_url,
                            "debugTracePath": str(trace_path) if trace_path else None,
                        },
                    )
                    return

                if path == "/debug/trace":
                    with runtime._lock:
                        traces = list(runtime._debug_traces)
                    self._send_json(200, {"count": len(traces), "traces": traces})
                    return

                if not self._check_auth(query):
                    return

                if path == "/events":
                    sub_id = secrets.token_hex(8)
                    q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=64)
                    with runtime._lock:
                        runtime._subscribers[sub_id] = q
                        latest = runtime._latest_event
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache, no-transform")
                    self.send_header("X-Accel-Buffering", "no")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    try:
                        self.wfile.write(b": connected to realtime-vision-lip-applet\n\n")
                        if latest is not None:
                            self.wfile.write(
                                f"event: subtitle\ndata: {json.dumps(latest)}\n\n".encode("utf-8")
                            )
                        self.wfile.flush()
                        while True:
                            try:
                                item = q.get(timeout=15.0)
                                self.wfile.write(
                                    f"event: subtitle\ndata: {json.dumps(item)}\n\n".encode("utf-8")
                                )
                                self.wfile.flush()
                            except queue.Empty:
                                self.wfile.write(b": keepalive\n\n")
                                self.wfile.flush()
                    except Exception:
                        pass
                    finally:
                        with runtime._lock:
                            runtime._subscribers.pop(sub_id, None)
                    return

                self._send_json(404, {"error": "not_found"})

            def do_POST(self) -> None:  # noqa: N802
                path, query = self._parsed()
                if not self._check_auth(query):
                    return
                try:
                    body = self._read_json()
                except Exception as exc:
                    self._send_json(400, {"error": f"invalid_json: {exc}"})
                    return

                if path == "/v1/bind-stream":
                    url = str(body.get("upstreamSseUrl") or "").strip()
                    if not url:
                        self._send_json(400, {"error": "upstreamSseUrl is required"})
                        return
                    res = runtime.bind_upstream_stream(
                        upstream_sse_url=url,
                        upstream_token=body.get("upstreamToken"),
                        monitor_id=body.get("monitorId"),
                    )
                    self._send_json(200, res)
                    return

                if path == "/vocabulary":
                    words = body.get("words") if isinstance(body.get("words"), list) else []
                    updated = runtime.add_vocabulary([str(w) for w in words])
                    self._send_json(200, {"status": "ok", "vocabulary": updated})
                    return

                if path == "/v1/process":
                    raw_input = body.get("input")
                    if isinstance(raw_input, str):
                        try:
                            raw_input = json.loads(raw_input)
                        except Exception:
                            raw_input = {}
                    lattice = raw_input if isinstance(raw_input, dict) else {}
                    params = body.get("params") if isinstance(body.get("params"), dict) else {}
                    extra_vocab = params.get("vocabulary") if isinstance(params.get("vocabulary"), list) else []
                    res = runtime.decoder.decode_lattice(
                        lattice=lattice,
                        domain_context=str(params.get("domainContext") or ""),
                        extra_vocabulary=[str(w) for w in extra_vocab],
                        bias_strength=float(params.get("biasStrength", 2.2)),
                        grammar=params.get("grammar"),
                        model_alias=params.get("modelAlias"),
                        llm_base_url=params.get("llmBaseUrl"),
                        max_tokens=int(params.get("maxTokens", 48)),
                    )
                    self._send_json(200, res)
                    return

                self._send_json(404, {"error": "not_found"})

        server = ThreadingHTTPServer((self.host, self.requested_port), _Handler)
        server.daemon_threads = True
        self._server = server
        self.port = int(server.server_address[1])
        self._server_thread = threading.Thread(
            target=server.serve_forever,
            name="lip-applet-http",
            daemon=True,
        )
        self._server_thread.start()

        initial_upstream = os.environ.get("YPIPE_UPSTREAM_SSE_URL", "").strip()
        if initial_upstream:
            self.bind_upstream_stream(
                initial_upstream,
                upstream_token=os.environ.get("TELEMETRY_STREAM_TOKEN", "").strip() or None,
                monitor_id=os.environ.get("YPIPE_MONITOR_ID", "").strip() or None,
            )

        logger.info("realtime-vision-lip-applet listening on http://%s:%d", self.host, self.port)
        return self.port

    def stop(self) -> None:
        with self._lock:
            if self._upstream_stop is not None:
                self._upstream_stop.set()
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None


def main() -> None:
    port = int(os.environ.get("PORT", "0") or "0")
    host = os.environ.get("APPLET_HOST", "127.0.0.1").strip() or "127.0.0.1"
    runtime = LipAppletRuntime(host=host, port=port)
    runtime.start()
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        runtime.stop()


if __name__ == "__main__":
    main()
