"""
Cloud API Integration (Google Gemini, Anthropic Claude, OpenAI ChatGPT / Custom OpenAI-Compatible)
and Remote API Export Hub (OpenAI-compatible /v1/* helpers + 1-click Cloudflare Quick Tunnel)
for Local MoE Studio. Zero external dependencies beyond Python stdlib + requests.
"""

from __future__ import annotations

import hmac
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple


CLOUD_PREFIX = "cloud:"
CLOUDFLARED_WIN_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
_TRYCLOUDFLARE_RE = re.compile(r"https://[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)*\.trycloudflare\.com", re.IGNORECASE)

CURATED_CLOUD_MODELS: Dict[str, List[Dict[str, Any]]] = {
    "gemini": [
        {"id": "gemini-2.5-flash", "label": "Gemini 2.5 Flash", "vision": True, "desc": "Fast multimodal Google Gemini model"},
        {"id": "gemini-2.5-pro", "label": "Gemini 2.5 Pro", "vision": True, "desc": "Deep reasoning & coding multimodal Gemini"},
        {"id": "gemini-2.0-flash", "label": "Gemini 2.0 Flash", "vision": True, "desc": "Low-latency Gemini 2.0 multimodal"},
    ],
    "claude": [
        {"id": "claude-sonnet-4-20250514", "label": "Claude Sonnet 4", "vision": True, "desc": "Anthropic flagship coding & reasoning"},
        {"id": "claude-3-7-sonnet-latest", "label": "Claude 3.7 Sonnet", "vision": True, "desc": "Balanced intelligence & vision"},
        {"id": "claude-3-5-haiku-latest", "label": "Claude 3.5 Haiku", "vision": True, "desc": "Fastest Anthropic Claude model"},
    ],
    "openai": [
        {"id": "gpt-4o", "label": "ChatGPT (GPT-4o)", "vision": True, "desc": "OpenAI flagship multimodal model"},
        {"id": "gpt-4o-mini", "label": "ChatGPT (GPT-4o mini)", "vision": True, "desc": "Fast, affordable multimodal OpenAI"},
        {"id": "o3-mini", "label": "OpenAI o3-mini", "vision": False, "desc": "STEM & coding reasoning model"},
    ],
}


def is_cloud_target(target: str) -> bool:
    return str(target or "").strip().lower().startswith(CLOUD_PREFIX)


def parse_cloud_target(target: str) -> Tuple[str, str]:
    """Parses 'cloud:<provider>:<model_id>' -> (provider, model_id)."""
    raw = str(target or "").strip()
    if not is_cloud_target(raw):
        raise ValueError(f"Not a cloud model target: {target}")
    rest = raw[len(CLOUD_PREFIX):]
    if ":" not in rest:
        raise ValueError("Expected format 'cloud:<provider>:<model_id>'")
    provider, model_id = rest.split(":", 1)
    return provider.strip().lower(), model_id.strip()


def mask_secret(key: str) -> str:
    s = str(key or "").strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "•" * len(s)
    return f"{s[:5]}••••••{s[-4:]}"


def get_lan_ip() -> str:
    """Detects primary active LAN/Wi-Fi IPv4 address without sending packets."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except Exception:
        pass
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip and not ip.startswith("127."):
            return ip
    except Exception:
        pass
    return "127.0.0.1"


def verify_bearer_token(auth_header: str, expected_key: str) -> bool:
    expected = str(expected_key or "").strip()
    if not expected:
        return False
    hdr = str(auth_header or "").strip()
    if not hdr.lower().startswith("bearer "):
        return False
    provided = hdr[7:].strip()
    if not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def _atomic_save_json(path: Path, payload: Dict[str, Any]):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    raw = json.dumps(payload, indent=2, ensure_ascii=False)
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    if path.exists():
        try:
            shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
        except Exception:
            pass
    os.replace(tmp, path)


class ApiHubStore:
    """Thread-safe local persistence for Cloud API keys and Remote API Export settings."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self.gemini_api_key: str = ""
        self.anthropic_api_key: str = ""
        self.openai_api_key: str = ""
        self.openai_base_url: str = "https://api.openai.com/v1"
        self.gemini_custom_model: str = ""
        self.claude_custom_model: str = ""
        self.openai_custom_model: str = ""
        self.discovered_openai_models: List[str] = []
        self.export_enabled: bool = False
        self.export_lan_enabled: bool = False
        self.export_api_key: str = f"sk-moe-{secrets.token_hex(16)}"
        self._load()

    def _load(self):
        candidates = [self.path, self.path.with_suffix(self.path.suffix + ".bak")]
        for cand in candidates:
            if not cand.exists():
                continue
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    continue
                self.gemini_api_key = str(data.get("gemini_api_key") or "").strip()
                self.anthropic_api_key = str(data.get("anthropic_api_key") or "").strip()
                self.openai_api_key = str(data.get("openai_api_key") or "").strip()
                raw_base = str(data.get("openai_base_url") or "https://api.openai.com/v1").strip().rstrip("/")
                self.openai_base_url = raw_base or "https://api.openai.com/v1"
                self.gemini_custom_model = str(data.get("gemini_custom_model") or "").strip()
                self.claude_custom_model = str(data.get("claude_custom_model") or "").strip()
                self.openai_custom_model = str(data.get("openai_custom_model") or "").strip()
                disc = data.get("discovered_openai_models")
                if isinstance(disc, list):
                    self.discovered_openai_models = [str(x).strip() for x in disc if str(x).strip()][:25]
                self.export_enabled = bool(data.get("export_enabled", False))
                self.export_lan_enabled = bool(data.get("export_lan_enabled", False))
                saved_exp = str(data.get("export_api_key") or "").strip()
                if len(saved_exp) >= 16:
                    self.export_api_key = saved_exp
                return
            except Exception:
                continue
        self.save()

    def save(self):
        with self._lock:
            payload = {
                "schema_version": 1,
                "gemini_api_key": self.gemini_api_key,
                "anthropic_api_key": self.anthropic_api_key,
                "openai_api_key": self.openai_api_key,
                "openai_base_url": self.openai_base_url,
                "gemini_custom_model": self.gemini_custom_model,
                "claude_custom_model": self.claude_custom_model,
                "openai_custom_model": self.openai_custom_model,
                "discovered_openai_models": self.discovered_openai_models,
                "export_enabled": self.export_enabled,
                "export_lan_enabled": self.export_lan_enabled,
                "export_api_key": self.export_api_key,
            }
            try:
                _atomic_save_json(self.path, payload)
            except Exception:
                pass

    def update(self, body: Dict[str, Any]):
        with self._lock:
            if "gemini_api_key" in body:
                val = str(body.get("gemini_api_key") or "").strip()
                if "•" not in val:
                    self.gemini_api_key = val
            if "anthropic_api_key" in body:
                val = str(body.get("anthropic_api_key") or "").strip()
                if "•" not in val:
                    self.anthropic_api_key = val
            if "openai_api_key" in body:
                val = str(body.get("openai_api_key") or "").strip()
                if "•" not in val:
                    self.openai_api_key = val
            if "openai_base_url" in body:
                raw_b = str(body.get("openai_base_url") or "").strip().rstrip("/")
                self.openai_base_url = raw_b or "https://api.openai.com/v1"
            if "gemini_custom_model" in body:
                self.gemini_custom_model = str(body.get("gemini_custom_model") or "").strip()
            if "claude_custom_model" in body:
                self.claude_custom_model = str(body.get("claude_custom_model") or "").strip()
            if "openai_custom_model" in body:
                self.openai_custom_model = str(body.get("openai_custom_model") or "").strip()
            if "export_enabled" in body:
                self.export_enabled = bool(body.get("export_enabled"))
            if "export_lan_enabled" in body:
                self.export_lan_enabled = bool(body.get("export_lan_enabled"))
        self.save()

    def regenerate_export_key(self) -> str:
        with self._lock:
            self.export_api_key = f"sk-moe-{secrets.token_hex(16)}"
        self.save()
        return self.export_api_key

    def get_provider_key(self, provider: str) -> str:
        p = provider.lower()
        if p == "gemini":
            return self.gemini_api_key
        if p == "claude":
            return self.anthropic_api_key
        if p == "openai":
            return self.openai_api_key
        return ""

    def list_configured_cloud_models(self, active_target: Optional[str] = None) -> List[Dict[str, Any]]:
        """Returns virtual model entries for `/api/models` when provider keys are configured."""
        out: List[Dict[str, Any]] = []
        is_custom_endpoint = self.openai_base_url.lower() != "https://api.openai.com/v1"

        def _push(provider: str, model_id: str, label: str, vision: bool, desc: str):
            full_target = f"{CLOUD_PREFIX}{provider}:{model_id}"
            out.append({
                "filename": f"{label} ({model_id})" if label and label != model_id else model_id,
                "model_id": model_id,
                "provider": provider,
                "path": full_target,
                "size_gb": "Cloud",
                "active": (active_target == full_target),
                "backend": "cloud",
                "arch": provider,
                "vision": vision,
                "is_mmproj": False,
                "mmproj_name": None,
                "is_split": False,
                "split_part": None,
                "split_total": None,
                "supported": True,
                "unsupported_reason": None,
                "desc": desc,
            })

        if self.gemini_api_key:
            seen_g = set()
            if self.gemini_custom_model:
                _push("gemini", self.gemini_custom_model, "Gemini", True, "Custom Google Gemini API model")
                seen_g.add(self.gemini_custom_model)
            for m in CURATED_CLOUD_MODELS["gemini"]:
                if m["id"] not in seen_g:
                    _push("gemini", m["id"], m["label"], m["vision"], m["desc"])

        if self.anthropic_api_key:
            seen_c = set()
            if self.claude_custom_model:
                _push("claude", self.claude_custom_model, "Claude", True, "Custom Anthropic Claude API model")
                seen_c.add(self.claude_custom_model)
            for m in CURATED_CLOUD_MODELS["claude"]:
                if m["id"] not in seen_c:
                    _push("claude", m["id"], m["label"], m["vision"], m["desc"])

        if self.openai_api_key:
            seen_o = set()
            tag_label = "Remote API" if is_custom_endpoint else "OpenAI"
            if self.openai_custom_model:
                _push("openai", self.openai_custom_model, tag_label, True, f"Custom model via {self.openai_base_url}")
                seen_o.add(self.openai_custom_model)
            if is_custom_endpoint and self.discovered_openai_models:
                for dm in self.discovered_openai_models:
                    if dm not in seen_o:
                        _push("openai", dm, "Remote Studio", True, f"Remote model via {self.openai_base_url}")
                        seen_o.add(dm)
            if not is_custom_endpoint or not seen_o:
                for m in CURATED_CLOUD_MODELS["openai"]:
                    if m["id"] not in seen_o:
                        _push("openai", m["id"], m["label"], m["vision"], m["desc"])
        return out


class PublicTunnelManager:
    """Manages a zero-account Cloudflare Quick Tunnel (cloudflared.exe) for HTTPS Anywhere API Export."""

    def __init__(self, bin_dir: Path):
        self.bin_dir = Path(bin_dir) / "cloudflared"
        self.exe_path = self.bin_dir / "cloudflared.exe"
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self.status: str = "stopped"  # "stopped" | "downloading_binary" | "starting" | "online" | "error"
        self.public_url: Optional[str] = None
        self.error: Optional[str] = None
        self.download_pct: float = 0.0
        self._logs: List[str] = []

    def _find_exe(self) -> Optional[str]:
        if self.exe_path.exists() and self.exe_path.stat().st_size > 1_000_000:
            return str(self.exe_path)
        sys_cf = shutil.which("cloudflared")
        return sys_cf

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            if self._proc is not None and self._proc.poll() is not None and self.status in ("online", "starting"):
                self.status = "stopped"
                self.public_url = None
            return {
                "status": self.status,
                "public_url": self.public_url,
                "public_v1_url": f"{self.public_url}/v1" if self.public_url else None,
                "error": self.error,
                "download_pct": self.download_pct,
                "binary_installed": bool(self._find_exe()),
            }

    def start(self, local_port: int) -> Tuple[bool, str]:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None and self.status in ("starting", "online"):
                return True, self.public_url or "Tunnel is starting..."
            if self.status == "downloading_binary":
                return True, "Downloading cloudflared tunnel helper..."
            self.status = "starting"
            self.public_url = None
            self.error = None
            self.download_pct = 0.0
            self._logs = []

        t = threading.Thread(target=self._start_worker, args=(local_port,), daemon=True, name="cloudflared-tunnel")
        t.start()
        return True, "Starting public HTTPS tunnel..."

    def _start_worker(self, local_port: int):
        exe = self._find_exe()
        if not exe:
            try:
                import requests
                with self._lock:
                    self.status = "downloading_binary"
                self.bin_dir.mkdir(parents=True, exist_ok=True)
                tmp = self.exe_path.with_suffix(".exe.part")
                with requests.get(CLOUDFLARED_WIN_URL, stream=True, allow_redirects=True, timeout=(15, 60)) as r:
                    r.raise_for_status()
                    total = int(r.headers.get("Content-Length") or 0)
                    done = 0
                    with open(tmp, "wb") as f:
                        for chunk in r.iter_content(chunk_size=262144):
                            if not chunk:
                                continue
                            f.write(chunk)
                            done += len(chunk)
                            if total > 0:
                                with self._lock:
                                    self.download_pct = round(min(99.9, done / total * 100.0), 1)
                if tmp.exists():
                    os.replace(tmp, self.exe_path)
                exe = str(self.exe_path)
            except Exception as exc:
                with self._lock:
                    self.status = "error"
                    self.error = f"Failed to download cloudflared helper: {exc}"
                return

        with self._lock:
            self.status = "starting"
            self.download_pct = 100.0

        cmd = [
            exe,
            "tunnel",
            "--url", f"http://127.0.0.1:{local_port}",
            "--no-autoupdate",
        ]
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=creation_flags,
            )
        except Exception as exc:
            with self._lock:
                self.status = "error"
                self.error = f"Could not launch cloudflared: {exc}"
            return

        with self._lock:
            self._proc = proc

        assert proc.stdout is not None
        for raw_ln in proc.stdout:
            ln = raw_ln.strip()
            if not ln:
                continue
            with self._lock:
                self._logs.append(ln)
                if len(self._logs) > 40:
                    self._logs.pop(0)
            m = _TRYCLOUDFLARE_RE.search(ln)
            if m:
                url_found = m.group(0).rstrip("/")
                if "api.trycloudflare.com" not in url_found.lower():
                    with self._lock:
                        self.public_url = url_found
                        self.status = "online"
                        self.error = None
                    print(f"[Tunnel] Public HTTPS API Export active: {url_found}/v1")

        # Process exited
        with self._lock:
            if self._proc is proc:
                self._proc = None
                if self.status != "stopped":
                    tail = " | ".join(self._logs[-3:])
                    self.status = "error" if not self.public_url else "stopped"
                    if self.status == "error":
                        self.error = f"Tunnel exited early ({proc.returncode}). {tail}".strip()
                    self.public_url = None

    def stop(self):
        with self._lock:
            proc = self._proc
            self._proc = None
            self.status = "stopped"
            self.public_url = None
            self.error = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass


def _extract_http_error(exc: urllib.error.HTTPError) -> str:
    try:
        raw = exc.read().decode("utf-8", errors="replace")
        obj = json.loads(raw)
        if isinstance(obj, dict):
            err = obj.get("error")
            if isinstance(err, dict) and err.get("message"):
                return f"HTTP {exc.code}: {err['message']}"
            if isinstance(err, str):
                return f"HTTP {exc.code}: {err}"
        return f"HTTP {exc.code}: {raw[:240]}"
    except Exception:
        return f"HTTP {exc.code}: {exc.reason}"


def test_cloud_provider(
    provider: str,
    api_key: str,
    base_url: str = "https://api.openai.com/v1",
    model_id: str = "",
) -> Tuple[bool, str, List[str]]:
    """Verifies a Cloud API key (or remote OpenAI-compatible server) in ~1-2s."""
    p = provider.strip().lower()
    key = api_key.strip()
    if not key:
        return False, f"Please enter an API key for {provider.title()} first.", []

    try:
        if p == "gemini":
            req = urllib.request.Request(
                "https://generativelanguage.googleapis.com/v1beta/models?pageSize=15",
                headers={"x-goog-api-key": key, "User-Agent": "LocalMoEStudio/1.0"},
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            names = [
                str(m.get("name") or "").replace("models/", "")
                for m in (data.get("models") or [])
                if "generateContent" in (m.get("supportedGenerationMethods") or [])
            ]
            return True, f"Google Gemini connected! ({len(names)} models accessible)", names[:15]

        if p == "claude":
            test_model = model_id.strip() or "claude-3-5-haiku-latest"
            payload = {
                "model": test_model,
                "max_tokens": 4,
                "messages": [{"role": "user", "content": "Hi"}],
            }
            req = urllib.request.Request(
                "https://api.anthropic.com/v1/messages",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": key,
                    "anthropic-version": "2023-06-01",
                    "User-Agent": "LocalMoEStudio/1.0",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=12) as resp:
                _ = resp.read()
            return True, f"Anthropic Claude connected! (verified with {test_model})", []

        if p == "openai":
            b_url = (base_url.strip().rstrip("/") or "https://api.openai.com/v1")
            req = urllib.request.Request(
                f"{b_url}/models",
                headers={
                    "Authorization": f"Bearer {key}",
                    "User-Agent": "LocalMoEStudio/1.0",
                },
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            models = [str(m.get("id") or "").strip() for m in (data.get("data") or []) if m.get("id")]
            host_lbl = "OpenAI" if "api.openai.com" in b_url.lower() else b_url
            return True, f"Connected to {host_lbl}! ({len(models)} models available)", models[:25]

        return False, f"Unknown provider: {provider}", []
    except urllib.error.HTTPError as he:
        return False, _extract_http_error(he), []
    except Exception as exc:
        return False, f"Connection failed: {exc}", []


def stream_cloud_chat(
    provider: str,
    model_id: str,
    api_key: str,
    base_url: str,
    system_prompt: str,
    history_messages: List[Dict[str, str]],
    user_prompt: str,
    images: List[Tuple[str, str]],  # list of (mime_type, base64_raw)
    max_tokens: int,
    temperature: float,
    top_p: float,
    stop_event: threading.Event,
) -> Generator[Tuple[str, Optional[Dict[str, int]]], None, None]:
    """Streams `(delta_text, usage_or_none)` from Gemini, Claude, or OpenAI / OpenAI-compatible APIs."""
    p = provider.strip().lower()
    if not api_key:
        raise RuntimeError(f"No API key configured for {provider.title()}. Open Settings -> API & Remote Hub.")

    if p == "gemini":
        contents: List[Dict[str, Any]] = []
        for msg in history_messages[-12:]:
            role = "model" if msg.get("role") == "assistant" else "user"
            txt = str(msg.get("content") or "").strip()
            if txt:
                contents.append({"role": role, "parts": [{"text": txt}]})
        user_parts: List[Dict[str, Any]] = []
        for mime, b64 in images:
            user_parts.append({"inline_data": {"mime_type": mime, "data": b64}})
        user_parts.append({"text": user_prompt})
        contents.append({"role": "user", "parts": user_parts})

        payload: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": float(temperature),
                "topP": float(top_p),
                "maxOutputTokens": int(max_tokens),
            },
        }
        if system_prompt.strip():
            payload["system_instruction"] = {"parts": [{"text": system_prompt}]}

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:streamGenerateContent?alt=sse"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
                "User-Agent": "LocalMoEStudio/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                for raw_line in resp:
                    if stop_event.is_set():
                        break
                    ln = raw_line.decode("utf-8", errors="replace").strip()
                    if not ln.startswith("data:"):
                        continue
                    data_str = ln[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    try:
                        chunk = json.loads(data_str)
                    except Exception:
                        continue
                    usage = None
                    um = chunk.get("usageMetadata")
                    if isinstance(um, dict):
                        usage = {
                            "prompt_tokens": int(um.get("promptTokenCount") or 0),
                            "completion_tokens": int(um.get("candidatesTokenCount") or 0),
                        }
                    cands = chunk.get("candidates") or []
                    if cands:
                        parts = ((cands[0].get("content") or {}).get("parts")) or []
                        delta = "".join(str(pt.get("text") or "") for pt in parts if not pt.get("thought"))
                        if delta or usage:
                            yield delta, usage
        except urllib.error.HTTPError as he:
            raise RuntimeError(_extract_http_error(he)) from he
        return

    if p == "claude":
        messages: List[Dict[str, Any]] = []
        for msg in history_messages[-12:]:
            role = "assistant" if msg.get("role") == "assistant" else "user"
            txt = str(msg.get("content") or "").strip()
            if txt:
                messages.append({"role": role, "content": txt})
        if images:
            c_blocks: List[Dict[str, Any]] = []
            for mime, b64 in images:
                c_blocks.append({
                    "type": "image",
                    "source": {"type": "base64", "media_type": mime, "data": b64},
                })
            c_blocks.append({"type": "text", "text": user_prompt})
            messages.append({"role": "user", "content": c_blocks})
        else:
            messages.append({"role": "user", "content": user_prompt})

        payload = {
            "model": model_id,
            "max_tokens": int(max_tokens),
            "temperature": min(1.0, float(temperature)),
            "stream": True,
            "messages": messages,
        }
        if system_prompt.strip():
            payload["system"] = system_prompt

        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "User-Agent": "LocalMoEStudio/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                for raw_line in resp:
                    if stop_event.is_set():
                        break
                    ln = raw_line.decode("utf-8", errors="replace").strip()
                    if not ln.startswith("data:"):
                        continue
                    data_str = ln[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    try:
                        evt = json.loads(data_str)
                    except Exception:
                        continue
                    etype = evt.get("type")
                    if etype == "content_block_delta":
                        delta_obj = evt.get("delta") or {}
                        if delta_obj.get("type") == "text_delta":
                            txt = str(delta_obj.get("text") or "")
                            if txt:
                                yield txt, None
                    elif etype == "message_start":
                        u = (evt.get("message") or {}).get("usage") or {}
                        if u.get("input_tokens"):
                            yield "", {"prompt_tokens": int(u["input_tokens"]), "completion_tokens": 0}
                    elif etype == "message_delta":
                        u = evt.get("usage") or {}
                        if u.get("output_tokens"):
                            yield "", {"prompt_tokens": 0, "completion_tokens": int(u["output_tokens"])}
                    elif etype == "error":
                        err = evt.get("error") or {}
                        raise RuntimeError(f"Claude API error: {err.get('message') or evt}")
        except urllib.error.HTTPError as he:
            raise RuntimeError(_extract_http_error(he)) from he
        return

    if p == "openai":
        b_url = (base_url.strip().rstrip("/") or "https://api.openai.com/v1")
        messages = []
        is_reasoning = model_id.lower().startswith(("o1", "o3", "o4"))
        if system_prompt.strip():
            messages.append({"role": "developer" if is_reasoning else "system", "content": system_prompt})
        for msg in history_messages[-12:]:
            role = "assistant" if msg.get("role") == "assistant" else "user"
            txt = str(msg.get("content") or "").strip()
            if txt:
                messages.append({"role": role, "content": txt})
        if images:
            parts = [{"type": "text", "text": user_prompt}]
            for mime, b64 in images:
                parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
            messages.append({"role": "user", "content": parts})
        else:
            messages.append({"role": "user", "content": user_prompt})

        payload = {
            "model": model_id,
            "messages": messages,
            "stream": True,
        }
        if is_reasoning:
            payload["max_completion_tokens"] = int(max_tokens)
        else:
            payload["max_tokens"] = int(max_tokens)
            payload["temperature"] = float(temperature)
            payload["top_p"] = float(top_p)

        req = urllib.request.Request(
            f"{b_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "LocalMoEStudio/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                for raw_line in resp:
                    if stop_event.is_set():
                        break
                    ln = raw_line.decode("utf-8", errors="replace").strip()
                    if not ln.startswith("data:"):
                        continue
                    data_str = ln[5:].strip()
                    if not data_str:
                        continue
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except Exception:
                        continue
                    usage = None
                    if isinstance(chunk.get("usage"), dict):
                        u = chunk["usage"]
                        usage = {
                            "prompt_tokens": int(u.get("prompt_tokens") or 0),
                            "completion_tokens": int(u.get("completion_tokens") or 0),
                        }
                    choices = chunk.get("choices") or []
                    delta = ""
                    if choices:
                        delta = str(((choices[0].get("delta") or {}).get("content")) or "")
                    if delta or usage:
                        yield delta, usage
        except urllib.error.HTTPError as he:
            raise RuntimeError(_extract_http_error(he)) from he
        return

    raise ValueError(f"Unsupported cloud provider '{provider}'")


def parse_openai_incoming_messages(
    messages: List[Any],
    default_system: str = "You are a helpful AI assistant.",
) -> Tuple[str, List[Dict[str, str]], str, List[Tuple[str, str]]]:
    """Parses incoming OpenAI `/v1/chat/completions` messages into
    `(system_prompt, prior_turns, latest_user_prompt, base64_images)`."""
    sys_parts: List[str] = []
    turns: List[Dict[str, str]] = []
    images: List[Tuple[str, str]] = []

    for m in (messages or []):
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user").strip().lower()
        content = m.get("content")
        text_chunks: List[str] = []
        if isinstance(content, str):
            text_chunks.append(content)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = str(part.get("type") or "").lower()
                if ptype == "text":
                    text_chunks.append(str(part.get("text") or ""))
                elif ptype == "image_url":
                    iurl = part.get("image_url")
                    raw_u = iurl.get("url") if isinstance(iurl, dict) else str(iurl or "")
                    raw_u = str(raw_u or "").strip()
                    if raw_u.startswith("data:image/") and ";base64," in raw_u:
                        hdr, b64 = raw_u.split(";base64,", 1)
                        mime = hdr[5:] or "image/png"
                        images.append((mime, "".join(b64.split())))
        joined = "\n".join(t for t in text_chunks if t).strip()
        if role in ("system", "developer"):
            if joined:
                sys_parts.append(joined)
        elif role in ("user", "assistant"):
            turns.append({"role": role, "content": joined})

    system_prompt = "\n\n".join(sys_parts).strip() or default_system
    if not turns:
        return system_prompt, [], "Hello", images

    if turns[-1]["role"] == "user":
        latest_user = turns[-1]["content"] or ("Describe this image." if images else "Hello")
        prior = turns[:-1]
    else:
        latest_user = "Continue."
        prior = turns
    return system_prompt, prior, latest_user, images
