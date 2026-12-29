"""
Desktop App Launcher for Local MoE Studio (Qwen3-30B-A3B 3-Tier Engine).
Starts the local HTTP/SSE server and opens a standalone frameless browser-app window
(Microsoft Edge / Google Chrome `--app` mode) that cleanly shuts down the engine
when the window is closed.
"""

import argparse
import base64
import ipaddress
import json
import mimetypes
import os
import queue
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import uuid
import webbrowser
import zlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, quote, unquote, urlparse

import torch

from engine.api_hub import (
    CLOUD_PREFIX,
    ApiHubStore,
    PublicTunnelManager,
    get_lan_ip,
    is_cloud_target,
    mask_secret,
    parse_cloud_target,
    parse_openai_incoming_messages,
    stream_cloud_chat,
    test_cloud_provider,
    verify_bearer_token,
)
from engine.cpu_planner import CPUExpertPlanner, get_gpu_vram_gb, get_system_memory_gb
from engine.memory_store import LongTermMemory
from engine.qwen3moe_tiered import Qwen3KVCache, Qwen3MoeTieredModel
from engine.shared_utils import StreamingTextDecoder


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_30B_DIR = ROOT_DIR / "models_gguf"
UI_DIR = ROOT_DIR / "ui"
UI_INDEX_PATH = UI_DIR / "index.html"
ATTACHMENTS_DIR = ROOT_DIR / "attachments"
CHAT_HISTORY_PATH = ROOT_DIR / "chat_history.json"
UI_PREFS_PATH = ROOT_DIR / "ui_prefs.json"
API_KEYS_PATH = ROOT_DIR / "api_keys.json"
MAX_CONTEXT_TOKENS = 3500
MAX_ATTACHMENT_BYTES = 10 * 1024 * 1024  # 10 MB

ALLOWED_ATTACHMENT_EXTS = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}

STATIC_MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".webm": "video/webm",
    ".mp4": "video/mp4",
    ".avi": "video/x-msvideo",
}

# Override Windows registry MIME types so ES modules are never served as text/plain.
for _mime_ext, _mime_type in (
    (".js", "text/javascript"),
    (".mjs", "text/javascript"),
    (".css", "text/css"),
    (".json", "application/json"),
    (".svg", "image/svg+xml"),
    (".webm", "video/webm"),
    (".mp4", "video/mp4"),
):
    mimetypes.add_type(_mime_type, _mime_ext)

DOWNLOAD_STATES = (
    "idle",
    "queued",
    "downloading",
    "pausing",
    "paused",
    "verifying",
    "ready",
    "error",
    "deleting",
)

ALLOWED_HOSTS = {"127.0.0.1", "localhost", "::1"}
CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "media-src 'self' data: blob:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'"
)


def _atomic_write_json(path: Path, payload: Any, keep_bak: bool = True):
    """Writes JSON atomically via temp file + os.replace, with optional .bak copy."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    raw = json.dumps(payload, indent=2, ensure_ascii=False)
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    if keep_bak and path.exists():
        try:
            bak_path = path.with_suffix(path.suffix + ".bak")
            shutil.copy2(path, bak_path)
        except Exception:
            pass
    os.replace(tmp_path, path)


def _get_free_disk_gb(path: Path = DEFAULT_30B_DIR) -> float:
    try:
        path.mkdir(parents=True, exist_ok=True)
        return round(shutil.disk_usage(path).free / (1024 ** 3), 2)
    except Exception:
        return 0.0


def _validate_custom_download_url(url: str) -> Tuple[bool, str]:
    """Enforces https:// and blocks loopback/private IP SSRF targets on custom URLs."""
    u = (url or "").strip()
    try:
        parsed = urlparse(u)
    except Exception:
        return False, "Invalid URL format."
    if parsed.scheme != "https":
        return False, "Custom model URLs must use https:// for security."
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False, "URL is missing a hostname."
    if host in ("localhost", "127.0.0.1", "::1") or host.endswith(".local"):
        return False, "Local/private network URLs are not allowed."
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False, "Private or loopback IP URLs are not allowed."
    except ValueError:
        pass
    return True, ""


def _resolve_safe_child(base_dir: Path, raw_rel: str, allow_subdirs: bool = False) -> Tuple[Optional[Path], int]:
    """Strictly resolves a relative path inside base_dir, rejecting traversal and encoded tricks."""
    if not raw_rel or "\x00" in raw_rel:
        return None, HTTPStatus.FORBIDDEN
    decoded_once = unquote(raw_rel)
    decoded_twice = unquote(decoded_once)
    for candidate_str in (raw_rel, decoded_once, decoded_twice):
        if not candidate_str or "\x00" in candidate_str:
            return None, HTTPStatus.FORBIDDEN
        if "\\" in candidate_str or ":" in candidate_str or candidate_str.startswith("/"):
            return None, HTTPStatus.FORBIDDEN
        parts = candidate_str.split("/")
        if any(part in ("..", ".") for part in parts):
            return None, HTTPStatus.FORBIDDEN
        if not allow_subdirs and (len(parts) != 1 or Path(candidate_str).name != candidate_str):
            return None, HTTPStatus.FORBIDDEN

    base_resolved = base_dir.resolve()
    target = (base_resolved / decoded_once).resolve()
    if allow_subdirs:
        if target == base_resolved or base_resolved not in target.parents:
            return None, HTTPStatus.FORBIDDEN
    else:
        if target.parent != base_resolved:
            return None, HTTPStatus.FORBIDDEN
    if not target.exists() or not target.is_file():
        return None, HTTPStatus.NOT_FOUND
    return target, HTTPStatus.OK


def _friendly_runtime_error(exc: Exception) -> str:
    msg = str(exc)
    low = msg.lower()
    if "out of memory" in low or "cuda error: out of memory" in low:
        return "GPU ran out of memory. Try switching to Low Memory optimization or closing other GPU apps."
    if "illegal memory access" in low:
        return "GPU memory fault occurred during inference. Restart the app and try Low Memory mode."
    return f"{type(exc).__name__}: {msg}"


class ChatHistoryStore:
    """Thread-safe persistent storage for recent conversations (`chat_history.json`)."""

    def __init__(self, path: Path = CHAT_HISTORY_PATH):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.chats: List[Dict[str, Any]] = []
        self._load()

    def _load(self):
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                self.chats = data
            elif isinstance(data, dict) and isinstance(data.get("chats"), list):
                self.chats = data["chats"]
        except Exception:
            self.chats = []

    def _save(self):
        try:
            # Keep newest 50 chats bounded cleanly on disk with atomic write + .bak
            payload = {"schema_version": 1, "chats": self.chats[:50]}
            _atomic_write_json(self.path, payload, keep_bak=True)
        except Exception:
            pass

    @staticmethod
    def _make_title(text: str) -> str:
        clean = " ".join((text or "").strip().split())
        if not clean:
            return "New Chat"
        return (clean[:46] + "...") if len(clean) > 46 else clean

    def list_chats(self) -> List[Dict[str, Any]]:
        with self.lock:
            ordered = sorted(self.chats, key=lambda c: c.get("updated_at", ""), reverse=True)
            out = []
            for c in ordered:
                msgs = c.get("messages", [])
                preview = ""
                for m in reversed(msgs):
                    if m.get("text"):
                        preview = " ".join(str(m["text"]).split())[:72]
                        break
                out.append({
                    "id": c["id"],
                    "title": c.get("title", "New Chat"),
                    "created_at": c.get("created_at", ""),
                    "updated_at": c.get("updated_at", ""),
                    "message_count": len(msgs),
                    "preview": preview,
                })
            return out

    def get_chat(self, chat_id: str) -> Optional[Dict[str, Any]]:
        with self.lock:
            for c in self.chats:
                if c.get("id") == chat_id:
                    return json.loads(json.dumps(c))
        return None

    def append_turn(
        self,
        chat_id: Optional[str],
        user_display: str,
        user_prompt: str,
        assistant_reply: str,
        attachments_meta: Optional[List[Dict[str, Any]]] = None,
        plan_info: Optional[Dict[str, Any]] = None,
        telemetry: Optional[Dict[str, Any]] = None,
        memory_saved: Optional[List[str]] = None,
        stopped: bool = False,
    ) -> Dict[str, Any]:
        now_iso = time.strftime("%Y-%m-%d %H:%M:%S")
        with self.lock:
            target = None
            if chat_id:
                for c in self.chats:
                    if c.get("id") == chat_id:
                        target = c
                        break
            if target is None:
                new_id = uuid.uuid4().hex[:12]
                title_src = user_display.strip() or (
                    f"Attached: {attachments_meta[0].get('name', 'File')}" if attachments_meta else user_prompt
                )
                target = {
                    "id": new_id,
                    "title": self._make_title(title_src),
                    "created_at": now_iso,
                    "updated_at": now_iso,
                    "messages": [],
                }
                self.chats.insert(0, target)

            clean_atts: List[Any] = []
            for att in (attachments_meta or []):
                if isinstance(att, dict):
                    item = dict(att)
                    if (
                        (item.get("attachment_id") or item.get("url"))
                        and isinstance(item.get("dataUrl"), str)
                        and len(item["dataUrl"]) > 1024
                    ):
                        item.pop("dataUrl", None)
                    clean_atts.append(item)
                else:
                    clean_atts.append(att)

            target["messages"].append({
                "role": "user",
                "text": user_display,
                "prompt": user_prompt[:4000],
                "attachments": clean_atts,
                "ts": now_iso,
            })
            target["messages"].append({
                "role": "assistant",
                "text": assistant_reply,
                "plan": plan_info,
                "telemetry": telemetry,
                "memory_saved": memory_saved or [],
                "stopped": stopped,
                "ts": now_iso,
            })
            target["updated_at"] = now_iso
            # Move updated chat to front
            self.chats = [target] + [c for c in self.chats if c.get("id") != target["id"]]
            self._save()
            return {"id": target["id"], "title": target["title"]}

    def delete_chat(self, chat_id: str) -> bool:
        with self.lock:
            before = len(self.chats)
            self.chats = [c for c in self.chats if c.get("id") != chat_id]
            removed = len(self.chats) < before
            if removed:
                self._save()
            return removed

    def rename_chat(self, chat_id: str, new_title: str) -> Optional[Dict[str, Any]]:
        clean = " ".join(str(new_title or "").strip().split())[:120].strip()
        if not clean:
            raise ValueError("Title cannot be empty")
        with self.lock:
            for c in self.chats:
                if c.get("id") == chat_id:
                    c["title"] = clean
                    self._save()
                    return json.loads(json.dumps(c))
        return None

MODEL_CATALOG = [
    {
        "id": "Q2_K",
        "name": "Qwen3-30B-A3B-Instruct-2507 (Q2_K)",
        "filename": "Qwen3-30B-A3B-Instruct-2507-Q2_K.gguf",
        "url": "https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF/resolve/main/Qwen3-30B-A3B-Instruct-2507-Q2_K.gguf",
        "size_hint": "10.5 GB",
        "size_gb": 10.5,
        "laptop_tier": "4 GB VRAM + 16 GB RAM",
        "supports_vision": False,
        "desc": "Fastest & smallest; ideal for 4-8 GB VRAM + 16 GB RAM laptops",
    },
    {
        "id": "Q3_K_M",
        "name": "Qwen3-30B-A3B-Instruct-2507 (Q3_K_M)",
        "filename": "Qwen3-30B-A3B-Instruct-2507-Q3_K_M.gguf",
        "url": "https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF/resolve/main/Qwen3-30B-A3B-Instruct-2507-Q3_K_M.gguf",
        "size_hint": "13.9 GB",
        "size_gb": 13.9,
        "laptop_tier": "6-8 GB VRAM + 16-24 GB RAM",
        "supports_vision": False,
        "desc": "Balanced quality & speed",
    },
    {
        "id": "Q4_K_M",
        "name": "Qwen3-30B-A3B-Instruct-2507 (Q4_K_M)",
        "filename": "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf",
        "url": "https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF/resolve/main/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf",
        "size_hint": "17.3 GB",
        "size_gb": 17.3,
        "laptop_tier": "8+ GB VRAM + 24-32 GB RAM",
        "supports_vision": False,
        "desc": "Highest accuracy; best with 24+ GB RAM",
    },
]

OPT_PRESETS = {
    "balanced": {"vram_headroom_gb": 0.65, "ram_headroom_gb": 1.00},
    "max_speed": {"vram_headroom_gb": 0.40, "ram_headroom_gb": 0.65},
    "low_memory": {"vram_headroom_gb": 1.15, "ram_headroom_gb": 2.00},
}


IMAGE_MODELS_DIR = ROOT_DIR / "models_image"
DOWNLOAD_QUEUE_PATH = ROOT_DIR / "download_queue.json"
SD_CPP_BIN_DIR = ROOT_DIR / "bin" / "sd_cpp"
_IMAGE_CMD_RE = re.compile(r"^/(?:image|imagine|img)(?:\s+([\s\S]*))?$", re.IGNORECASE)
_VIDEO_CMD_RE = re.compile(r"^/(?:video|vid|animate)(?:\s+([\s\S]*))?$", re.IGNORECASE)

IMAGE_MODEL_CATALOG = [
    {
        "id": "FLUX1_SCHNELL_Q2_K",
        "name": "FLUX.1-schnell (Q2_K · Next-Gen 4-Step · 4 GB VRAM Pack)",
        "filename": "flux1-schnell-q2_k.gguf",
        "url": "https://huggingface.co/leejet/FLUX.1-schnell-gguf/resolve/main/flux1-schnell-q2_k.gguf",
        "size_hint": "5.87 GB pack",
        "size_gb": 3.83,
        "kind": "image",
        "companions": ["FLUX_COMP_AE", "FLUX_COMP_CLIP_L", "FLUX_COMP_T5_Q2"],
        "desc": "Next-gen realism, anatomy & readable English text on images — auto-queues VAE + CLIP-L + T5 (~60-110s on RTX 3050)",
    },
    {
        "id": "FLUX1_SCHNELL_Q3_K",
        "name": "FLUX.1-schnell (Q3_K · Higher Precision 4-Step Pack)",
        "filename": "flux1-schnell-q3_k.gguf",
        "url": "https://huggingface.co/leejet/FLUX.1-schnell-gguf/resolve/main/flux1-schnell-q3_k.gguf",
        "size_hint": "6.99 GB pack",
        "size_gb": 4.95,
        "kind": "image",
        "companions": ["FLUX_COMP_AE", "FLUX_COMP_CLIP_L", "FLUX_COMP_T5_Q2"],
        "desc": "Higher-detail FLUX.1-schnell quantization (shares VAE/CLIP/T5 companions with Q2_K)",
    },
    {
        "id": "DREAMSHAPER_XL_TURBO_Q4",
        "name": "DreamShaper XL v2 Turbo (SDXL Q4_K · 6-Step Single File)",
        "filename": "dreamshaper-xl-v2-turbo-Q4_K_S.gguf",
        "url": "https://huggingface.co/off-grid-ai/dreamshaper-xl-v2-turbo-GGUF/resolve/main/dreamshaper-xl-v2-turbo-Q4_K_S.gguf",
        "size_hint": "2.61 GB",
        "size_gb": 2.61,
        "kind": "image",
        "desc": "Upgraded 768×768 SDXL 6-step generator in a single all-in-one GGUF (~15-25s on RTX 3050)",
    },
    {
        "id": "DREAMSHAPER_8",
        "name": "DreamShaper 8 (Fastest · 3D, Fantasy & Art)",
        "filename": "dreamshaper_8.safetensors",
        "url": "https://huggingface.co/digiplay/DreamShaper_8/resolve/main/dreamshaper_8.safetensors",
        "size_hint": "1.99 GB",
        "size_gb": 1.99,
        "kind": "image",
        "desc": "Fast 512×512 3D renders, dragons, fantasy, anime & portraits (~9s on RTX 3050)",
    },
    {
        "id": "ABSOLUTEREALITY_181",
        "name": "AbsoluteReality v1.8.1 (Photorealistic · Baked VAE)",
        "filename": "absolutereality_v181.safetensors",
        "url": "https://huggingface.co/digiplay/AbsoluteReality_v1.8.1/resolve/main/absolutereality_v181.safetensors",
        "size_hint": "1.99 GB",
        "size_gb": 1.99,
        "kind": "image",
        "desc": "Sharp photorealistic photography, natural skin, lighting & landscapes",
    },
    {
        "id": "SD15_Q8_0",
        "name": "Stable Diffusion 1.5 Base (Q8_0 · All-in-One)",
        "filename": "stable-diffusion-v1-5-pruned-emaonly-Q8_0.gguf",
        "url": "https://huggingface.co/second-state/stable-diffusion-v1-5-GGUF/resolve/main/stable-diffusion-v1-5-pruned-emaonly-Q8_0.gguf",
        "size_hint": "1.64 GB",
        "size_gb": 1.64,
        "kind": "image",
        "desc": "Base SD 1.5 quantized GGUF for 4 GB VRAM laptops",
    },
    {
        "id": "SD15_Q4_0",
        "name": "Stable Diffusion 1.5 Base (Q4_0 · Ultra-Light)",
        "filename": "stable-diffusion-v1-5-pruned-emaonly-Q4_0.gguf",
        "url": "https://huggingface.co/second-state/stable-diffusion-v1-5-GGUF/resolve/main/stable-diffusion-v1-5-pruned-emaonly-Q4_0.gguf",
        "size_hint": "1.46 GB",
        "size_gb": 1.46,
        "kind": "image",
        "desc": "Smallest download & lowest memory footprint",
    },
    {
        "id": "WAN21_T2V_1_3B_Q4",
        "name": "Wan 2.1 Text-to-Video 1.3B (Q4 · Offline Video Pack)",
        "filename": "Wan2.1-T2V-1.3B-calibrated-Q4_K_S.gguf",
        "url": "https://huggingface.co/off-grid-ai/Wan2.1-T2V-1.3B-GGUF/resolve/main/Wan2.1-T2V-1.3B-calibrated-Q4_K_S.gguf",
        "size_hint": "4.40 GB pack",
        "size_gb": 0.76,
        "kind": "video",
        "companions": ["WAN_COMP_VAE", "WAN_COMP_UMT5"],
        "desc": "Offline ~2s WebM video clips via + -> Create Video or /video (~3-6 min/clip on 4 GB RTX 3050)",
    },
    # Companion files (auto-queued when installing FLUX.1-schnell or Wan 2.1 Video)
    {
        "id": "FLUX_COMP_AE",
        "name": "FLUX.1 AutoEncoder VAE",
        "filename": "ae.safetensors",
        "url": "https://huggingface.co/second-state/FLUX.1-schnell-GGUF/resolve/main/ae.safetensors",
        "size_hint": "0.31 GB",
        "size_gb": 0.31,
        "kind": "helper",
        "hidden": True,
        "desc": "FLUX.1 VAE companion",
    },
    {
        "id": "FLUX_COMP_CLIP_L",
        "name": "FLUX.1 CLIP-L Text Encoder",
        "filename": "clip_l.safetensors",
        "url": "https://huggingface.co/second-state/FLUX.1-schnell-GGUF/resolve/main/clip_l.safetensors",
        "size_hint": "0.23 GB",
        "size_gb": 0.23,
        "kind": "helper",
        "hidden": True,
        "desc": "FLUX.1 CLIP-L companion",
    },
    {
        "id": "FLUX_COMP_T5_Q2",
        "name": "FLUX.1 T5-XXL Text Encoder (Q2_K)",
        "filename": "t5xxl-Q2_K.gguf",
        "url": "https://huggingface.co/second-state/FLUX.1-schnell-GGUF/resolve/main/t5xxl-Q2_K.gguf",
        "size_hint": "1.50 GB",
        "size_gb": 1.50,
        "kind": "helper",
        "hidden": True,
        "desc": "FLUX.1 T5-XXL companion",
    },
    {
        "id": "WAN_COMP_VAE",
        "name": "Wan 2.1 Video VAE",
        "filename": "wan_2.1_vae.safetensors",
        "url": "https://huggingface.co/off-grid-ai/Video-Companions-GGUF/resolve/main/wan_2.1_vae.safetensors",
        "size_hint": "0.24 GB",
        "size_gb": 0.24,
        "kind": "helper",
        "hidden": True,
        "desc": "Wan 2.1 Video VAE companion",
    },
    {
        "id": "WAN_COMP_UMT5",
        "name": "Wan 2.1 UMT5-XXL Encoder (Q4_K_M)",
        "filename": "umt5-xxl-encoder-Q4_K_M.gguf",
        "url": "https://huggingface.co/off-grid-ai/Video-Companions-GGUF/resolve/main/umt5-xxl-encoder-Q4_K_M.gguf",
        "size_hint": "3.40 GB",
        "size_gb": 3.40,
        "kind": "helper",
        "hidden": True,
        "desc": "Wan 2.1 UMT5-XXL companion",
    },
]

_GGUF_ARCH_CACHE: Dict[Tuple[str, int, int], str] = {}
_GGUF_INFO_CACHE: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
SUPPORTED_GGUF_ARCHS = {"qwen3moe"}
IMAGE_GEN_GGUF_ARCHS = {"sd1", "sd2", "sdxl", "sd3", "flux", "aura"}
NON_CHAT_GGUF_ARCHS = {
    "bert", "nomic-bert", "nomic-bert-moe", "jina-bert-v2", "xlm-roberta", "bge",
    "whisper", "wan", "chameleon-vae", "wavtokenizer-dec",
}
_SPLIT_GGUF_RE = re.compile(r"(?:^|[-_.])(?:split[-_.])?(\d{4,5})-of-(\d{4,5})\.gguf$", re.IGNORECASE)
OLLAMA_BASE_URL = "http://127.0.0.1:11434"
OLLAMA_PREFIX = "ollama:"
LLAMACPP_BIN_DIR = ROOT_DIR / "bin" / "llama_cpp"
_SIZE_TOKEN_RE = re.compile(r"(?<![a-z0-9])(\d+(?:\.\d+)?b)(?![a-z0-9])", re.IGNORECASE)


def _find_sd_cli_exe() -> Optional[str]:
    for name in ("sd-cli.exe", "sd.exe"):
        direct = SD_CPP_BIN_DIR / name
        if direct.exists():
            return str(direct)
    bin_root = ROOT_DIR / "bin"
    if bin_root.exists():
        for name in ("sd-cli.exe", "sd.exe"):
            hits = sorted(bin_root.rglob(name))
            if hits:
                return str(hits[0])
    return shutil.which("sd-cli") or shutil.which("sd")


_SD_HELPER_PREFIXES = ("ae.", "ae-", "clip_l", "clip_g", "t5xxl", "umt5", "wan_2.1_vae", "taesd", "mmproj")


def _is_sd_helper_file(p: Path) -> bool:
    low = p.name.lower()
    return low.startswith(_SD_HELPER_PREFIXES)


def _is_video_gen_file(p: Path) -> bool:
    low = p.name.lower()
    return (not _is_sd_helper_file(p)) and any(k in low for k in ("wan2", "t2v", "ti2v", "ltx"))


def _find_flux_companions() -> Tuple[Optional[Path], Optional[Path], Optional[Path], List[str]]:
    if not IMAGE_MODELS_DIR.exists():
        return None, None, None, ["ae.safetensors", "clip_l.safetensors", "t5xxl-Q2_K.gguf"]
    files = [p for p in sorted(IMAGE_MODELS_DIR.iterdir()) if p.is_file() and p.suffix.lower() in (".gguf", ".safetensors")]
    vae = next((p for p in files if p.name.lower().startswith(("ae.", "ae-"))), None)
    clip_l = next((p for p in files if p.name.lower().startswith("clip_l")), None)
    t5 = next((p for p in files if p.name.lower().startswith("t5xxl")), None)
    missing: List[str] = []
    if vae is None:
        missing.append("ae.safetensors")
    if clip_l is None:
        missing.append("clip_l.safetensors")
    if t5 is None:
        missing.append("t5xxl-Q2_K.gguf")
    return vae, clip_l, t5, missing


def _find_wan_companions() -> Tuple[Optional[Path], Optional[Path], List[str]]:
    if not IMAGE_MODELS_DIR.exists():
        return None, None, ["wan_2.1_vae.safetensors", "umt5-xxl-encoder-Q4_K_M.gguf"]
    files = [p for p in sorted(IMAGE_MODELS_DIR.iterdir()) if p.is_file() and p.suffix.lower() in (".gguf", ".safetensors")]
    vae = next((p for p in files if p.name.lower().startswith("wan_2.1_vae")), None)
    umt5 = next((p for p in files if p.name.lower().startswith("umt5")), None)
    missing: List[str] = []
    if vae is None:
        missing.append("wan_2.1_vae.safetensors")
    if umt5 is None:
        missing.append("umt5-xxl-encoder-Q4_K_M.gguf")
    return vae, umt5, missing


def _find_active_video_model() -> Optional[Path]:
    if not IMAGE_MODELS_DIR.exists():
        return None
    vids = [
        p for p in sorted(IMAGE_MODELS_DIR.iterdir())
        if p.is_file() and p.suffix.lower() in (".gguf", ".safetensors") and _is_video_gen_file(p)
    ]
    if not vids:
        return None
    return max(vids, key=lambda p: p.stat().st_size)


def _find_active_image_model(preferred: Optional[Path] = None) -> Optional[Path]:
    if preferred is not None and preferred.exists() and preferred.is_file() and not _is_sd_helper_file(preferred) and not _is_video_gen_file(preferred):
        return preferred
    if not IMAGE_MODELS_DIR.exists():
        return None
    candidates = [
        p for p in sorted(IMAGE_MODELS_DIR.iterdir())
        if p.is_file() and p.suffix.lower() in (".gguf", ".safetensors")
        and not _is_sd_helper_file(p) and not _is_video_gen_file(p)
    ]
    if not candidates:
        return None
    _, _, _, flux_missing = _find_flux_companions()
    flux_ready = (len(flux_missing) == 0)
    prefs = (
        (("flux1-schnell", "flux"),) if flux_ready else ()
    )
    order = (
        (["flux1-schnell", "flux"] if flux_ready else [])
        + ["dreamshaper-xl", "dreamshaper", "absolutereality", "realistic_vision", "reliberate", "q8_0", "f16", "fp16", "q5", "q4"]
    )
    for pref in order:
        for c in candidates:
            if pref in c.name.lower():
                return c
    non_flux = [c for c in candidates if "flux" not in c.name.lower()]
    pool = non_flux if (non_flux and not flux_ready) else candidates
    return max(pool, key=lambda p: p.stat().st_size)


def _verify_sd_model_header(buf: bytes, filename: str) -> Tuple[bool, str, str]:
    """Verifies a safetensors or GGUF model destined for stable-diffusion.cpp (sd.cpp GGUFs have n_kv=0)."""
    if filename.lower().endswith(".safetensors"):
        if _is_valid_safetensors_header(buf):
            return True, "safetensors", ""
        return False, "invalid", f"'{filename}' is not a valid safetensors model checkpoint."
    split_fn = _detect_split_gguf_filename(filename)
    if split_fn:
        return False, "split", f"Blocked: '{filename}' is a multi-part split GGUF shard."
    hdr = _parse_partial_gguf_header(buf)
    if not hdr.get("valid_magic"):
        return False, "invalid", f"'{filename}' is not a valid GGUF model file."
    ver = int(hdr.get("version") or 0)
    if ver not in (2, 3):
        return False, f"v{ver}", f"Unsupported GGUF version v{ver}."
    if int(hdr.get("n_tensors") or 0) <= 0:
        return False, "empty", f"'{filename}' contains zero tensors."
    arch = str((hdr.get("meta") or {}).get("general.architecture") or "sdcpp").strip().lower()
    return True, arch, ""


_IMAGE_TYPO_MAP = {
    "realstick": "realistic",
    "realistick": "realistic",
    "relistic": "realistic",
    "realstic": "realistic",
    "photorelism": "photorealistic",
    "photorealstic": "photorealistic",
    "drgon": "dragon",
    "dargon": "dragon",
    "cinmatic": "cinematic",
    "cinamatic": "cinematic",
    "futurstic": "futuristic",
    "cyberpank": "cyberpunk",
    "portait": "portrait",
    "landsacpe": "landscape",
    "detialed": "detailed",
    "beutiful": "beautiful",
    "beautifull": "beautiful",
    "lightining": "lighting",
    "mountian": "mountain",
    "mountians": "mountains",
    "charcter": "character",
    "animee": "anime",
    "digram": "diagram",
    "digrams": "diagrams",
    "daigram": "diagram",
    "daigrams": "diagrams",
    "anatmy": "anatomy",
    "biologoy": "biology",
    "medcal": "medical",
    "ilustration": "illustration",
    "schemtic": "schematic",
    "bluepirnt": "blueprint",
}

_CHAT_DIAGRAM_RE = re.compile(
    r"\b("
    r"diagram|diagrams|digram|digrams|daigram|flowchart|flow\s+chart|schematic|blueprint|mind\s*map|"
    r"block\s+diagram|state\s+diagram|er\s+diagram|sequence\s+diagram|architecture\s+diagram|"
    r"labeled\s+(?:diagram|illustration|anatomy|heart|cell|structure)|"
    r"draw\s+(?:a|an|the|me\s+a|me\s+an)?\s*(?:labeled\s+)?(?:diagram|chart|flowchart|schematic|anatomy|heart|cell|graph|process)"
    r")\b",
    re.IGNORECASE,
)

_SVG_DIAGRAM_SYSTEM_HINT = (
    "\n\nVisual Diagram Capability: This desktop app renders ```svg ... ``` fenced code blocks directly as crisp visual diagrams inside the chat bubble. "
    "When the user asks for a diagram, flowchart, schematic, or labeled biology/anatomy/engineering visual, ALWAYS include a complete, self-contained, valid `<svg>` inside a ```svg fenced code block: "
    "use `<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 780 480\">`, start with a light background `<rect width=\"780\" height=\"480\" rx=\"14\" fill=\"#f8fafc\" stroke=\"#cbd5e1\"/>`, "
    "draw clear colored shapes/organs/nodes, `<defs><marker>` arrowheads for connecting lines, and clear non-overlapping dark text labels (`fill=\"#0f172a\" font-family=\"Segoe UI, Arial, sans-serif\" font-size=\"14\" font-weight=\"600\"`), "
    "followed by concise study notes below the ```svg``` block."
)


def _wants_visual_diagram(text: str) -> bool:
    return bool(_CHAT_DIAGRAM_RE.search(str(text or "")))


def _augment_system_prompt_for_diagrams(system_prompt: str, user_text: str) -> str:
    if not _wants_visual_diagram(user_text):
        return system_prompt
    return f"{system_prompt}{_SVG_DIAGRAM_SYSTEM_HINT}"


def _is_valid_safetensors_header(buf: bytes) -> bool:
    if len(buf) < 16:
        return False
    hlen = struct.unpack_from("<Q", buf, 0)[0]
    return (8 < hlen < 100_000_000) and (buf[8:9] == b"{")


def _polish_image_prompt(raw_prompt: str) -> Tuple[str, str, bool]:
    """Fixes CLIP-confusing typos (like 'realstick' -> TV stick / 'digram' -> 'diagram' / bare '3d' -> 3D TV)
    and applies style-aware quality tags (scientific/diagram vs 2D/sketch vs 3D/photo).
    Prefix prompt with '!raw ' to bypass auto-polish. Returns (final_prompt, negative_prompt, was_polished)."""
    default_neg = (
        "television, tv screen, monitor, computer screen, display frame, picture frame, border, "
        "text, watermark, logo, signature, blurry, low quality, pixelated, deformed, distorted, "
        "bad anatomy, disfigured, extra limbs, ugly"
    )
    cleaned = " ".join(str(raw_prompt or "").strip().split())
    if cleaned.lower().startswith("!raw "):
        raw_only = cleaned[5:].strip()
        return (raw_only or cleaned), default_neg, False

    words = cleaned.split(" ")
    fixed_words: List[str] = []
    changed = False
    for idx, w in enumerate(words):
        prefix_punct = ""
        suffix_punct = ""
        core = w
        while core and core[0] in "\"'([":
            prefix_punct += core[0]
            core = core[1:]
        while core and core[-1] in ".,!?;:\")]'":
            suffix_punct = core[-1] + suffix_punct
            core = core[:-1]
        low_core = core.lower()
        if low_core in _IMAGE_TYPO_MAP:
            repl = _IMAGE_TYPO_MAP[low_core]
            fixed_words.append(f"{prefix_punct}{repl}{suffix_punct}")
            changed = True
        elif low_core == "3d":
            nxt = words[idx + 1].lower().strip(".,!?;:") if (idx + 1 < len(words)) else ""
            if nxt not in ("render", "cgi", "art", "artwork", "character", "illustration", "animation", "scene"):
                fixed_words.append(f"{prefix_punct}3D CGI render of{suffix_punct}")
                changed = True
            else:
                fixed_words.append(w)
        elif low_core == "real" and idx == len(words) - 1 and idx > 0:
            fixed_words.append(f"{prefix_punct}realistic{suffix_punct}")
            changed = True
        else:
            fixed_words.append(w)

    polished = " ".join(fixed_words)
    polished = re.sub(r"\b3D CGI render of\s+(of|in|on)\b", r"3D CGI render \1", polished, flags=re.IGNORECASE)

    low_p = polished.lower()
    word_tokens = set(re.findall(r"[a-z0-9]+", low_p))

    fantasy_words = {"dragon", "fantasy", "cyberpunk", "scifi", "neon", "monster", "alien", "magic", "wizard", "warrior", "spaceship"}
    blueprint_words = {"blueprint", "schematic", "circuit", "wiring", "floorplan"}
    science_words = {
        "diagram", "diagrams", "biology", "biological", "anatomy", "anatomical", "medical",
        "organ", "histology", "pathology", "carcinoma", "cell", "cells", "tissue", "skeleton",
        "muscle", "artery", "vein", "ventricle", "atrium", "aorta", "science", "scientific",
        "textbook", "infographic", "chart", "flowchart",
    }
    style_2d_words = {"anime", "manga", "cartoon", "sketch", "pencil", "watercolor", "sticker", "logo", "icon", "vector", "flat"}

    is_fantasy = bool(word_tokens & fantasy_words) or ("sci-fi" in low_p)
    is_blueprint = (not is_fantasy) and (bool(word_tokens & blueprint_words) or ("floor plan" in low_p))
    is_science = (not is_fantasy) and (bool(word_tokens & science_words) or ("cross-section" in low_p) or ("cross section" in low_p))
    is_2d = bool(word_tokens & style_2d_words)

    if is_blueprint:
        neg = (
            "sci-fi, alien, monster, creature, dark background, black background, dramatic shadows, "
            "gibberish text, messy letters, television, tv screen, monitor, watermark, blurry, low quality, deformed"
        )
        if "technical schematic" not in low_p:
            polished = (
                f"clean technical schematic illustration of {polished}, crisp lines, white background, "
                f"clear structural layout, flat even lighting, sharp focus, high detail"
            )
            changed = True
        return polished, neg, changed

    if is_science:
        neg = (
            "text, labels, letters, words, callout lines, arrows, gibberish text, messy letters, "
            "sliced in half, symmetric split, kidney, brain, walnut, "
            "sci-fi, science fiction, alien, monster, creature, tiger, animal face, furry, helmet, mask, "
            "armor, robot, mech, superhero, horror, dark background, black background, dramatic shadows, "
            "valentine heart, heart symbol, smooth plastic, abstract sculpture, surreal, skin torso, "
            "television, tv screen, monitor, display frame, watermark, blurry, low quality, deformed, distorted"
        )
        if "anatomical model" not in low_p:
            subject = re.sub(r"\b(?:image\s+with\s+diagrams?|with\s+diagrams?|diagrams?|images?)\b", "", polished, flags=re.IGNORECASE)
            subject = " ".join(subject.split()).strip(" ,.-") or polished
            polished = (
                f"realistic 3D anatomical organ model of {subject}, whole intact external organ view, "
                f"isolated on clean white background, bright even studio lighting, sharp focus, high detail, no text"
            )
            changed = True
        return polished, neg, changed

    has_quality_tags = any(k in low_p for k in ("cinematic", "volumetric", "masterpiece", "8k", "4k", "unreal engine", "octane", "highly detailed", "photoreal"))
    if len(words) < 14 and not has_quality_tags:
        if is_2d:
            polished = f"{polished}, clean crisp lines, vibrant colors, well-composed illustration, sharp focus, high quality artwork"
        else:
            polished = f"{polished}, highly detailed, intricate textures, dramatic volumetric lighting, sharp focus, cinematic composition, 8k masterpiece"
        changed = True

    return polished, default_neg, changed


def _parse_image_gen_prompt(prompt: str) -> Optional[str]:
    m = _IMAGE_CMD_RE.match(str(prompt or "").strip())
    if not m:
        return None
    return (m.group(1) or "").strip()


def _parse_video_gen_prompt(prompt: str) -> Optional[str]:
    m = _VIDEO_CMD_RE.match(str(prompt or "").strip())
    if not m:
        return None
    return (m.group(1) or "").strip()


def _find_llama_server_exe() -> Optional[str]:
    direct = LLAMACPP_BIN_DIR / "llama-server.exe"
    if direct.exists():
        return str(direct)
    bin_root = ROOT_DIR / "bin"
    if bin_root.exists():
        hits = sorted(bin_root.rglob("llama-server.exe"))
        if hits:
            return str(hits[0])
    return shutil.which("llama-server")


def _extract_model_family_tokens(stem: str) -> Tuple[Optional[str], set]:
    low = re.sub(r"[^a-z0-9.]+", "-", stem.lower())
    m_sz = _SIZE_TOKEN_RE.search(low)
    size_tok = m_sz.group(1).lower() if m_sz else None
    ignore = {
        "mmproj", "instruct", "chat", "it", "gguf", "q2", "q3", "q4", "q5", "q6", "q8",
        "k", "m", "s", "l", "xl", "xs", "xxs", "0", "f16", "f32", "bf16", "ud", "iq2", "iq3", "iq4",
        "a3b", "2507", "2508", "model",
    }
    toks = {t for t in low.split("-") if t and t not in ignore and not _SIZE_TOKEN_RE.fullmatch(t)}
    return size_tok, toks


def _find_matching_mmproj(model_path: Path) -> Optional[Path]:
    """Finds a compatible mmproj-*.gguf in the same directory without mixing model sizes."""
    folder = model_path.parent
    if not folder.exists():
        return None
    m_size, m_toks = _extract_model_family_tokens(model_path.stem)
    if not m_toks:
        return None
    best_path: Optional[Path] = None
    best_score = 0
    for cand in sorted(folder.glob("*.gguf")):
        if not _is_mmproj_gguf(cand):
            continue
        c_size, c_toks = _extract_model_family_tokens(cand.stem)
        # Never pair e.g. a 30B mmproj with a 4B model!
        if m_size and c_size and m_size != c_size:
            continue
        if m_size and not c_size:
            continue
        overlap = len(m_toks & c_toks)
        if overlap == 0:
            continue
        score = overlap * 10 + (5 if (m_size and c_size == m_size) else 0)
        if "q8_0" in cand.name.lower() and "q8_0" in model_path.name.lower():
            score += 3
        elif "f16" in cand.name.lower():
            score += 1
        if score > best_score:
            best_score = score
            best_path = cand
    return best_path


def _load_attachment_image_data_url(att: Dict[str, Any]) -> Optional[str]:
    """Loads a data:image/...;base64,... URL strictly from attachments/ (or safe inline fallback)."""
    att_id = str(att.get("attachment_id") or "").strip()
    if not att_id:
        raw_url = str(att.get("url") or "").strip()
        if raw_url.startswith("/api/attachments/"):
            att_id = raw_url[len("/api/attachments/"):].strip()
    if att_id:
        safe_path, _ = _resolve_safe_child(ATTACHMENTS_DIR, att_id)
        if safe_path is not None and safe_path.exists() and safe_path.is_file():
            ext = safe_path.suffix.lower()
            mime = ALLOWED_ATTACHMENT_EXTS.get(ext)
            if mime and "svg" not in mime:
                b64 = base64.b64encode(safe_path.read_bytes()).decode("ascii")
                return f"data:{mime};base64,{b64}"
    data_url = str(att.get("dataUrl") or "").strip()
    if data_url.startswith("data:image/") and ";base64," in data_url and "svg" not in data_url.split(";", 1)[0].lower():
        return data_url
    return None


def _find_ollama_exe() -> Optional[str]:
    found = shutil.which("ollama")
    if found:
        return found
    win_default = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
    if win_default.exists():
        return str(win_default)
    return None


def _ollama_http_json(method: str, path: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 4.0) -> Dict[str, Any]:
    url = OLLAMA_BASE_URL + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else {}


def _ollama_is_up(timeout: float = 0.8) -> bool:
    try:
        _ollama_http_json("GET", "/api/tags", timeout=timeout)
        return True
    except Exception:
        return False


def _is_ollama_target(target: str) -> bool:
    return str(target or "").strip().lower().startswith(OLLAMA_PREFIX)


def _ollama_model_name(target: str) -> str:
    s = str(target or "").strip()
    return s[len(OLLAMA_PREFIX):].strip() if s.lower().startswith(OLLAMA_PREFIX) else s


def _load_attachment_image_b64(att: Dict[str, Any]) -> Optional[str]:
    """Loads raw base64 image bytes for a vision model from disk (or inline fallback)."""
    att_id = str(att.get("attachment_id") or "").strip()
    if not att_id:
        raw_url = str(att.get("url") or "").strip()
        if raw_url.startswith("/api/attachments/"):
            att_id = raw_url[len("/api/attachments/"):].strip()
    if att_id:
        safe_path, _ = _resolve_safe_child(ATTACHMENTS_DIR, att_id)
        if safe_path is not None and safe_path.exists() and safe_path.is_file():
            if safe_path.suffix.lower() in ALLOWED_ATTACHMENT_EXTS:
                return base64.b64encode(safe_path.read_bytes()).decode("ascii")
    data_url = str(att.get("dataUrl") or "").strip()
    if data_url.startswith("data:image/") and ";base64," in data_url:
        mime_part, b64_part = data_url.split(";base64,", 1)
        if "svg" in mime_part.lower():
            return None
        return b64_part.strip() or None
    return None


def _is_mmproj_gguf(path: Path) -> bool:
    return "mmproj" in path.name.lower()


def _detect_split_gguf_filename(filename: str) -> Optional[Tuple[int, int]]:
    """Detects multi-part split GGUF shard filenames like *-00002-of-00002.gguf."""
    m = _SPLIT_GGUF_RE.search(str(filename or "").strip())
    if not m:
        return None
    part_no = int(m.group(1))
    total_parts = int(m.group(2))
    if total_parts > 1:
        return (part_no, total_parts)
    return None


def _parse_partial_gguf_header(buf: bytes) -> Dict[str, Any]:
    """Parses GGUF v2/v3 magic, version, and initial KV metadata from a small byte slice (e.g. 64 KB)."""
    if len(buf) < 24 or buf[:4] != b"GGUF":
        return {"valid_magic": False, "version": 0, "meta": {}, "hit_eof": False}
    ver, n_tensors, n_kv = struct.unpack_from("<IQQ", buf, 4)
    pos = 24
    meta: Dict[str, Any] = {}
    hit_eof = False

    def _read_str(p: int) -> Tuple[str, int]:
        if p + 8 > len(buf):
            raise EOFError
        slen = struct.unpack_from("<Q", buf, p)[0]
        p += 8
        if slen > 10_000_000 or p + slen > len(buf):
            raise EOFError
        return buf[p:p + slen].decode("utf-8", "replace"), p + slen

    scalar_fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    scalar_sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    try:
        for _ in range(min(int(n_kv), 512)):
            k, pos = _read_str(pos)
            if pos + 4 > len(buf):
                hit_eof = True
                break
            vtype = struct.unpack_from("<I", buf, pos)[0]
            pos += 4
            if vtype == 8:
                val, pos = _read_str(pos)
                meta[k] = val
            elif vtype in scalar_fmt:
                sz = scalar_sz[vtype]
                if pos + sz > len(buf):
                    hit_eof = True
                    break
                meta[k] = struct.unpack_from(scalar_fmt[vtype], buf, pos)[0]
                pos += sz
            elif vtype == 9:
                if pos + 12 > len(buf):
                    hit_eof = True
                    break
                atype, alen = struct.unpack_from("<IQ", buf, pos)
                pos += 12
                if atype == 8:
                    for _ in range(int(alen)):
                        _, pos = _read_str(pos)
                elif atype in scalar_sz:
                    skip = int(alen) * scalar_sz[atype]
                    if pos + skip > len(buf):
                        hit_eof = True
                        break
                    pos += skip
                else:
                    hit_eof = True
                    break
            else:
                hit_eof = True
                break
    except EOFError:
        hit_eof = True

    return {
        "valid_magic": True,
        "version": int(ver),
        "n_tensors": int(n_tensors),
        "n_kv": int(n_kv),
        "meta": meta,
        "hit_eof": hit_eof,
    }


def _evaluate_gguf_header_support(
    header: Dict[str, Any],
    filename: str,
    has_llamacpp: bool,
) -> Tuple[bool, str, str]:
    """Evaluates whether a parsed GGUF header is supported by this app. Returns (ok, arch_label, error_msg)."""
    if not header.get("valid_magic"):
        return False, "invalid", "This URL or file is not a valid GGUF model (wrong file format or login wall)."
    ver = int(header.get("version") or 0)
    if ver not in (2, 3):
        return False, f"v{ver}", f"Unsupported GGUF format version v{ver} (expected GGUF v2 or v3)."

    meta = header.get("meta") or {}
    split_fn = _detect_split_gguf_filename(filename)
    raw_split_count = meta.get("split.count")
    raw_split_no = meta.get("split.no")
    if split_fn or (raw_split_count is not None and int(raw_split_count) > 1) or (raw_split_no is not None):
        if split_fn:
            p_no, p_tot = split_fn
        else:
            p_tot = max(2, int(raw_split_count or 2))
            p_no = int(raw_split_no or 0) + 1
        return (
            False,
            f"split ({p_no}/{p_tot})",
            f"Blocked: '{filename}' is a multi-part split GGUF shard (part {p_no} of {p_tot}) and cannot run on its own. Pick a single-file quantization (e.g. Q4_K_M, Q5_K_M, Q8_0, Q2_K) instead.",
        )

    arch = str(meta.get("general.architecture") or "").strip().lower()
    is_mmproj_name = _is_mmproj_gguf(Path(filename))
    if not arch:
        if not header.get("hit_eof", True):
            return (
                False,
                "unknown",
                f"Blocked: '{filename}' has no 'general.architecture' in its GGUF header (incomplete split shard or non-model tensor dump).",
            )
        return True, "gguf", ""

    if arch == "clip":
        if is_mmproj_name:
            return True, "clip", ""
        return (
            False,
            "clip",
            f"Blocked: '{filename}' is a CLIP vision projector helper, not a standalone chat model.",
        )

    if arch in IMAGE_GEN_GGUF_ARCHS:
        if _find_sd_cli_exe():
            return True, arch, ""
        return (
            False,
            arch,
            f"Blocked: image-generation model '{arch}' requires sd-cli.exe in bin/sd_cpp/.",
        )

    if arch in NON_CHAT_GGUF_ARCHS:
        return (
            False,
            arch,
            f"Blocked: '{filename}' uses architecture '{arch}' (embedding / audio / image-gen model, not a chat model).",
        )

    if arch in SUPPORTED_GGUF_ARCHS:
        return True, arch, ""

    if has_llamacpp:
        return True, arch, ""

    return (
        False,
        arch,
        f"Blocked: architecture '{arch}' requires llama-server.exe in bin/llama_cpp/ (built-in 3-tier engine supports 'qwen3moe' only).",
    )


def _preflight_verify_remote_gguf(url: str, filename: str, has_llamacpp: bool) -> Tuple[bool, str, str]:
    """Fetches only the first 64 KB of a remote GGUF URL to verify architecture & support before downloading."""
    split_fn = _detect_split_gguf_filename(filename)
    if split_fn:
        p_no, p_tot = split_fn
        return (
            False,
            f"split ({p_no}/{p_tot})",
            f"Blocked: '{filename}' is a multi-part split GGUF shard (part {p_no} of {p_tot}) and cannot run on its own. Pick a single-file quantization (e.g. Q4_K_M, Q5_K_M, Q8_0, Q2_K) instead.",
        )
    try:
        import requests
        headers = {"Range": "bytes=0-65535", "User-Agent": "LocalMoEStudio/1.0"}
        buf = bytearray()
        with requests.get(url, headers=headers, stream=True, allow_redirects=True, timeout=(8, 12)) as resp:
            if resp.status_code in (401, 403):
                return False, "gated", f"Access denied (HTTP {resp.status_code}): this HuggingFace model is gated or private."
            if resp.status_code == 404:
                return False, "missing", "File not found (HTTP 404): check the GGUF URL."
            if resp.status_code not in (200, 206):
                resp.raise_for_status()
            for chunk in resp.iter_content(chunk_size=16384):
                if chunk:
                    take = min(len(chunk), 65536 - len(buf))
                    buf.extend(chunk[:take])
                    if len(buf) >= 65536:
                        break
    except Exception as exc:
        return False, "network", f"Could not verify remote GGUF header before download: {exc}"

    header = _parse_partial_gguf_header(bytes(buf))
    return _evaluate_gguf_header_support(header, filename=filename, has_llamacpp=has_llamacpp)


def _peek_gguf_info(path: Path) -> Dict[str, Any]:
    """Reads cached architecture and split-shard metadata from a local GGUF file."""
    try:
        st = path.stat()
        key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    except OSError:
        return {"arch": "unknown", "is_split": False, "split_part": None, "split_total": None}
    cached = _GGUF_INFO_CACHE.get(key)
    if cached is not None:
        return dict(cached)

    arch = "unknown"
    split_fn = _detect_split_gguf_filename(path.name)
    is_split = split_fn is not None
    split_part = split_fn[0] if split_fn else None
    split_total = split_fn[1] if split_fn else None

    try:
        with open(path, "rb") as f:
            head = f.read(65536)
        parsed = _parse_partial_gguf_header(head)
        if parsed.get("valid_magic"):
            meta = parsed.get("meta") or {}
            raw_arch = meta.get("general.architecture")
            if raw_arch:
                arch = str(raw_arch).strip().lower()
            sc = meta.get("split.count")
            sn = meta.get("split.no")
            if (sc is not None and int(sc) > 1) or (sn is not None):
                is_split = True
                split_total = split_total or max(2, int(sc or 2))
                split_part = split_part or (int(sn or 0) + 1)
            if arch == "unknown" and parsed.get("hit_eof") and not is_split:
                from engine.gguf_loader import GGUFMmapFile
                gf = GGUFMmapFile(path)
                try:
                    raw_arch2 = gf.metadata.get("general.architecture")
                    if raw_arch2:
                        arch = str(raw_arch2).strip().lower()
                finally:
                    try:
                        gf.close()
                    except Exception:
                        pass
    except Exception:
        arch = "unknown"

    info = {
        "arch": arch,
        "is_split": is_split,
        "split_part": split_part,
        "split_total": split_total,
    }
    _GGUF_INFO_CACHE[key] = info
    _GGUF_ARCH_CACHE[key] = arch
    return dict(info)


def _peek_gguf_arch(path: Path) -> str:
    """Reads general.architecture from a GGUF header (cached by path/size/mtime)."""
    return str(_peek_gguf_info(path).get("arch") or "unknown")


def _validate_switch_target(path: Path) -> Tuple[bool, str, str]:
    """Returns (ok, arch, error_message) without unloading the active model."""
    if not path.exists():
        return False, "missing", f"Model file not found: {path}"
    if _is_mmproj_gguf(path):
        return False, "clip", "This is a vision projector (mmproj) file, not a standalone chat model."
    info = _peek_gguf_info(path)
    if info.get("is_split"):
        p_no = info.get("split_part") or "?"
        p_tot = info.get("split_total") or "?"
        return (
            False,
            f"split ({p_no}/{p_tot})",
            f"'{path.name}' is a multi-part split GGUF shard ({p_no} of {p_tot}) and cannot load on its own. Delete it and install a single-file quantization (e.g. Q4_K_M, Q8_0, Q2_K).",
        )
    arch = str(info.get("arch") or "unknown")
    if arch == "clip":
        return False, arch, "This is a vision projector (clip) file, not a standalone chat model."
    if arch in IMAGE_GEN_GGUF_ARCHS:
        return False, arch, f"'{path.name}' is an image-generation model ('{arch}'). Use Create Image mode in the chat box to generate images with it."
    if arch in NON_CHAT_GGUF_ARCHS:
        return False, arch, f"Unsupported GGUF type '{arch}' (not a chat model)."
    if arch in SUPPORTED_GGUF_ARCHS:
        return True, arch, ""
    if arch != "unknown" and _find_llama_server_exe():
        return True, arch, ""
    return (
        False,
        arch,
        f"Unsupported model architecture '{arch}'. Install llama-server.exe in bin/llama_cpp/ to run non-qwen3moe GGUF models.",
    )


def find_30b_gguf() -> Path:
    if DEFAULT_30B_DIR.exists():
        matches = [p for p in sorted(DEFAULT_30B_DIR.glob("Qwen3-30B-A3B-*.gguf")) if not _is_mmproj_gguf(p)]
        if matches:
            return matches[0]
    return DEFAULT_30B_DIR / "Qwen3-30B-A3B-Instruct-2507-Q3_K_M.gguf"


def _unescape_pdf_str(raw: bytes) -> str:
    out = bytearray()
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == 92 and i + 1 < n:  # backslash
            nxt = raw[i + 1]
            esc_map = {110: 10, 114: 13, 116: 9, 98: 8, 102: 12, 40: 40, 41: 41, 92: 92}
            if nxt in esc_map:
                out.append(esc_map[nxt])
                i += 2
                continue
            if 48 <= nxt <= 55:  # octal \ddd
                oct_digits = []
                j = i + 1
                while j < n and len(oct_digits) < 3 and 48 <= raw[j] <= 55:
                    oct_digits.append(chr(raw[j]))
                    j += 1
                out.append(int("".join(oct_digits), 8) & 0xFF)
                i = j
                continue
            if nxt in (10, 13):  # line continuation
                i += 2
                if nxt == 13 and i < n and raw[i] == 10:
                    i += 1
                continue
        out.append(ch)
        i += 1
    if out.startswith(b"\xfe\xff"):
        return out[2:].decode("utf-16-be", errors="replace")
    return out.decode("latin-1", errors="replace")


def _decode_pdf_hex(raw_hex: bytes) -> str:
    cleaned = re.sub(rb"\s+", b"", raw_hex)
    if len(cleaned) % 2 == 1:
        cleaned += b"0"
    try:
        b = bytes.fromhex(cleaned.decode("ascii"))
    except Exception:
        return ""
    if b.startswith(b"\xfe\xff"):
        return b[2:].decode("utf-16-be", errors="replace")
    # Heuristic: if every second byte is 0x00, treat as UTF-16-BE
    if len(b) >= 4 and sum(1 for i in range(0, len(b), 2) if b[i] == 0) > len(b) // 3:
        return b.decode("utf-16-be", errors="replace")
    return b.decode("latin-1", errors="replace")


def extract_pdf_text(pdf_bytes: bytes, max_chars: int = 20000) -> Tuple[str, int]:
    """
    Extracts readable text from a PDF using optional pypdf/fitz if available,
    falling back to a zero-dependency pure-Python FlateDecode + text-operator parser.
    Returns (extracted_text, page_estimate).
    """
    # Optional fast paths if user ever installs pypdf or PyMuPDF
    try:
        import io
        import pypdf  # type: ignore
        reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
        pages = [p.extract_text() or "" for p in reader.pages]
        return "\n\n".join(pages).strip()[:max_chars], len(reader.pages)
    except Exception:
        pass

    page_count = max(1, len(re.findall(rb"/Type\s*/Page\b", pdf_bytes)))
    streams = re.findall(rb"stream(?:\r\n|\r|\n)(.*?)(?:\r\n|\r|\n)?endstream", pdf_bytes, flags=re.DOTALL)
    parts: List[str] = []

    for st in streams:
        data = st
        try:
            data = zlib.decompress(st.rstrip(b"\r\n"))
        except Exception:
            pass
        if b"BT" not in data and b"Tj" not in data and b"TJ" not in data:
            continue

        # Extract text blocks from Tj / TJ / ' operators (literal (...) and hex <...>)
        for block in re.findall(rb"BT(.*?)ET", data, flags=re.DOTALL):
            line_chunks: List[str] = []
            for m in re.finditer(
                rb"\(((?:\\.|[^\\()])*)\)\s*(?:Tj|'|\"|\s*)|<([0-9A-Fa-f\s]+)>\s*(?:Tj|'|\"|\s*)|\[(.*?)\]\s*TJ",
                block,
                flags=re.DOTALL,
            ):
                if m.group(1) is not None:
                    txt = _unescape_pdf_str(m.group(1))
                    if txt:
                        line_chunks.append(txt)
                elif m.group(2) is not None:
                    txt = _decode_pdf_hex(m.group(2))
                    if txt:
                        line_chunks.append(txt)
                elif m.group(3) is not None:
                    arr_txt = []
                    for sub in re.finditer(
                        rb"\(((?:\\.|[^\\()])*)\)|<([0-9A-Fa-f\s]+)>|(-?\d+(?:\.\d+)?)",
                        m.group(3),
                        flags=re.DOTALL,
                    ):
                        if sub.group(1) is not None:
                            arr_txt.append(_unescape_pdf_str(sub.group(1)))
                        elif sub.group(2) is not None:
                            arr_txt.append(_decode_pdf_hex(sub.group(2)))
                        elif sub.group(3) is not None:
                            try:
                                if float(sub.group(3)) < -120:
                                    arr_txt.append(" ")
                            except ValueError:
                                pass
                    joined_arr = "".join(arr_txt)
                    if joined_arr:
                        line_chunks.append(joined_arr)
            if line_chunks:
                parts.append("".join(line_chunks))

        if sum(len(p) for p in parts) >= max_chars:
            break

    text = "\n".join(p.strip() for p in parts if p.strip())
    text = re.sub(r"[ \t]{2,}", " ", text).strip()
    return text[:max_chars], page_count


class EngineState:
    """Thread-safe container for the loaded 3-Tier MoE engine, planner, memory, and KV-cache."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.gguf_path = Path(args.gguf)
        self.model_name = self.gguf_path.stem
        self.memory = LongTermMemory(Path(args.memory_file))
        self.chat_history = ChatHistoryStore(CHAT_HISTORY_PATH)
        self.active_chat_id: Optional[str] = None
        self.loaded_chat_context: str = ""
        self.profile_path = Path(args.profile_file)

        self.model: Optional[Qwen3MoeTieredModel] = None
        self.planner: Optional[CPUExpertPlanner] = None
        self.kv_cache: Optional[Qwen3KVCache] = None
        self.is_first_turn: bool = True
        self.session_turns: List[Tuple[str, str]] = []

        # Quad backend state: "moe" (custom 3-Tier Qwen3MoE) | "ollama" | "llamacpp" (llama-server.exe) | "cloud"
        self.backend: str = "moe"
        self.ollama_model: Optional[str] = None
        self.cloud_provider: Optional[str] = None
        self.cloud_model: Optional[str] = None
        self.supports_vision: bool = False
        self.ollama_messages: List[Dict[str, Any]] = []
        self.server_port: int = int(getattr(args, "port", 7860) or 7860)
        self.api_hub = ApiHubStore(API_KEYS_PATH)
        self.tunnel = PublicTunnelManager(ROOT_DIR / "bin")
        self._ollama_exe: Optional[str] = _find_ollama_exe()
        self._ollama_proc: Optional[subprocess.Popen] = None
        self._ollama_lock = threading.Lock()
        self._ollama_models_cache: List[Dict[str, Any]] = []
        self._ollama_vision_cache: Dict[str, Tuple[bool, str]] = {}
        self._ollama_last_probe: float = 0.0
        self._llamacpp_exe: Optional[str] = _find_llama_server_exe()
        self._llamacpp_proc: Optional[subprocess.Popen] = None
        self._llamacpp_port: Optional[int] = None
        self._llamacpp_mmproj: Optional[Path] = None
        self._llamacpp_log_tail: List[str] = []
        self._sd_exe: Optional[str] = _find_sd_cli_exe()
        self._sd_proc: Optional[subprocess.Popen] = None
        self._selected_image_model: Optional[Path] = None

        self.status: str = "loading"  # "loading" | "ready" | "generating" | "error"
        self.error_msg: Optional[str] = None
        self._version_lock = threading.Lock()
        self._status_version: int = 1
        self._models_version: int = 1

        self.gen_lock = threading.Lock()
        self.stop_event = threading.Event()
        self._work_queue: "queue.Queue[Optional[tuple]]" = queue.Queue()
        self._closed = False

        # Settings, UI prefs (server-persisted in ui_prefs.json) & Auto-Optimization state
        self.ui_prefs_path = UI_PREFS_PATH
        self.auto_optimize: bool = (args.hot_experts is None and args.warm_experts is None)
        self.opt_preset: str = "balanced"
        self.vram_headroom_gb: float = 0.65
        self.ram_headroom_gb: float = 1.00
        self.max_hot_cap: Optional[int] = args.hot_experts
        self.max_warm_cap: Optional[int] = args.warm_experts
        self.lookahead: bool = True
        self.top_p: float = 0.8
        self.top_k: int = 20
        self.repetition_penalty: float = 1.05
        self.system_prompt: str = "You are a helpful AI assistant."
        # Calmer defaults for non-technical users (saved in ui_prefs.json when changed)
        self.show_planner: bool = False
        self.show_telemetry: bool = False
        self.sidebar_collapsed: bool = False
        self.default_max_tokens: int = 300
        self.default_temperature: float = 0.7
        self._load_ui_prefs()

        # Model installer & persistent queue state
        self.download_cancel = threading.Event()
        self.download_lock = threading.Lock()
        self.download_queue_path = DOWNLOAD_QUEUE_PATH
        self.download_queue: List[Dict[str, Any]] = []
        self.download_state: Dict[str, Any] = {
            "active": False,
            "status": "idle",
            "id": None,
            "filename": None,
            "url": None,
            "dest_kind": "chat",
            "downloaded_bytes": 0,
            "total_bytes": 0,
            "pct": 0.0,
            "speed_mbs": 0.0,
            "eta_min": 0.0,
            "error": None,
            "error_recoverable": True,
            "error_detail": None,
        }
        self._load_download_queue()
        self._restore_paused_download()
        if self._ollama_exe:
            threading.Thread(target=self._discover_ollama_bg, daemon=True, name="ollama-discover").start()

    def _ensure_ollama_running(self, wait_s: float = 10.0) -> bool:
        if _ollama_is_up():
            return True
        if not self._ollama_exe:
            self._ollama_exe = _find_ollama_exe()
        if not self._ollama_exe:
            return False
        with self._ollama_lock:
            if _ollama_is_up():
                return True
            try:
                creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                self._ollama_proc = subprocess.Popen(
                    [self._ollama_exe, "serve"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=creation_flags,
                )
            except Exception:
                return False
        deadline = time.time() + wait_s
        while time.time() < deadline:
            if _ollama_is_up(timeout=0.6):
                return True
            time.sleep(0.35)
        return False

    def _ollama_model_caps(self, name: str, digest: str = "") -> Tuple[bool, str]:
        cache_key = f"{name}:{digest}"
        cached = self._ollama_vision_cache.get(cache_key)
        if cached is not None:
            return cached
        has_vision = False
        arch = "ollama"
        try:
            info = _ollama_http_json("POST", "/api/show", {"name": name}, timeout=5.0)
            caps = [str(c).lower() for c in (info.get("capabilities") or [])]
            has_vision = "vision" in caps
            details = info.get("model_info") or {}
            if isinstance(details, dict):
                raw_arch = details.get("general.architecture")
                if raw_arch:
                    arch = str(raw_arch).strip().lower()
            if not has_vision and any(k in name.lower() for k in ("-vl", "vl:", "llava", "moondream", "minicpm-v", "gemma3", "qwen3.5")):
                if info.get("projector_info"):
                    has_vision = True
        except Exception:
            pass
        result = (has_vision, arch)
        self._ollama_vision_cache[cache_key] = result
        return result

    def _refresh_ollama_models(self, auto_start: bool = False, max_age_s: float = 15.0) -> List[Dict[str, Any]]:
        now = time.time()
        if not auto_start and (now - self._ollama_last_probe) < max_age_s:
            return list(self._ollama_models_cache)
        self._ollama_last_probe = now
        if auto_start and not self._ensure_ollama_running():
            return list(self._ollama_models_cache)
        if not _ollama_is_up(timeout=0.5):
            return list(self._ollama_models_cache)
        out: List[Dict[str, Any]] = []
        try:
            tags = _ollama_http_json("GET", "/api/tags", timeout=3.0)
            for m in tags.get("models") or []:
                mname = str(m.get("name") or "").strip()
                if not mname:
                    continue
                digest = str(m.get("digest") or "")[:16]
                has_vision, arch = self._ollama_model_caps(mname, digest)
                out.append({
                    "filename": mname,
                    "path": f"{OLLAMA_PREFIX}{mname}",
                    "backend": "ollama",
                    "size_gb": round(float(m.get("size") or 0) / (1024 ** 3), 2),
                    "active": (self.backend == "ollama" and self.ollama_model == mname),
                    "is_mmproj": False,
                    "arch": arch,
                    "vision": has_vision,
                    "supported": True,
                })
        except Exception:
            return list(self._ollama_models_cache)
        changed = (
            [(x["path"], x["vision"]) for x in out]
            != [(x["path"], x["vision"]) for x in self._ollama_models_cache]
        )
        self._ollama_models_cache = out
        if changed:
            self._bump_models_version()
        return list(out)

    def _discover_ollama_bg(self):
        try:
            if not self._ensure_ollama_running(wait_s=8.0):
                return
            self._refresh_ollama_models(auto_start=False, max_age_s=0.0)
        except Exception:
            pass

    def _ollama_unload_model(self, model_name: Optional[str]):
        if not model_name or not _ollama_is_up(timeout=0.8):
            return
        try:
            _ollama_http_json(
                "POST",
                "/api/generate",
                {"model": model_name, "keep_alive": 0},
                timeout=6.0,
            )
        except Exception:
            pass

    def _bump_status_version(self) -> int:
        with self._version_lock:
            self._status_version += 1
            return self._status_version

    def _bump_models_version(self) -> int:
        with self._version_lock:
            self._models_version += 1
            return self._models_version

    def get_status_version(self) -> int:
        with self._version_lock:
            return self._status_version

    def get_models_version(self) -> int:
        with self._version_lock:
            return self._models_version

    def _load_ui_prefs(self):
        if not self.ui_prefs_path.exists():
            return
        try:
            data = json.loads(self.ui_prefs_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return
            if "show_planner" in data:
                self.show_planner = bool(data["show_planner"])
            if "show_telemetry" in data:
                self.show_telemetry = bool(data["show_telemetry"])
            if "sidebar_collapsed" in data:
                self.sidebar_collapsed = bool(data["sidebar_collapsed"])
            if "max_tokens" in data:
                self.default_max_tokens = max(32, min(4096, int(data["max_tokens"])))
            if "temperature" in data:
                self.default_temperature = max(0.0, min(2.0, float(data["temperature"])))
            if "opt_preset" in data and str(data["opt_preset"]) in OPT_PRESETS:
                self.opt_preset = str(data["opt_preset"])
                preset = OPT_PRESETS[self.opt_preset]
                self.vram_headroom_gb = preset["vram_headroom_gb"]
                self.ram_headroom_gb = preset["ram_headroom_gb"]
            if "lookahead" in data:
                self.lookahead = bool(data["lookahead"])
            if "top_p" in data:
                self.top_p = max(0.05, min(1.0, float(data["top_p"])))
            if "top_k" in data:
                self.top_k = max(0, min(200, int(data["top_k"])))
            if "repetition_penalty" in data:
                self.repetition_penalty = max(1.0, min(2.0, float(data["repetition_penalty"])))
            if "system_prompt" in data and str(data["system_prompt"]).strip():
                self.system_prompt = str(data["system_prompt"]).strip()
        except Exception:
            pass

    def _save_ui_prefs(self):
        try:
            payload = {
                "schema_version": 1,
                "show_planner": self.show_planner,
                "show_telemetry": self.show_telemetry,
                "sidebar_collapsed": self.sidebar_collapsed,
                "max_tokens": self.default_max_tokens,
                "temperature": self.default_temperature,
                "opt_preset": self.opt_preset,
                "lookahead": self.lookahead,
                "top_p": self.top_p,
                "top_k": self.top_k,
                "repetition_penalty": self.repetition_penalty,
                "system_prompt": self.system_prompt,
            }
            _atomic_write_json(self.ui_prefs_path, payload, keep_bak=True)
        except Exception:
            pass

    def _load_download_queue(self):
        if not self.download_queue_path.exists():
            return
        try:
            raw = json.loads(self.download_queue_path.read_text(encoding="utf-8"))
            items = raw.get("items", []) if isinstance(raw, dict) else []
            if isinstance(items, list):
                self.download_queue = [it for it in items if isinstance(it, dict) and it.get("filename") and it.get("url")]
        except Exception:
            self.download_queue = []

    def _save_download_queue(self):
        try:
            _atomic_write_json(
                self.download_queue_path,
                {"schema_version": 1, "items": list(self.download_queue)},
                keep_bak=True,
            )
        except Exception:
            pass

    def remove_from_download_queue(self, queue_id_or_name: str) -> Tuple[bool, str]:
        needle = str(queue_id_or_name or "").strip()
        if not needle:
            return False, "Queue id or filename is required."
        removed_name = None
        with self.download_lock:
            kept = []
            for it in self.download_queue:
                if removed_name is None and (it.get("queue_id") == needle or it.get("filename") == needle):
                    removed_name = it.get("filename")
                    continue
                kept.append(it)
            if removed_name is None:
                return False, "Item not found in download queue."
            self.download_queue = kept
            self._save_download_queue()
            self._bump_models_version()
        return True, f"Removed {removed_name} from download queue."

    def clear_download_queue(self) -> Dict[str, Any]:
        with self.download_lock:
            count = len(self.download_queue)
            self.download_queue = []
            self._save_download_queue()
            self._bump_models_version()
        return {"ok": True, "cleared": count}

    def _pop_and_start_next_queued_download(self):
        next_item = None
        with self.download_lock:
            if self.download_state.get("active") or not self.download_queue:
                return
            next_item = self.download_queue.pop(0)
            self._save_download_queue()
            self._bump_models_version()
        if next_item:
            qid = next_item.get("id")
            dest_kind = next_item.get("dest_kind") or "chat"
            self.start_model_install(
                quant=qid if (qid and qid != "custom" and dest_kind == "chat") else None,
                image_preset=qid if (qid and qid != "custom" and dest_kind == "image") else None,
                url=next_item.get("url"),
                filename=next_item.get("filename"),
                _from_queue=True,
                _preverified_arch=next_item.get("verified_arch"),
            )

    def _read_part_meta(self, part_path: Path) -> Dict[str, Any]:
        base_name = part_path.name[:-5]
        parent_dir = part_path.parent
        cat_match = next((c for c in (MODEL_CATALOG + IMAGE_MODEL_CATALOG) if c["filename"] == base_name), None)
        meta_file = parent_dir / (part_path.name + ".json")
        url_file = parent_dir / (part_path.name + ".url")
        meta: Dict[str, Any] = {}
        if meta_file.exists():
            try:
                loaded = json.loads(meta_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    meta = loaded
            except Exception:
                meta = {}
        saved_url = meta.get("url")
        if not saved_url and url_file.exists():
            try:
                saved_url = url_file.read_text(encoding="utf-8").strip() or None
            except Exception:
                saved_url = None
        dl_bytes = part_path.stat().st_size if part_path.exists() else 0
        total_bytes = int(meta.get("total_bytes") or 0)
        if total_bytes <= 0 and cat_match and cat_match.get("size_gb"):
            total_bytes = int(float(cat_match["size_gb"]) * (1024 ** 3))
        pct = round(min(99.9, (dl_bytes / total_bytes) * 100.0), 1) if total_bytes > 0 else 0.0
        is_img = (parent_dir.resolve() == IMAGE_MODELS_DIR.resolve()) or any(c["filename"] == base_name for c in IMAGE_MODEL_CATALOG)
        return {
            "filename": base_name,
            "part_name": part_path.name,
            "dest_kind": meta.get("dest_kind") or ("image" if is_img else "chat"),
            "id": meta.get("id") or (cat_match["id"] if cat_match else "custom"),
            "quant": cat_match["id"] if (cat_match and not is_img) else None,
            "image_preset": cat_match["id"] if (cat_match and is_img) else None,
            "url": saved_url or (cat_match["url"] if cat_match else None),
            "downloaded_bytes": dl_bytes,
            "total_bytes": total_bytes,
            "size_gb": round(dl_bytes / (1024 ** 3), 2),
            "total_gb": round(total_bytes / (1024 ** 3), 2) if total_bytes > 0 else 0.0,
            "pct": pct,
        }

    def _write_part_meta(self, filename: str, target_id: str, url: str, total_bytes: int = 0, dest_dir: Path = DEFAULT_30B_DIR, dest_kind: str = "chat"):
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
            meta = {"schema_version": 1, "id": target_id, "filename": filename, "url": url, "total_bytes": int(total_bytes or 0), "dest_kind": dest_kind}
            _atomic_write_json(dest_dir / (filename + ".part.json"), meta, keep_bak=False)
            (dest_dir / (filename + ".part.url")).write_text(url, encoding="utf-8")
        except Exception:
            pass

    def _cleanup_part_meta(self, filename: str, dest_dir: Path = DEFAULT_30B_DIR):
        for d in {dest_dir, DEFAULT_30B_DIR, IMAGE_MODELS_DIR}:
            for suffix in (".part.json", ".part.url"):
                p = d / (filename + suffix)
                if p.exists():
                    try:
                        p.unlink()
                    except Exception:
                        pass

    def _restore_paused_download(self):
        parts: List[Path] = []
        for d in (DEFAULT_30B_DIR, IMAGE_MODELS_DIR):
            if d.exists():
                parts.extend(d.glob("*.gguf.part"))
                parts.extend(d.glob("*.safetensors.part"))
        parts.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        if not parts:
            return
        meta = self._read_part_meta(parts[0])
        self.download_state = {
            "active": False,
            "status": "paused",
            "id": meta["id"],
            "filename": meta["filename"],
            "url": meta["url"],
            "dest_kind": meta.get("dest_kind") or "chat",
            "downloaded_bytes": meta["downloaded_bytes"],
            "total_bytes": meta["total_bytes"],
            "pct": meta["pct"],
            "speed_mbs": 0.0,
            "eta_min": 0.0,
            "error": None,
            "error_recoverable": True,
            "error_detail": None,
        }

    def start_loader(self):
        t = threading.Thread(target=self._worker_loop, name="engine-worker", daemon=True)
        t.start()

    def _worker_loop(self):
        self._load_model()
        while True:
            item = self._work_queue.get()
            if item is None:
                break
            kind = item[0]
            if kind == "chat":
                _, prompt, display_text, attachments_meta, max_tokens, temperature, request_id, evt_q = item
                try:
                    self._run_chat_job(prompt, display_text, attachments_meta, max_tokens, temperature, request_id, evt_q)
                finally:
                    evt_q.put(None)
            elif kind == "switch_model":
                _, new_path, done_ev, result_box = item
                try:
                    self._switch_model_worker(str(new_path))
                    result_box["ok"] = True
                except Exception as exc:
                    result_box["ok"] = False
                    result_box["error"] = f"{type(exc).__name__}: {exc}"
                finally:
                    done_ev.set()

    def _switch_model_worker(self, target: str):
        target_str = str(target or "").strip()
        if is_cloud_target(target_str):
            provider, c_model = parse_cloud_target(target_str)
            if not provider or not c_model:
                raise ValueError("Cloud model ID is required.")
            key = self.api_hub.get_provider_key(provider)
            if not key:
                raise ValueError(f"No API key configured for {provider.title()}. Open Settings -> API & Remote Hub first.")
            with self.gen_lock:
                self.status = "loading"
                self.error_msg = None
                self._bump_status_version()
                try:
                    if self.model is not None:
                        try:
                            self.memory.record_turns_summary(self.session_turns)
                        except Exception:
                            pass
                        try:
                            self.model.close()
                        except Exception:
                            pass
                        self.model = None
                        self.planner = None
                        self.kv_cache = None
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    if self.backend == "ollama" and self.ollama_model:
                        self._ollama_unload_model(self.ollama_model)
                        self.ollama_model = None
                    self._stop_sd_proc()
                    self._stop_llamacpp_server()
                    self.backend = "cloud"
                    self.cloud_provider = provider
                    self.cloud_model = c_model
                    p_lbl = {"gemini": "Gemini", "claude": "Claude", "openai": "OpenAI"}.get(provider, provider.title())
                    self.model_name = f"{p_lbl} · {c_model}"
                    self.supports_vision = not c_model.lower().startswith(("o1-mini", "o3-mini"))
                    self.ollama_messages.clear()
                    self.is_first_turn = True
                    self.status = "ready"
                    self.error_msg = None
                    self._bump_status_version()
                    self._bump_models_version()
                    print(f"[WebUI] Cloud API model ready: {provider}:{c_model} (vision={self.supports_vision})")
                except Exception as exc:
                    self.status = "error"
                    self.error_msg = f"{type(exc).__name__}: {exc}"
                    self._bump_status_version()
                    self._bump_models_version()
                    raise
            return

        if _is_ollama_target(target_str):
            ollama_name = _ollama_model_name(target_str)
            if not ollama_name:
                raise ValueError("Ollama model name is required.")
            with self.gen_lock:
                self.status = "loading"
                self.error_msg = None
                self._bump_status_version()
                try:
                    if not self._ensure_ollama_running(wait_s=12.0):
                        raise RuntimeError("Ollama server could not be started on 127.0.0.1:11434.")
                    models = self._refresh_ollama_models(auto_start=False, max_age_s=0.0)
                    match = next((m for m in models if m["filename"] == ollama_name), None)
                    if match is None:
                        raise FileNotFoundError(f"Ollama model '{ollama_name}' is not installed.")
                    # Unload 3-Tier MoE CUDA model first so RTX 3050 has full VRAM for vision model
                    if self.model is not None:
                        try:
                            self.memory.record_turns_summary(self.session_turns)
                        except Exception:
                            pass
                        try:
                            self.model.close()
                        except Exception:
                            pass
                        self.model = None
                        self.planner = None
                        self.kv_cache = None
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    if self.backend == "ollama" and self.ollama_model and self.ollama_model != ollama_name:
                        self._ollama_unload_model(self.ollama_model)
                    self._stop_sd_proc()
                    self._stop_llamacpp_server()
                    self.backend = "ollama"
                    self.ollama_model = ollama_name
                    self.model_name = ollama_name
                    self.supports_vision = bool(match.get("vision", False))
                    self.ollama_messages.clear()
                    self.is_first_turn = True
                    self.status = "ready"
                    self.error_msg = None
                    self._bump_status_version()
                    self._bump_models_version()
                    print(f"[WebUI] Ollama model ready: {ollama_name} (vision={self.supports_vision})")
                except Exception as exc:
                    self.status = "error"
                    self.error_msg = f"{type(exc).__name__}: {exc}"
                    self._bump_status_version()
                    self._bump_models_version()
                    print(f"[WebUI] Ollama switch failed: {self.error_msg}")
                    raise
            return

        new_path = Path(target_str)
        ok, arch, err_msg = _validate_switch_target(new_path)
        if not ok:
            if not new_path.exists():
                raise FileNotFoundError(err_msg)
            raise ValueError(err_msg)
        with self.gen_lock:
            self.status = "loading"
            self.error_msg = None
            self._bump_status_version()
            if self.backend == "ollama" and self.ollama_model:
                self._ollama_unload_model(self.ollama_model)
                self.ollama_model = None
                self.ollama_messages.clear()
            self._stop_sd_proc()
            self._stop_llamacpp_server()
            if self.model is not None:
                try:
                    self.memory.record_turns_summary(self.session_turns)
                except Exception:
                    pass
                try:
                    self.model.close()
                except Exception:
                    pass
                self.model = None
                self.planner = None
                self.kv_cache = None
                self.session_turns.clear()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            self.gguf_path = new_path
            self.model_name = new_path.stem
            if arch not in SUPPORTED_GGUF_ARCHS:
                # Route non-qwen3moe GGUFs (qwen3vl, gemma3, llama, etc.) to llama-server.exe
                mmproj = _find_matching_mmproj(new_path)
                try:
                    self._start_llamacpp_server(new_path, mmproj)
                    self.backend = "llamacpp"
                    self.supports_vision = (mmproj is not None)
                    self.ollama_messages.clear()
                    self.is_first_turn = True
                    self.status = "ready"
                    self.error_msg = None
                    self._bump_status_version()
                    self._bump_models_version()
                    print(f"[WebUI] llama.cpp ready: {new_path.name} (vision={self.supports_vision}, mmproj={mmproj.name if mmproj else None})")
                except Exception as exc:
                    self.status = "error"
                    self.error_msg = f"{type(exc).__name__}: {exc}"
                    self._bump_status_version()
                    self._bump_models_version()
                    print(f"[WebUI] llama.cpp switch failed: {self.error_msg}")
                    raise
                return

            self.backend = "moe"
            self.supports_vision = False
            try:
                model = Qwen3MoeTieredModel(
                    gguf_path=new_path,
                    hot_experts=self.max_hot_cap or 2000,
                    warm_experts=self.max_warm_cap or 2000,
                    prewarm=self.args.preload,
                )
                planner = CPUExpertPlanner(
                    num_layers=model.cfg.num_layers,
                    num_experts=model.cfg.num_experts,
                    expert_mb=model.store.expert_mb,
                    profile_path=self.profile_path,
                    max_hot_cap=self.max_hot_cap,
                    max_warm_cap=self.max_warm_cap,
                    vram_safety_headroom_gb=self.vram_headroom_gb,
                    ram_safety_headroom_gb=self.ram_headroom_gb,
                )
                model.store.enable_lookahead = self.lookahead
                self.model = model
                self.planner = planner
                self.kv_cache = Qwen3KVCache(model.cfg.num_layers)
                self.is_first_turn = True
                self.status = "ready"
                self.error_msg = None
                self._bump_status_version()
                self._bump_models_version()
            except Exception as exc:
                self.status = "error"
                self.error_msg = f"{type(exc).__name__}: {exc}"
                self._bump_status_version()
                self._bump_models_version()
                print(f"[WebUI] Model switch failed: {self.error_msg}")
                raise

    def _stop_llamacpp_server(self):
        proc = self._llamacpp_proc
        self._llamacpp_proc = None
        self._llamacpp_port = None
        self._llamacpp_mmproj = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def _start_llamacpp_server(self, model_path: Path, mmproj_path: Optional[Path]) -> int:
        exe = self._llamacpp_exe or _find_llama_server_exe()
        if not exe:
            raise RuntimeError("llama-server.exe not found in bin/llama_cpp/ or PATH.")
        self._llamacpp_exe = exe
        self._stop_sd_proc()
        self._stop_llamacpp_server()
        port = find_free_port(preferred=8081, host="127.0.0.1")
        cmd = [
            exe,
            "-m", str(model_path),
            "--host", "127.0.0.1",
            "--port", str(port),
            "-c", "4096",
            "--jinja",
            "--no-webui",
        ]
        if mmproj_path is not None and mmproj_path.exists():
            cmd.extend(["--mmproj", str(mmproj_path)])
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._llamacpp_log_tail = []
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creation_flags,
        )
        self._llamacpp_proc = proc
        self._llamacpp_port = port
        self._llamacpp_mmproj = mmproj_path

        def _drain_logs(p: subprocess.Popen):
            try:
                assert p.stdout is not None
                for ln in p.stdout:
                    s = ln.rstrip()
                    if s:
                        self._llamacpp_log_tail.append(s)
                        if len(self._llamacpp_log_tail) > 40:
                            self._llamacpp_log_tail.pop(0)
            except Exception:
                pass

        threading.Thread(target=_drain_logs, args=(proc,), daemon=True, name="llamacpp-log").start()

        deadline = time.time() + 120.0
        while time.time() < deadline:
            if proc.poll() is not None:
                tail = "\n".join(self._llamacpp_log_tail[-12:])
                self._stop_llamacpp_server()
                raise RuntimeError(f"llama-server exited early (code {proc.returncode}).\n{tail}".strip())
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.5) as resp:
                    if resp.status == 200:
                        return port
            except Exception:
                pass
            time.sleep(0.5)

        tail = "\n".join(self._llamacpp_log_tail[-12:])
        self._stop_sd_proc()
        self._stop_llamacpp_server()
        raise RuntimeError(f"llama-server did not become ready within 120s.\n{tail}".strip())

    def _run_llamacpp_chat_job(
        self,
        prompt: str,
        display_text: str,
        attachments_meta: List[Dict[str, Any]],
        max_tokens: int,
        temperature: float,
        _emit,
    ):
        port = self._llamacpp_port
        if not port or self._llamacpp_proc is None or self._llamacpp_proc.poll() is not None:
            raise RuntimeError("llama-server is not running. Click Load on the model again.")

        image_urls: List[str] = []
        for att in attachments_meta:
            if isinstance(att, dict) and att.get("kind") == "image":
                data_url = _load_attachment_image_data_url(att)
                if data_url:
                    image_urls.append(data_url)

        if image_urls and not self.supports_vision:
            _emit({
                "type": "notice",
                "text": f"{self.model_name} has no matching mmproj vision projector; sending text only.",
            })
            image_urls = []

        new_facts = self.memory.extract_and_store(display_text or prompt)
        if new_facts:
            _emit({"type": "memory_saved", "facts": new_facts})

        base_prompt = _augment_system_prompt_for_diagrams(self.system_prompt, display_text or prompt)
        if self.is_first_turn and self.loaded_chat_context:
            base_prompt = f"{base_prompt}\n\nEarlier messages in this conversation (for continuity):\n{self.loaded_chat_context}"
        system_prompt = self.memory.build_system_prompt(base_prompt=base_prompt)
        effective_max_tokens = max(int(max_tokens), 1200) if _wants_visual_diagram(display_text or prompt) else int(max_tokens)

        messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        messages.extend(self.ollama_messages[-12:])
        if image_urls:
            content_parts: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
            for url in image_urls:
                content_parts.append({"type": "image_url", "image_url": {"url": url}})
            messages.append({"role": "user", "content": content_parts})
        else:
            messages.append({"role": "user", "content": prompt})

        payload: Dict[str, Any] = {
            "messages": messages,
            "stream": True,
            "max_tokens": effective_max_tokens,
            "temperature": float(temperature),
            "top_p": float(self.top_p),
            "top_k": int(self.top_k),
            "repeat_penalty": float(self.repetition_penalty),
        }

        _emit({"type": "phase", "phase": "thinking_prefill"})
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t_start = time.perf_counter()
        t_first = None
        reply_chunks: List[str] = []
        decode_tokens = 0
        prompt_tokens = 0
        prefill_ms = 0.0
        decode_ms = 0.0
        stopped = False
        sent_prefill_phase = False

        with urllib.request.urlopen(req, timeout=300) as resp:
            for raw_line in resp:
                if self.stop_event.is_set():
                    stopped = True
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    chunk = json.loads(body)
                except Exception:
                    continue
                if chunk.get("error"):
                    err_obj = chunk["error"]
                    raise RuntimeError(err_obj.get("message", str(err_obj)) if isinstance(err_obj, dict) else str(err_obj))
                timings = chunk.get("timings")
                if isinstance(timings, dict):
                    if timings.get("prompt_n") is not None:
                        prompt_tokens = int(timings["prompt_n"])
                    if timings.get("prompt_ms") is not None:
                        prefill_ms = float(timings["prompt_ms"])
                    if timings.get("predicted_n") is not None:
                        decode_tokens = int(timings["predicted_n"])
                    if timings.get("predicted_ms") is not None:
                        decode_ms = float(timings["predicted_ms"])
                choices = chunk.get("choices") or []
                delta = ""
                if choices:
                    d_obj = choices[0].get("delta") or {}
                    delta = str(d_obj.get("content") or "")
                now = time.perf_counter()
                if not sent_prefill_phase and delta:
                    sent_prefill_phase = True
                    t_first = now
                    prefill_ms = prefill_ms or (now - t_start) * 1000.0
                    _emit({
                        "type": "phase",
                        "phase": "prefill",
                        "prefill_ms": round(prefill_ms, 1),
                        "prompt_tokens": prompt_tokens,
                        "context_tokens": prompt_tokens,
                    })
                if delta:
                    reply_chunks.append(delta)
                    decode_tokens += 1 if not isinstance(timings, dict) else 0
                    live_decode_ms = max(1.0, (now - (t_first or t_start)) * 1000.0)
                    tps = (decode_tokens / (live_decode_ms / 1000.0)) if decode_tokens > 0 else 0.0
                    _emit({
                        "type": "token",
                        "text": delta,
                        "decode_tokens": decode_tokens,
                        "decode_ms": round(live_decode_ms, 1),
                        "tps": round(tps, 2),
                        "context_tokens": prompt_tokens + decode_tokens,
                    })

        reply = "".join(reply_chunks)
        if not decode_ms and t_first is not None:
            decode_ms = max(1.0, (time.perf_counter() - t_first) * 1000.0)
        tps = (decode_tokens / (decode_ms / 1000.0)) if decode_ms > 0 and decode_tokens > 0 else 0.0
        self.session_turns.append((display_text or prompt, reply))
        self.ollama_messages.append({"role": "user", "content": prompt})
        self.ollama_messages.append({"role": "assistant", "content": reply})
        if len(self.ollama_messages) > 24:
            self.ollama_messages = self.ollama_messages[-24:]
        self.is_first_turn = False
        self.loaded_chat_context = ""

        free_v, total_v = get_gpu_vram_gb()
        telemetry_payload = {
            "prefill_ms": round(prefill_ms, 1),
            "decode_ms": round(decode_ms, 1),
            "decode_tokens": decode_tokens,
            "prompt_tokens": prompt_tokens,
            "context_tokens": prompt_tokens + decode_tokens,
            "tps": round(tps, 2),
            "vram_alloc_gb": round(max(0.0, total_v - free_v), 2),
            "vram_peak_gb": round(max(0.0, total_v - free_v), 2),
            "tiers": None,
            "cache": {
                "hot_hits": 0, "warm_hits": 0, "cold_misses": 0,
                "hot_pct": 0.0, "warm_pct": 0.0, "cold_pct": 0.0,
                "cpu_avx_hits": 0, "prefetch_hits": 0,
            },
            "backend": "llamacpp",
            "images_sent": len(image_urls),
        }
        plan_info_payload = {
            "category": "vision" if image_urls else "llamacpp",
            "sub_branch": "vision" if image_urls else "llamacpp",
            "complexity": "auto",
            "staged_hot": 0,
            "staged_warm": 0,
            "plan_ms": 0.0,
        }
        saved_chat = self.chat_history.append_turn(
            chat_id=self.active_chat_id,
            user_display=display_text,
            user_prompt=prompt,
            assistant_reply=reply,
            attachments_meta=attachments_meta,
            plan_info=plan_info_payload,
            telemetry=telemetry_payload,
            memory_saved=new_facts,
            stopped=stopped,
        )
        self.active_chat_id = saved_chat["id"]
        self._bump_status_version()
        _emit({
            "type": "done",
            "stopped": stopped,
            "reply": reply,
            "chat_id": saved_chat["id"],
            "chat_title": saved_chat["title"],
            "telemetry": telemetry_payload,
        })


    def _run_ollama_chat_job(
        self,
        prompt: str,
        display_text: str,
        attachments_meta: List[Dict[str, Any]],
        max_tokens: int,
        temperature: float,
        _emit,
    ):
        ollama_name = self.ollama_model or ""
        if not ollama_name:
            raise RuntimeError("No Ollama model is currently active.")
        if not self._ensure_ollama_running(wait_s=10.0):
            raise RuntimeError("Ollama server is not running on 127.0.0.1:11434.")

        images_b64: List[str] = []
        for att in attachments_meta:
            if isinstance(att, dict) and att.get("kind") == "image":
                b64 = _load_attachment_image_b64(att)
                if b64:
                    images_b64.append(b64)

        if images_b64 and not self.supports_vision:
            _emit({
                "type": "notice",
                "text": f"{ollama_name} does not advertise vision support; sending text only.",
            })
            images_b64 = []

        new_facts = self.memory.extract_and_store(display_text or prompt)
        if new_facts:
            _emit({"type": "memory_saved", "facts": new_facts})

        base_prompt = _augment_system_prompt_for_diagrams(self.system_prompt, display_text or prompt)
        if self.is_first_turn and self.loaded_chat_context:
            base_prompt = f"{base_prompt}\n\nEarlier messages in this conversation (for continuity):\n{self.loaded_chat_context}"
        system_prompt = self.memory.build_system_prompt(base_prompt=base_prompt)
        effective_max_tokens = max(int(max_tokens), 1200) if _wants_visual_diagram(display_text or prompt) else int(max_tokens)

        messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        messages.extend(self.ollama_messages[-12:])
        user_msg: Dict[str, Any] = {"role": "user", "content": prompt}
        if images_b64:
            user_msg["images"] = images_b64
        messages.append(user_msg)

        payload: Dict[str, Any] = {
            "model": ollama_name,
            "messages": messages,
            "stream": True,
            "think": False,
            "keep_alive": "10m",
            "options": {
                "temperature": float(temperature),
                "num_predict": effective_max_tokens,
                "top_p": float(self.top_p),
                "top_k": int(self.top_k),
                "repeat_penalty": float(self.repetition_penalty),
            },
        }

        _emit({"type": "phase", "phase": "thinking_prefill"})
        req = urllib.request.Request(
            f"{OLLAMA_BASE_URL}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t_start = time.perf_counter()
        t_first = None
        reply_chunks: List[str] = []
        decode_tokens = 0
        prompt_tokens = 0
        prefill_ms = 0.0
        decode_ms = 0.0
        stopped = False
        sent_prefill_phase = False

        with urllib.request.urlopen(req, timeout=300) as resp:
            for raw_line in resp:
                if self.stop_event.is_set():
                    stopped = True
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except Exception:
                    continue
                if chunk.get("error"):
                    raise RuntimeError(str(chunk["error"]))
                msg = chunk.get("message") or {}
                delta = str(msg.get("content") or "")
                now = time.perf_counter()
                if not sent_prefill_phase and (delta or chunk.get("done")):
                    sent_prefill_phase = True
                    t_first = now
                    prefill_ms = (now - t_start) * 1000.0
                    _emit({
                        "type": "phase",
                        "phase": "prefill",
                        "prefill_ms": round(prefill_ms, 1),
                        "prompt_tokens": prompt_tokens,
                        "context_tokens": prompt_tokens,
                    })
                if delta:
                    reply_chunks.append(delta)
                    decode_tokens += 1
                    decode_ms = max(1.0, (now - (t_first or t_start)) * 1000.0)
                    tps = decode_tokens / (decode_ms / 1000.0)
                    _emit({
                        "type": "token",
                        "text": delta,
                        "decode_tokens": decode_tokens,
                        "decode_ms": round(decode_ms, 1),
                        "tps": round(tps, 2),
                        "context_tokens": prompt_tokens + decode_tokens,
                    })
                if chunk.get("done"):
                    if chunk.get("prompt_eval_count"):
                        prompt_tokens = int(chunk["prompt_eval_count"])
                    if chunk.get("eval_count"):
                        decode_tokens = int(chunk["eval_count"])
                    if chunk.get("prompt_eval_duration"):
                        prefill_ms = float(chunk["prompt_eval_duration"]) / 1e6
                    if chunk.get("eval_duration"):
                        decode_ms = float(chunk["eval_duration"]) / 1e6
                    break

        reply = "".join(reply_chunks)
        tps = (decode_tokens / (decode_ms / 1000.0)) if decode_ms > 0 and decode_tokens > 0 else 0.0
        self.session_turns.append((display_text or prompt, reply))
        self.ollama_messages.append({"role": "user", "content": prompt})
        self.ollama_messages.append({"role": "assistant", "content": reply})
        if len(self.ollama_messages) > 24:
            self.ollama_messages = self.ollama_messages[-24:]
        self.is_first_turn = False
        self.loaded_chat_context = ""

        free_v, total_v = get_gpu_vram_gb()
        telemetry_payload = {
            "prefill_ms": round(prefill_ms, 1),
            "decode_ms": round(decode_ms, 1),
            "decode_tokens": decode_tokens,
            "prompt_tokens": prompt_tokens,
            "context_tokens": prompt_tokens + decode_tokens,
            "tps": round(tps, 2),
            "vram_alloc_gb": round(max(0.0, total_v - free_v), 2),
            "vram_peak_gb": round(max(0.0, total_v - free_v), 2),
            "tiers": None,
            "cache": {
                "hot_hits": 0, "warm_hits": 0, "cold_misses": 0,
                "hot_pct": 0.0, "warm_pct": 0.0, "cold_pct": 0.0,
                "cpu_avx_hits": 0, "prefetch_hits": 0,
            },
            "backend": "ollama",
            "images_sent": len(images_b64),
        }
        plan_info_payload = {
            "category": "vision" if images_b64 else "ollama",
            "sub_branch": "vision" if images_b64 else "ollama",
            "complexity": "auto",
            "staged_hot": 0,
            "staged_warm": 0,
            "plan_ms": 0.0,
        }
        saved_chat = self.chat_history.append_turn(
            chat_id=self.active_chat_id,
            user_display=display_text,
            user_prompt=prompt,
            assistant_reply=reply,
            attachments_meta=attachments_meta,
            plan_info=plan_info_payload,
            telemetry=telemetry_payload,
            memory_saved=new_facts,
            stopped=stopped,
        )
        self.active_chat_id = saved_chat["id"]
        self._bump_status_version()
        _emit({
            "type": "done",
            "stopped": stopped,
            "reply": reply,
            "chat_id": saved_chat["id"],
            "chat_title": saved_chat["title"],
            "telemetry": telemetry_payload,
        })

    def _run_cloud_chat_job(
        self,
        prompt: str,
        display_text: str,
        attachments_meta: List[Dict[str, Any]],
        max_tokens: int,
        temperature: float,
        _emit,
    ):
        provider = self.cloud_provider or ""
        c_model = self.cloud_model or ""
        if not provider or not c_model:
            raise RuntimeError("No cloud model is currently selected.")
        api_key = self.api_hub.get_provider_key(provider)
        if not api_key:
            raise RuntimeError(f"No API key configured for {provider.title()}. Open Settings -> API & Remote Hub.")

        images: List[Tuple[str, str]] = []
        for att in attachments_meta:
            if isinstance(att, dict) and att.get("kind") == "image":
                data_url = _load_attachment_image_data_url(att)
                if data_url and ";base64," in data_url:
                    hdr, b64 = data_url.split(";base64,", 1)
                    mime = hdr[5:] if hdr.lower().startswith("data:") else "image/png"
                    images.append((mime, b64))

        if images and not self.supports_vision:
            _emit({
                "type": "notice",
                "text": f"{c_model} does not support image inputs; sending text only.",
            })
            images = []

        new_facts = self.memory.extract_and_store(display_text or prompt)
        if new_facts:
            _emit({"type": "memory_saved", "facts": new_facts})

        base_prompt = _augment_system_prompt_for_diagrams(self.system_prompt, display_text or prompt)
        if self.is_first_turn and self.loaded_chat_context:
            base_prompt = f"{base_prompt}\n\nEarlier messages in this conversation (for continuity):\n{self.loaded_chat_context}"
        system_prompt = self.memory.build_system_prompt(base_prompt=base_prompt)
        effective_max_tokens = max(int(max_tokens), 1400) if _wants_visual_diagram(display_text or prompt) else int(max_tokens)

        _emit({"type": "phase", "phase": "thinking_prefill"})
        t0 = time.perf_counter()
        first_token_t: Optional[float] = None
        reply_chunks: List[str] = []
        prompt_tokens = 0
        decode_tokens = 0
        stopped = False

        for delta, usage in stream_cloud_chat(
            provider=provider,
            model_id=c_model,
            api_key=api_key,
            base_url=self.api_hub.openai_base_url,
            system_prompt=system_prompt,
            history_messages=self.ollama_messages,
            user_prompt=prompt,
            images=images,
            max_tokens=effective_max_tokens,
            temperature=float(temperature),
            top_p=float(self.top_p),
            stop_event=self.stop_event,
        ):
            if self.stop_event.is_set():
                stopped = True
                break
            if usage:
                if usage.get("prompt_tokens"):
                    prompt_tokens = int(usage["prompt_tokens"])
                if usage.get("completion_tokens"):
                    decode_tokens = max(decode_tokens, int(usage["completion_tokens"]))
            if delta:
                now = time.perf_counter()
                if first_token_t is None:
                    first_token_t = now
                    _emit({
                        "type": "phase",
                        "phase": "prefill",
                        "prefill_ms": round((first_token_t - t0) * 1000.0, 1),
                        "prompt_tokens": prompt_tokens,
                        "context_tokens": prompt_tokens,
                    })
                reply_chunks.append(delta)
                decode_tokens += max(1, len(delta) // 4)
                decode_ms_so_far = max(1.0, (now - (first_token_t or t0)) * 1000.0)
                tps = decode_tokens / (decode_ms_so_far / 1000.0)
                _emit({
                    "type": "token",
                    "text": delta,
                    "decode_tokens": decode_tokens,
                    "decode_ms": round(decode_ms_so_far, 1),
                    "tps": round(tps, 2),
                    "context_tokens": prompt_tokens + decode_tokens,
                })

        if self.stop_event.is_set():
            stopped = True
        t_end = time.perf_counter()
        prefill_ms = ((first_token_t or t_end) - t0) * 1000.0
        decode_ms = max(0.0, (t_end - (first_token_t or t_end)) * 1000.0)
        reply = "".join(reply_chunks)
        tps = (decode_tokens / (decode_ms / 1000.0)) if decode_ms > 0 and decode_tokens > 0 else 0.0

        self.session_turns.append((display_text or prompt, reply))
        self.ollama_messages.append({"role": "user", "content": prompt})
        self.ollama_messages.append({"role": "assistant", "content": reply})
        if len(self.ollama_messages) > 24:
            self.ollama_messages = self.ollama_messages[-24:]
        self.is_first_turn = False
        self.loaded_chat_context = ""

        free_v, total_v = get_gpu_vram_gb()
        telemetry_payload = {
            "prefill_ms": round(prefill_ms, 1),
            "decode_ms": round(decode_ms, 1),
            "decode_tokens": decode_tokens,
            "prompt_tokens": prompt_tokens,
            "context_tokens": prompt_tokens + decode_tokens,
            "tps": round(tps, 2),
            "vram_alloc_gb": round(max(0.0, total_v - free_v), 2),
            "vram_peak_gb": round(max(0.0, total_v - free_v), 2),
            "tiers": None,
            "cache": {
                "hot_hits": 0, "warm_hits": 0, "cold_misses": 0,
                "hot_pct": 0.0, "warm_pct": 0.0, "cold_pct": 0.0,
                "cpu_avx_hits": 0, "prefetch_hits": 0,
            },
            "backend": f"cloud_{provider}",
            "images_sent": len(images),
        }
        plan_info_payload = {
            "category": "cloud",
            "sub_branch": provider,
            "complexity": c_model,
            "staged_hot": 0,
            "staged_warm": 0,
            "plan_ms": 0.0,
        }
        saved_chat = self.chat_history.append_turn(
            chat_id=self.active_chat_id,
            user_display=display_text,
            user_prompt=prompt,
            assistant_reply=reply,
            attachments_meta=attachments_meta,
            plan_info=plan_info_payload,
            telemetry=telemetry_payload,
            memory_saved=new_facts,
            stopped=stopped,
        )
        self.active_chat_id = saved_chat["id"]
        self._bump_status_version()
        _emit({
            "type": "done",
            "stopped": stopped,
            "reply": reply,
            "chat_id": saved_chat["id"],
            "chat_title": saved_chat["title"],
            "telemetry": telemetry_payload,
        })

    def get_api_hub_payload(self) -> Dict[str, Any]:
        lan_ip = get_lan_ip()
        port = self.server_port
        tun = self.tunnel.get_state()
        return {
            "providers": {
                "gemini": {
                    "configured": bool(self.api_hub.gemini_api_key),
                    "masked": mask_secret(self.api_hub.gemini_api_key),
                    "custom_model": self.api_hub.gemini_custom_model,
                },
                "claude": {
                    "configured": bool(self.api_hub.anthropic_api_key),
                    "masked": mask_secret(self.api_hub.anthropic_api_key),
                    "custom_model": self.api_hub.claude_custom_model,
                },
                "openai": {
                    "configured": bool(self.api_hub.openai_api_key),
                    "masked": mask_secret(self.api_hub.openai_api_key),
                    "base_url": self.api_hub.openai_base_url,
                    "custom_model": self.api_hub.openai_custom_model,
                    "discovered_models": list(self.api_hub.discovered_openai_models),
                },
            },
            "export": {
                "enabled": self.api_hub.export_enabled,
                "lan_enabled": self.api_hub.export_lan_enabled,
                "api_key": self.api_hub.export_api_key,
                "port": port,
                "local_v1_url": f"http://127.0.0.1:{port}/v1",
                "lan_ip": lan_ip,
                "lan_v1_url": f"http://{lan_ip}:{port}/v1",
                "active_model": self.model_name,
                "active_backend": self.backend,
                "image_model": (_find_active_image_model(self._selected_image_model).stem if _find_active_image_model(self._selected_image_model) else None),
                "tunnel": tun,
            },
        }

    def list_exported_v1_models(self) -> List[Dict[str, Any]]:
        created_ts = int(time.time())
        items = [
            {"id": "local-moe", "object": "model", "created": created_ts, "owned_by": "local-moe-studio"},
            {"id": self.model_name, "object": "model", "created": created_ts, "owned_by": "local-moe-studio"},
        ]
        img_m = _find_active_image_model(self._selected_image_model)
        if img_m is not None:
            items.append({"id": "local-image", "object": "model", "created": created_ts, "owned_by": "local-moe-studio"})
        dedup: List[Dict[str, Any]] = []
        seen = set()
        for it in items:
            if it["id"] not in seen:
                seen.add(it["id"])
                dedup.append(it)
        return dedup

    def stream_local_export_completion(
        self,
        messages: List[Any],
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.85,
    ):
        """Thread-safe stateless OpenAI `/v1/chat/completions` generator using a temporary KV cache
        so external API calls never touch or overwrite the host user's personal desktop chat."""
        sys_prompt, prior_turns, user_prompt, images = parse_openai_incoming_messages(
            messages,
            default_system=self.system_prompt,
        )
        if not self.gen_lock.acquire(timeout=60.0):
            raise TimeoutError("Host engine is busy with another generation. Try again shortly.")
        prev_status = self.status
        self.status = "generating"
        self._bump_status_version()
        local_stop = threading.Event()
        try:
            if self.backend == "moe":
                if self.model is None or self.planner is None:
                    raise RuntimeError("Local 3-Tier MoE model is still loading on host.")
                combined_prompt = user_prompt
                if prior_turns:
                    transcript = "\n".join(
                        f"{'User' if t['role'] == 'user' else 'Assistant'}: {t['content']}"
                        for t in prior_turns[-10:]
                        if t.get("content")
                    )
                    if transcript:
                        combined_prompt = f"Conversation so far:\n{transcript}\n\nUser: {user_prompt}"
                plan = self.planner.plan(
                    combined_prompt,
                    auto_budget=self.auto_optimize,
                    vram_headroom_gb=self.vram_headroom_gb,
                    ram_headroom_gb=self.ram_headroom_gb,
                )
                self.model.store.reconfigure_budgets(plan.hot_budget, plan.warm_budget)
                self.model.store.enable_lookahead = self.lookahead
                self.model.stage_plan(plan.hot_experts, plan.warm_experts)

                temp_kv = Qwen3KVCache(self.model.cfg.num_layers)
                decoder = StreamingTextDecoder(self.model.tokenizer)
                p_toks = 0
                c_toks = 0
                for tok_id, info in self.model.stream_chat_turn(
                    prompt=combined_prompt,
                    kv_cache=temp_kv,
                    system_prompt=sys_prompt,
                    is_first_turn=True,
                    max_new_tokens=max(1, min(4096, int(max_tokens))),
                    temperature=float(temperature),
                    top_p=float(top_p),
                    top_k=self.top_k,
                    repetition_penalty=self.repetition_penalty,
                ):
                    if info["phase"] == "prefill":
                        p_toks = int(info.get("prompt_tokens") or 0)
                    else:
                        c_toks += 1
                    if tok_id >= 0:
                        delta = decoder.push(tok_id)
                        if delta:
                            yield delta, p_toks, c_toks
                tail = decoder.flush()
                if tail:
                    yield tail, p_toks, c_toks
                return

            if self.backend == "llamacpp":
                port = self._llamacpp_port
                if not port or self._llamacpp_proc is None or self._llamacpp_proc.poll() is not None:
                    raise RuntimeError("Host llama.cpp server is not running.")
                l_msgs: List[Dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
                l_msgs.extend(prior_turns[-12:])
                if images and self.supports_vision:
                    parts: List[Dict[str, Any]] = [{"type": "text", "text": user_prompt}]
                    for mime, b64 in images:
                        parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
                    l_msgs.append({"role": "user", "content": parts})
                else:
                    l_msgs.append({"role": "user", "content": user_prompt})
                payload = {
                    "messages": l_msgs,
                    "stream": True,
                    "max_tokens": max(1, min(4096, int(max_tokens))),
                    "temperature": float(temperature),
                    "top_p": float(top_p),
                }
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                c_toks = 0
                with urllib.request.urlopen(req, timeout=180) as resp:
                    for raw_ln in resp:
                        ln = raw_ln.decode("utf-8", errors="replace").strip()
                        if not ln.startswith("data:"):
                            continue
                        ds = ln[5:].strip()
                        if not ds or ds == "[DONE]":
                            continue
                        try:
                            ch = json.loads(ds)
                        except Exception:
                            continue
                        choices = ch.get("choices") or []
                        if choices:
                            delta = str(((choices[0].get("delta") or {}).get("content")) or "")
                            if delta:
                                c_toks += 1
                                yield delta, 0, c_toks
                return

            if self.backend == "ollama":
                ollama_name = self.ollama_model or ""
                if not ollama_name or not self._ensure_ollama_running(wait_s=8.0):
                    raise RuntimeError("Host Ollama model is not running.")
                o_msgs: List[Dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
                o_msgs.extend(prior_turns[-12:])
                u_msg: Dict[str, Any] = {"role": "user", "content": user_prompt}
                if images and self.supports_vision:
                    u_msg["images"] = [b64 for _, b64 in images]
                o_msgs.append(u_msg)
                payload = {
                    "model": ollama_name,
                    "messages": o_msgs,
                    "stream": True,
                    "think": False,
                    "options": {"temperature": float(temperature), "num_predict": max(1, min(4096, int(max_tokens))), "top_p": float(top_p)},
                }
                req = urllib.request.Request(
                    f"{OLLAMA_BASE_URL}/api/chat",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                c_toks = 0
                with urllib.request.urlopen(req, timeout=180) as resp:
                    for raw_ln in resp:
                        ln = raw_ln.decode("utf-8", errors="replace").strip()
                        if not ln:
                            continue
                        try:
                            ch = json.loads(ln)
                        except Exception:
                            continue
                        delta = str(((ch.get("message") or {}).get("content")) or "")
                        if delta:
                            c_toks += 1
                            yield delta, 0, c_toks
                        if ch.get("done"):
                            break
                return

            if self.backend == "cloud" and self.cloud_provider and self.cloud_model:
                c_toks = 0
                for delta, usage in stream_cloud_chat(
                    provider=self.cloud_provider,
                    model_id=self.cloud_model,
                    api_key=self.api_hub.get_provider_key(self.cloud_provider),
                    base_url=self.api_hub.openai_base_url,
                    system_prompt=sys_prompt,
                    history_messages=prior_turns,
                    user_prompt=user_prompt,
                    images=images,
                    max_tokens=max(1, min(4096, int(max_tokens))),
                    temperature=float(temperature),
                    top_p=float(top_p),
                    stop_event=local_stop,
                ):
                    if delta:
                        c_toks += 1
                        yield delta, 0, c_toks
                return

            raise RuntimeError("No active chat model is loaded on the host.")
        finally:
            if prev_status != "error":
                self.status = "ready"
            self._bump_status_version()
            self.gen_lock.release()

    def generate_local_export_image_b64(self, prompt: str) -> str:
        """Stateless OpenAI `/v1/images/generations` helper using the host's active offline image generator."""
        import tempfile
        sd_exe = self._sd_exe or _find_sd_cli_exe()
        if not sd_exe:
            raise RuntimeError("sd-cli.exe is not installed on host.")
        img_model = _find_active_image_model(self._selected_image_model)
        if img_model is None:
            raise FileNotFoundError("No offline image model is installed on host.")
        if not self.gen_lock.acquire(timeout=60.0):
            raise TimeoutError("Host GPU is busy with another generation.")
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            with tempfile.TemporaryDirectory() as td:
                out_p = Path(td) / "export_img.png"
                low_name = img_model.name.lower()
                if "flux" in low_name:
                    vae_p, clip_l_p, t5_p, missing_f = _find_flux_companions()
                    if missing_f:
                        raise RuntimeError(f"FLUX missing companions on host: {', '.join(missing_f)}")
                    cmd = [
                        sd_exe, "--diffusion-model", str(img_model), "--vae", str(vae_p),
                        "--clip_l", str(clip_l_p), "--t5xxl", str(t5_p), "-p", prompt.strip(),
                        "-W", "512", "-H", "512", "--steps", "4", "--cfg-scale", "1.0",
                        "--sampling-method", "euler", "-s", "-1", "--clip-on-cpu",
                        "--offload-to-cpu", "--vae-tiling", "--flash-attn", "-o", str(out_p),
                    ]
                elif "xl" in low_name and "turbo" in low_name:
                    pol, neg, _ = _polish_image_prompt(prompt)
                    cmd = [
                        sd_exe, "-m", str(img_model), "-p", pol, "-n", neg,
                        "-W", "768", "-H", "768", "--steps", "6", "--cfg-scale", "1.8",
                        "--sampling-method", "euler", "-s", "-1", "--offload-to-cpu",
                        "--vae-tiling", "-o", str(out_p),
                    ]
                else:
                    pol, neg, _ = _polish_image_prompt(prompt)
                    cmd = [
                        sd_exe, "-m", str(img_model), "-p", pol, "-n", neg,
                        "-W", "512", "-H", "512", "--steps", "22", "--cfg-scale", "7.5",
                        "-s", "-1", "--offload-to-cpu", "--vae-tiling", "-o", str(out_p),
                    ]
                creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=300, creationflags=creation_flags)
                if not out_p.exists() or out_p.stat().st_size < 512:
                    raise RuntimeError(f"Host image generation failed (rc={r.returncode}).")
                return base64.b64encode(out_p.read_bytes()).decode("ascii")
        finally:
            self.gen_lock.release()

    def _stop_sd_proc(self):
        proc = self._sd_proc
        self._sd_proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=4)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def _run_image_gen_job(
        self,
        clean_prompt: str,
        display_text: str,
        attachments_meta: List[Dict[str, Any]],
        _emit,
    ):
        if not clean_prompt:
            raise ValueError("Please describe the image you want to create (e.g. 'a futuristic neon city in the rain').")
        sd_exe = self._sd_exe or _find_sd_cli_exe()
        if not sd_exe:
            raise RuntimeError("sd-cli.exe not found in bin/sd_cpp/. Reinstall stable-diffusion.cpp binary.")
        self._sd_exe = sd_exe
        img_model = _find_active_image_model(self._selected_image_model)
        if img_model is None:
            raise FileNotFoundError(
                "No image-generation model installed yet. Open Settings (gear icon) -> Install & Models -> Offline Image & Video Generation Models and install DreamShaper 8 (1.99 GB) or FLUX.1-schnell."
            )

        low_model_name = img_model.name.lower()
        is_flux = ("flux" in low_model_name)
        is_xl_turbo = ("xl" in low_model_name and "turbo" in low_model_name)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        ATTACHMENTS_DIR.mkdir(parents=True, exist_ok=True)
        out_name = f"gen_{uuid.uuid4().hex[:16]}.png"
        out_path = ATTACHMENTS_DIR / out_name
        free_v, total_v = get_gpu_vram_gb()

        if is_flux:
            vae_p, clip_l_p, t5_p, missing_flux = _find_flux_companions()
            if missing_flux:
                raise FileNotFoundError(
                    f"FLUX.1-schnell needs companion file(s): {', '.join(missing_flux)}. "
                    "Open Settings (gear icon) -> Install & Models and click Install on FLUX.1-schnell (or wait for the download queue to finish)."
                )
            # FLUX T5-XXL understands natural English sentences & quoted text directly without SD1.5 tag stuffing
            polished_prompt = " ".join(clean_prompt.strip().split())
            if polished_prompt.lower().startswith("!raw "):
                polished_prompt = polished_prompt[5:].strip() or polished_prompt
            was_polished = False
            res_w, res_h = 512, 512
            total_steps = 4
            cmd = [
                sd_exe,
                "--diffusion-model", str(img_model),
                "--vae", str(vae_p),
                "--clip_l", str(clip_l_p),
                "--t5xxl", str(t5_p),
                "-p", polished_prompt,
                "-W", str(res_w),
                "-H", str(res_h),
                "--steps", str(total_steps),
                "--cfg-scale", "1.0",
                "--sampling-method", "euler",
                "-s", "-1",
                "--clip-on-cpu",
                "--offload-to-cpu",
                "--vae-tiling",
                "--flash-attn",
                "-o", str(out_path),
            ]
        elif is_xl_turbo:
            polished_prompt, neg_prompt, was_polished = _polish_image_prompt(clean_prompt)
            res_w, res_h = 768, 768
            total_steps = 6
            cmd = [
                sd_exe,
                "-m", str(img_model),
                "-p", polished_prompt,
                "-n", neg_prompt,
                "-W", str(res_w),
                "-H", str(res_h),
                "--steps", str(total_steps),
                "--cfg-scale", "1.8",
                "--sampling-method", "euler",
                "-s", "-1",
                "--offload-to-cpu",
                "--vae-tiling",
                "-o", str(out_path),
            ]
        else:
            polished_prompt, neg_prompt, was_polished = _polish_image_prompt(clean_prompt)
            res_w, res_h = 512, 512
            use_cpu_offload = (total_v > 0 and free_v < 2.2)
            total_steps = 22
            cmd = [
                sd_exe,
                "-m", str(img_model),
                "-p", polished_prompt,
                "-n", neg_prompt,
                "-W", str(res_w),
                "-H", str(res_h),
                "--steps", str(total_steps),
                "--cfg-scale", "7.5",
                "-s", "-1",
                "--vae-tiling",
                "-o", str(out_path),
            ]
            if use_cpu_offload:
                cmd.append("--offload-to-cpu")

        _emit({"type": "phase", "phase": "generating_image", "step": 0, "total_steps": total_steps})
        t0 = time.perf_counter()
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creation_flags,
        )
        self._sd_proc = proc
        step_re = re.compile(r"\|\s*(\d+)\s*/\s*(\d+)\s*-")
        log_tail: List[str] = []
        stopped = False

        def _watch_stop():
            while proc.poll() is None:
                if self.stop_event.is_set():
                    self._stop_sd_proc()
                    return
                time.sleep(0.15)

        threading.Thread(target=_watch_stop, daemon=True, name="sd-stop-watch").start()

        try:
            assert proc.stdout is not None
            for raw_ln in proc.stdout:
                if self.stop_event.is_set():
                    stopped = True
                    self._stop_sd_proc()
                    break
                ln = raw_ln.strip()
                if not ln:
                    continue
                log_tail.append(ln)
                if len(log_tail) > 30:
                    log_tail.pop(0)
                for m_step in step_re.finditer(ln):
                    cur_s = int(m_step.group(1))
                    tot_s = max(1, int(m_step.group(2)))
                    _emit({
                        "type": "phase",
                        "phase": "generating_image",
                        "step": cur_s,
                        "total_steps": tot_s,
                    })
            proc.wait(timeout=10)
        finally:
            self._sd_proc = None

        if self.stop_event.is_set():
            stopped = True
        if stopped:
            if out_path.exists():
                try:
                    out_path.unlink()
                except Exception:
                    pass
            reply = "_(Image generation stopped)_"
        else:
            if not out_path.exists() or out_path.stat().st_size < 512:
                tail = "\n".join(log_tail[-10:])
                raise RuntimeError(f"Image generator did not produce a valid PNG (exit {proc.returncode}).\n{tail}".strip())
            elapsed_s = round(time.perf_counter() - t0, 1)
            img_url = f"/api/attachments/{out_name}"
            polish_line = f"**Enhanced prompt:** {polished_prompt}\n\n" if (was_polished and polished_prompt != clean_prompt) else ""
            diagram_tip = ""
            if _wants_visual_diagram(clean_prompt) or any(k in clean_prompt.lower() for k in ("diagram", "digram", "daigram", "flowchart", "labeled", "labelled")):
                diagram_tip = (
                    "\n\n> **Study Tip:** Offline art models draw visual illustrations without readable text labels. "
                    "Click **`× Chat mode`** below and ask your chat model (e.g. *\"draw a labeled diagram of the human heart\"*) "
                    "for an accurate, properly spelled SVG study diagram!"
                )
            reply = (
                f"![Generated Image]({img_url})\n\n"
                f"**Prompt:** {clean_prompt}\n\n"
                f"{polish_line}"
                f"*Generated offline in {elapsed_s}s · {res_w}×{res_h} · `{img_model.stem}` · [Download PNG]({img_url})*"
                f"{diagram_tip}"
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        telemetry_payload = {
            "prefill_ms": 0.0,
            "decode_ms": round(elapsed_ms, 1),
            "decode_tokens": total_steps if not stopped else 0,
            "prompt_tokens": len(clean_prompt.split()),
            "context_tokens": 0,
            "tps": round(total_steps / max(0.1, elapsed_ms / 1000.0), 2) if not stopped else 0.0,
            "vram_alloc_gb": round(max(0.0, total_v - free_v), 2),
            "vram_peak_gb": round(max(0.0, total_v - free_v), 2),
            "tiers": None,
            "cache": {
                "hot_hits": 0, "warm_hits": 0, "cold_misses": 0,
                "hot_pct": 0.0, "warm_pct": 0.0, "cold_pct": 0.0,
                "cpu_avx_hits": 0, "prefetch_hits": 0,
            },
            "backend": "sdcpp",
        }
        plan_info_payload = {
            "category": "image_gen",
            "sub_branch": "image_gen",
            "complexity": f"{res_w}x{res_h}",
            "staged_hot": 0,
            "staged_warm": 0,
            "plan_ms": 0.0,
        }
        saved_chat = self.chat_history.append_turn(
            chat_id=self.active_chat_id,
            user_display=display_text,
            user_prompt=clean_prompt,
            assistant_reply=reply,
            attachments_meta=attachments_meta,
            plan_info=plan_info_payload,
            telemetry=telemetry_payload,
            memory_saved=[],
            stopped=stopped,
        )
        self.active_chat_id = saved_chat["id"]
        self._bump_status_version()
        _emit({
            "type": "done",
            "stopped": stopped,
            "reply": reply,
            "chat_id": saved_chat["id"],
            "chat_title": saved_chat["title"],
            "telemetry": telemetry_payload,
        })


    def _run_video_gen_job(
        self,
        clean_prompt: str,
        display_text: str,
        attachments_meta: List[Dict[str, Any]],
        _emit,
    ):
        if not clean_prompt:
            raise ValueError("Please describe the video clip you want to create (e.g. 'a cinematic dragon flying through clouds').")
        sd_exe = self._sd_exe or _find_sd_cli_exe()
        if not sd_exe:
            raise RuntimeError("sd-cli.exe not found in bin/sd_cpp/.")
        self._sd_exe = sd_exe
        vid_model = _find_active_video_model()
        wan_vae, umt5_path, missing_wan = _find_wan_companions()
        if vid_model is None or missing_wan:
            missing_list = ([] if vid_model is not None else ["Wan2.1-T2V-1.3B-calibrated-Q4_K_S.gguf"]) + missing_wan
            raise FileNotFoundError(
                f"Offline Video model pack is not installed yet (missing: {', '.join(missing_list)}). "
                "Open Settings (gear icon) -> Install & Models -> Offline Image & Video Generation Models and click Install on 'Wan 2.1 Text-to-Video 1.3B (4.40 GB pack)'."
            )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        ATTACHMENTS_DIR.mkdir(parents=True, exist_ok=True)
        out_name = f"vid_{uuid.uuid4().hex[:16]}.webm"
        out_path = ATTACHMENTS_DIR / out_name
        free_v, total_v = get_gpu_vram_gb()
        res_w, res_h = 384, 224
        vid_frames, vid_fps = 17, 8
        total_steps = 15

        cmd = [
            sd_exe,
            "-M", "vid_gen",
            "--diffusion-model", str(vid_model),
            "--vae", str(wan_vae),
            "--t5xxl", str(umt5_path),
            "-p", clean_prompt,
            "-n", "blurry, static, frozen frame, watermark, text, deformed, distorted, low quality, overexposed",
            "-W", str(res_w),
            "-H", str(res_h),
            "--video-frames", str(vid_frames),
            "--fps", str(vid_fps),
            "--steps", str(total_steps),
            "--cfg-scale", "6.0",
            "--sampling-method", "euler",
            "--flow-shift", "8.0",
            "--rng", "cpu",
            "-s", "-1",
            "--clip-on-cpu",
            "--offload-to-cpu",
            "--flash-attn",
            "--vae-tiling",
            "--temporal-tiling",
            "-o", str(out_path),
        ]

        _emit({"type": "phase", "phase": "generating_video", "step": 0, "total_steps": total_steps})
        t0 = time.perf_counter()
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creation_flags,
        )
        self._sd_proc = proc
        step_re = re.compile(r"\|\s*(\d+)\s*/\s*(\d+)\s*-")
        log_tail: List[str] = []
        stopped = False

        def _watch_stop():
            while proc.poll() is None:
                if self.stop_event.is_set():
                    self._stop_sd_proc()
                    return
                time.sleep(0.15)

        threading.Thread(target=_watch_stop, daemon=True, name="sd-vid-stop-watch").start()

        try:
            assert proc.stdout is not None
            for raw_ln in proc.stdout:
                if self.stop_event.is_set():
                    stopped = True
                    self._stop_sd_proc()
                    break
                ln = raw_ln.strip()
                if not ln:
                    continue
                log_tail.append(ln)
                if len(log_tail) > 35:
                    log_tail.pop(0)
                for m_step in step_re.finditer(ln):
                    cur_s = int(m_step.group(1))
                    tot_s = max(1, int(m_step.group(2)))
                    _emit({
                        "type": "phase",
                        "phase": "generating_video",
                        "step": cur_s,
                        "total_steps": tot_s,
                    })
            proc.wait(timeout=15)
        finally:
            self._sd_proc = None

        if self.stop_event.is_set():
            stopped = True
        if stopped:
            if out_path.exists():
                try:
                    out_path.unlink()
                except Exception:
                    pass
            reply = "_(Video generation stopped)_"
        else:
            if not out_path.exists() or out_path.stat().st_size < 256:
                tail = "\n".join(log_tail[-12:])
                raise RuntimeError(f"Video generator did not produce a valid WebM clip (exit {proc.returncode}).\n{tail}".strip())
            elapsed_s = round(time.perf_counter() - t0, 1)
            vid_url = f"/api/attachments/{out_name}"
            dur_s = round(vid_frames / vid_fps, 1)
            reply = (
                f"![Generated Video]({vid_url})\n\n"
                f"**Prompt:** {clean_prompt}\n\n"
                f"*Generated offline in {elapsed_s}s · {res_w}×{res_h} · {dur_s}s ({vid_frames}f @ {vid_fps}fps) · `{vid_model.stem}` · [Download WebM]({vid_url})*"
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        telemetry_payload = {
            "prefill_ms": 0.0,
            "decode_ms": round(elapsed_ms, 1),
            "decode_tokens": total_steps if not stopped else 0,
            "prompt_tokens": len(clean_prompt.split()),
            "context_tokens": 0,
            "tps": round(total_steps / max(0.1, elapsed_ms / 1000.0), 2) if not stopped else 0.0,
            "vram_alloc_gb": round(max(0.0, total_v - free_v), 2),
            "vram_peak_gb": round(max(0.0, total_v - free_v), 2),
            "tiers": None,
            "cache": {
                "hot_hits": 0, "warm_hits": 0, "cold_misses": 0,
                "hot_pct": 0.0, "warm_pct": 0.0, "cold_pct": 0.0,
                "cpu_avx_hits": 0, "prefetch_hits": 0,
            },
            "backend": "sdcpp_video",
        }
        plan_info_payload = {
            "category": "video_gen",
            "sub_branch": "video_gen",
            "complexity": f"{res_w}x{res_h}",
            "staged_hot": 0,
            "staged_warm": 0,
            "plan_ms": 0.0,
        }
        saved_chat = self.chat_history.append_turn(
            chat_id=self.active_chat_id,
            user_display=display_text,
            user_prompt=clean_prompt,
            assistant_reply=reply,
            attachments_meta=attachments_meta,
            plan_info=plan_info_payload,
            telemetry=telemetry_payload,
            memory_saved=[],
            stopped=stopped,
        )
        self.active_chat_id = saved_chat["id"]
        self._bump_status_version()
        _emit({
            "type": "done",
            "stopped": stopped,
            "reply": reply,
            "chat_id": saved_chat["id"],
            "chat_title": saved_chat["title"],
            "telemetry": telemetry_payload,
        })


    def _run_chat_job(
        self,
        prompt: str,
        display_text: str,
        attachments_meta: List[Dict[str, Any]],
        max_tokens: int,
        temperature: float,
        request_id: str,
        evt_q: "queue.Queue",
    ):
        def _emit(payload: Dict[str, Any]):
            payload["request_id"] = request_id
            payload.setdefault("chat_id", self.active_chat_id)
            evt_q.put(payload)

        try:
            vid_prompt = _parse_video_gen_prompt(prompt)
            if vid_prompt is not None:
                self._run_video_gen_job(
                    clean_prompt=vid_prompt,
                    display_text=display_text,
                    attachments_meta=attachments_meta,
                    _emit=_emit,
                )
                return

            img_prompt = _parse_image_gen_prompt(prompt)
            if img_prompt is not None:
                self._run_image_gen_job(
                    clean_prompt=img_prompt,
                    display_text=display_text,
                    attachments_meta=attachments_meta,
                    _emit=_emit,
                )
                return

            if self.backend == "cloud":
                self._run_cloud_chat_job(
                    prompt=prompt,
                    display_text=display_text,
                    attachments_meta=attachments_meta,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    _emit=_emit,
                )
                return
            if self.backend == "ollama":
                self._run_ollama_chat_job(
                    prompt=prompt,
                    display_text=display_text,
                    attachments_meta=attachments_meta,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    _emit=_emit,
                )
                return
            if self.backend == "llamacpp":
                self._run_llamacpp_chat_job(
                    prompt=prompt,
                    display_text=display_text,
                    attachments_meta=attachments_meta,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    _emit=_emit,
                )
                return

            model = self.model
            planner = self.planner
            memory = self.memory

            if self.kv_cache is None:
                self.kv_cache = Qwen3KVCache(model.cfg.num_layers)
                self.is_first_turn = True

            if self.kv_cache.get_seq_length() > MAX_CONTEXT_TOKENS:
                memory.record_turns_summary(self.session_turns)
                self.kv_cache = Qwen3KVCache(model.cfg.num_layers)
                self.is_first_turn = True
                _emit({
                    "type": "notice",
                    "text": "Context compacted cleanly (session summary + long-term memories retained).",
                })

            _emit({"type": "phase", "phase": "preparing_experts"})
            model.store.reset_stats()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            t_plan = time.perf_counter()
            plan = planner.plan_for_query(
                prompt=prompt,
                resident_hot=set(model.store.hot_pool.keys()),
                resident_warm=set(model.store.warm_pool.keys()),
                access_freq=model.store.access_freq,
                last_step=model.store.last_step,
                step_counter=model.store.step_counter,
            )
            model.store.apply_cpu_plan(plan)
            plan_ms = (time.perf_counter() - t_plan) * 1000.0

            plan_info_payload = {
                "type": "plan",
                "category": plan.category,
                "sub_branch": plan.sub_branch or plan.category,
                "complexity": plan.complexity,
                "branch_weights": plan.branch_weights,
                "hot_budget": plan.hot_budget,
                "warm_budget": plan.warm_budget,
                "cold_budget": plan.cold_budget,
                "staged_hot": len(plan.hot_experts),
                "staged_warm": len(plan.warm_experts),
                "used_learned_profile": plan.used_learned_profile,
                "plan_ms": round(plan_ms, 2),
                "free_vram_gb": round(plan.free_vram_gb, 2),
                "total_vram_gb": round(plan.total_vram_gb, 2),
                "target_vram_used_gb": round(plan.target_vram_used_gb, 2),
                "free_ram_gb": round(plan.free_ram_gb, 2),
            }
            _emit(dict(plan_info_payload))

            new_facts = memory.extract_and_store(display_text or prompt)
            if new_facts:
                _emit({"type": "memory_saved", "facts": new_facts})

            base_prompt = _augment_system_prompt_for_diagrams(self.system_prompt, display_text or prompt)
            if self.is_first_turn and self.loaded_chat_context:
                base_prompt = f"{base_prompt}\n\nEarlier messages in this conversation (for continuity):\n{self.loaded_chat_context}"
            system_prompt = memory.build_system_prompt(base_prompt=base_prompt)
            effective_max_tokens = max(int(max_tokens), 1200) if _wants_visual_diagram(display_text or prompt) else int(max_tokens)
            decoder = StreamingTextDecoder(model.tokenizer)
            reply_chunks: List[str] = []
            prefill_ms = 0.0
            decode_ms = 0.0
            decode_tokens = 0
            prompt_tokens = 0
            context_tokens = self.kv_cache.get_seq_length()
            stopped = False

            _emit({"type": "phase", "phase": "thinking_prefill"})
            for tok_id, info in model.stream_chat_turn(
                prompt=prompt,
                kv_cache=self.kv_cache,
                system_prompt=system_prompt,
                is_first_turn=self.is_first_turn,
                max_new_tokens=effective_max_tokens,
                temperature=temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                repetition_penalty=self.repetition_penalty,
            ):
                if info["phase"] == "prefill":
                    prefill_ms = info["step_ms"]
                    prompt_tokens = info["prompt_tokens"]
                    context_tokens = info.get("context_tokens", context_tokens)
                    _emit({
                        "type": "phase",
                        "phase": "prefill",
                        "prefill_ms": round(prefill_ms, 1),
                        "prompt_tokens": prompt_tokens,
                        "context_tokens": context_tokens,
                    })
                else:
                    decode_ms += info["step_ms"]
                    decode_tokens += 1
                    context_tokens = info.get("context_tokens", context_tokens)

                if tok_id >= 0:
                    delta = decoder.push(tok_id)
                    if delta:
                        reply_chunks.append(delta)
                        tps = (decode_tokens / (decode_ms / 1000.0)) if decode_ms > 0 and decode_tokens > 0 else 0.0
                        _emit({
                            "type": "token",
                            "text": delta,
                            "decode_tokens": decode_tokens,
                            "decode_ms": round(decode_ms, 1),
                            "tps": round(tps, 2),
                            "context_tokens": context_tokens,
                        })

                if self.stop_event.is_set():
                    stopped = True
                    break

            tail = decoder.flush()
            if tail and not self.stop_event.is_set():
                reply_chunks.append(tail)
                tps = (decode_tokens / (decode_ms / 1000.0)) if decode_ms > 0 and decode_tokens > 0 else 0.0
                _emit({
                    "type": "token",
                    "text": tail,
                    "decode_tokens": decode_tokens,
                    "decode_ms": round(decode_ms, 1),
                    "tps": round(tps, 2),
                    "context_tokens": context_tokens,
                })

            reply = "".join(reply_chunks)
            planner.record_turn_activations(plan.category, model.store.turn_activations)
            self.session_turns.append((display_text or prompt, reply))
            self.is_first_turn = False
            self.loaded_chat_context = ""

            tiers = model.store.get_tier_bytes()
            st = model.store.stats
            total_hits = st["hot_hits"] + st["warm_hits"] + st["cold_misses"]
            hot_pct = (st["hot_hits"] / total_hits * 100.0) if total_hits else 0.0
            warm_pct = (st["warm_hits"] / total_hits * 100.0) if total_hits else 0.0
            cold_pct = (st["cold_misses"] / total_hits * 100.0) if total_hits else 0.0
            tps = (decode_tokens / (decode_ms / 1000.0)) if decode_ms > 0 and decode_tokens > 0 else 0.0
            cuda_ok = torch.cuda.is_available()
            alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3) if cuda_ok else 0.0
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if cuda_ok else 0.0

            telemetry_payload = {
                "prefill_ms": round(prefill_ms, 1),
                "decode_ms": round(decode_ms, 1),
                "decode_tokens": decode_tokens,
                "prompt_tokens": prompt_tokens,
                "context_tokens": context_tokens,
                "tps": round(tps, 2),
                "vram_alloc_gb": round(alloc_gb, 2),
                "vram_peak_gb": round(peak_gb, 2),
                "tiers": tiers,
                "cache": {
                    "hot_hits": st["hot_hits"],
                    "warm_hits": st["warm_hits"],
                    "cold_misses": st["cold_misses"],
                    "hot_pct": round(hot_pct, 1),
                    "warm_pct": round(warm_pct, 1),
                    "cold_pct": round(cold_pct, 1),
                    "cpu_avx_hits": st.get("cpu_warm_hits", 0) + st.get("cpu_cold_hits", 0),
                    "prefetch_hits": st["prefetch_hits"],
                },
            }

            saved_chat = self.chat_history.append_turn(
                chat_id=self.active_chat_id,
                user_display=display_text,
                user_prompt=prompt,
                assistant_reply=reply,
                attachments_meta=attachments_meta,
                plan_info=plan_info_payload,
                telemetry=telemetry_payload,
                memory_saved=new_facts,
                stopped=stopped,
            )
            self.active_chat_id = saved_chat["id"]
            self._bump_status_version()

            _emit({
                "type": "done",
                "stopped": stopped,
                "reply": reply,
                "chat_id": saved_chat["id"],
                "chat_title": saved_chat["title"],
                "telemetry": telemetry_payload,
            })
        except Exception as exc:
            traceback.print_exc()
            _emit({
                "type": "error",
                "error": _friendly_runtime_error(exc),
                "technical_detail": f"{type(exc).__name__}: {exc}",
            })
        finally:
            self.stop_event.clear()
            has_engine = (
                (self.backend == "cloud" and bool(self.cloud_provider) and bool(self.cloud_model))
                or (self.backend == "ollama" and bool(self.ollama_model))
                or (self.backend == "llamacpp" and self._llamacpp_proc is not None and self._llamacpp_proc.poll() is None)
                or (self.model is not None)
            )
            if has_engine and self.status != "error":
                self.status = "ready"
            self._bump_status_version()
            self.gen_lock.release()

    def _load_model(self):
        try:
            if not self.gguf_path.exists():
                raise FileNotFoundError(
                    f"Model file not found: {self.gguf_path}. "
                    "Download it first with: python download_30b.py --quant Q3_K_M"
                )
            model = Qwen3MoeTieredModel(
                gguf_path=self.gguf_path,
                hot_experts=self.args.hot_experts or 2000,
                warm_experts=self.args.warm_experts or 2000,
                prewarm=self.args.preload,
            )
            planner = CPUExpertPlanner(
                num_layers=model.cfg.num_layers,
                num_experts=model.cfg.num_experts,
                expert_mb=model.store.expert_mb,
                profile_path=self.profile_path,
                max_hot_cap=self.args.hot_experts,
                max_warm_cap=self.args.warm_experts,
            )
            kv_cache = Qwen3KVCache(model.cfg.num_layers)
            with self.gen_lock:
                self.model = model
                self.planner = planner
                self.kv_cache = kv_cache
                self.is_first_turn = True
                self.status = "ready"
                self.error_msg = None
                self._bump_status_version()
            print(f"[WebUI] Engine ready: {self.model_name}")
        except Exception as exc:
            self.status = "error"
            self.error_msg = f"{type(exc).__name__}: {exc}"
            self._bump_status_version()
            print(f"[WebUI] Engine failed to load: {self.error_msg}")

    def get_status_payload(self) -> Dict[str, Any]:
        free_vram_gb, total_vram_gb = get_gpu_vram_gb()
        free_ram_gb, total_ram_gb = get_system_memory_gb()
        cuda_ok = torch.cuda.is_available()
        vram_alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3) if cuda_ok else 0.0
        vram_peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if cuda_ok else 0.0

        tiers = None
        device = "cuda" if cuda_ok else "cpu"
        context_tokens = 0
        profiles: Dict[str, Dict[str, int]] = {}

        if self.backend == "cloud" and self.cloud_provider and self.cloud_model:
            device = f"cloud · {self.cloud_provider}"
        elif self.backend == "ollama" and self.ollama_model:
            device = "vision" if self.supports_vision else "ollama"
        elif self.backend == "llamacpp" and self._llamacpp_proc is not None:
            device = "vision" if self.supports_vision else "llama.cpp"
        elif self.model is not None:
            device = self.model.device
            tiers = self.model.store.get_tier_bytes()
        if self.kv_cache is not None:
            context_tokens = self.kv_cache.get_seq_length()
        if self.planner is not None:
            for cat, pdata in self.planner.profiles.items():
                profiles[cat] = {
                    "samples": int(pdata.get("samples", 0)),
                    "active_experts": len(pdata.get("counts", {})),
                }

        active_ref = (
            f"{CLOUD_PREFIX}{self.cloud_provider}:{self.cloud_model}"
            if (self.backend == "cloud" and self.cloud_provider and self.cloud_model)
            else f"{OLLAMA_PREFIX}{self.ollama_model}"
            if (self.backend == "ollama" and self.ollama_model)
            else str(self.gguf_path)
        )

        return {
            "version": self.get_status_version(),
            "status": self.status,
            "error": self.error_msg,
            "model_name": self.model_name,
            "backend": self.backend,
            "gguf_path": active_ref,
            "device": device,
            "cuda_available": cuda_ok,
            "supports_vision": self.supports_vision,
            "hardware": {
                "free_vram_gb": round(free_vram_gb, 2),
                "total_vram_gb": round(total_vram_gb, 2),
                "vram_alloc_gb": round(vram_alloc_gb, 2),
                "vram_peak_gb": round(vram_peak_gb, 2),
                "free_ram_gb": round(free_ram_gb, 2),
                "total_ram_gb": round(total_ram_gb, 2),
            },
            "tiers": tiers,
            "context_tokens": context_tokens,
            "max_context_tokens": MAX_CONTEXT_TOKENS,
            "memory_count": len(self.memory.list_facts()),
            "profiles": profiles,
        }

    def get_memory_payload(self) -> Dict[str, Any]:
        return {
            "facts": self.memory.list_facts(),
            "recent_summaries": list(self.memory.recent_summaries),
        }

    def add_memory(self, text: str, category: str = "note") -> Dict[str, Any]:
        added = self.memory.add_fact(category or "note", text)
        if added and self.model is not None:
            with self.gen_lock:
                if not self.is_first_turn:
                    self.memory.record_turns_summary(self.session_turns)
                    self.kv_cache = Qwen3KVCache(self.model.cfg.num_layers)
                    self.is_first_turn = True
        payload = self.get_memory_payload()
        payload["added"] = added
        if added:
            self._bump_status_version()
        return payload

    def forget_memory(self, target: str) -> Dict[str, Any]:
        removed = self.memory.forget(target or "all")
        with self.gen_lock:
            self.ollama_messages.clear()
            if self.model is not None:
                self.kv_cache = Qwen3KVCache(self.model.cfg.num_layers)
                self.session_turns.clear()
                self.is_first_turn = True
        payload = self.get_memory_payload()
        payload["removed"] = removed
        self._bump_status_version()
        return payload

    def clear_chat(self) -> Dict[str, Any]:
        with self.gen_lock:
            self.memory.record_turns_summary(self.session_turns)
            self.session_turns.clear()
            self.ollama_messages.clear()
            self.active_chat_id = None
            self.loaded_chat_context = ""
            if self.model is not None:
                self.kv_cache = Qwen3KVCache(self.model.cfg.num_layers)
            self.is_first_turn = True
            ctx = self.kv_cache.get_seq_length() if self.kv_cache is not None else 0
        self._bump_status_version()
        return {"ok": True, "context_tokens": ctx, "active_chat_id": None}

    def load_chat(self, chat_id: str) -> Optional[Dict[str, Any]]:
        chat = self.chat_history.get_chat(chat_id)
        if chat is None:
            return None
        with self.gen_lock:
            self.active_chat_id = chat["id"]
            self.session_turns.clear()
            self.ollama_messages.clear()
            msgs = chat.get("messages", [])
            # Build compact continuity context from the last 4 turns for follow-up questions
            pairs = []
            cur_u = None
            for m in msgs:
                if m.get("role") == "user":
                    cur_u = m.get("text") or m.get("prompt") or ""
                elif m.get("role") == "assistant" and cur_u is not None:
                    a_txt = m.get("text") or ""
                    pairs.append((cur_u, a_txt))
                    self.session_turns.append((cur_u, a_txt))
                    self.ollama_messages.append({"role": "user", "content": cur_u})
                    self.ollama_messages.append({"role": "assistant", "content": a_txt})
                    cur_u = None
            if len(self.ollama_messages) > 24:
                self.ollama_messages = self.ollama_messages[-24:]
            recap_lines = []
            for uq, ar in pairs[-4:]:
                u_s = " ".join(uq.split())[:220]
                a_s = " ".join(ar.split())[:300]
                if u_s:
                    recap_lines.append(f"User: {u_s}")
                if a_s:
                    recap_lines.append(f"Assistant: {a_s}")
            self.loaded_chat_context = "\n".join(recap_lines)
            if self.model is not None:
                self.kv_cache = Qwen3KVCache(self.model.cfg.num_layers)
            self.is_first_turn = True
        self._bump_status_version()
        return chat

    def rename_chat(self, chat_id: str, new_title: str) -> Optional[Dict[str, Any]]:
        chat = self.chat_history.rename_chat(chat_id, new_title)
        if chat is None:
            return None
        return {
            "ok": True,
            "chat": chat,
            "chats": self.chat_history.list_chats(),
            "active_chat_id": self.active_chat_id,
        }

    def delete_chat(self, chat_id: str) -> Dict[str, Any]:
        removed = self.chat_history.delete_chat(chat_id)
        reset_active = False
        if removed and self.active_chat_id == chat_id:
            self.clear_chat()
            reset_active = True
        return {
            "ok": removed,
            "reset_active": reset_active,
            "chats": self.chat_history.list_chats(),
            "active_chat_id": self.active_chat_id,
        }

    def get_settings_payload(self) -> Dict[str, Any]:
        recommended = None
        if self.planner is not None:
            hb, wb, free_v, free_r, _, _ = self.planner.compute_tier_budgets("low", 0, 0)
            recommended = {
                "hot_budget": hb,
                "warm_budget": wb,
                "free_vram_gb": round(free_v, 2),
                "free_ram_gb": round(free_r, 2),
            }
        return {
            "auto_optimize": self.auto_optimize,
            "opt_preset": self.opt_preset,
            "vram_headroom_gb": self.vram_headroom_gb,
            "ram_headroom_gb": self.ram_headroom_gb,
            "max_hot_cap": self.max_hot_cap,
            "max_warm_cap": self.max_warm_cap,
            "lookahead": self.lookahead,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repetition_penalty": self.repetition_penalty,
            "system_prompt": self.system_prompt,
            "show_planner": self.show_planner,
            "show_telemetry": self.show_telemetry,
            "sidebar_collapsed": self.sidebar_collapsed,
            "max_tokens": self.default_max_tokens,
            "temperature": self.default_temperature,
            "recommended": recommended,
        }

    def update_settings(self, body: Dict[str, Any]) -> Dict[str, Any]:
        if "auto_optimize" in body:
            self.auto_optimize = bool(body["auto_optimize"])
        if "opt_preset" in body and str(body["opt_preset"]) in OPT_PRESETS:
            self.opt_preset = str(body["opt_preset"])
            preset = OPT_PRESETS[self.opt_preset]
            self.vram_headroom_gb = preset["vram_headroom_gb"]
            self.ram_headroom_gb = preset["ram_headroom_gb"]
        else:
            if "vram_headroom_gb" in body:
                self.vram_headroom_gb = max(0.25, min(4.0, float(body["vram_headroom_gb"])))
            if "ram_headroom_gb" in body:
                self.ram_headroom_gb = max(0.5, min(8.0, float(body["ram_headroom_gb"])))

        if self.auto_optimize:
            self.max_hot_cap = None
            self.max_warm_cap = None
        else:
            if "max_hot_cap" in body:
                v = body["max_hot_cap"]
                self.max_hot_cap = max(8, int(v)) if v not in (None, "", 0) else None
            if "max_warm_cap" in body:
                v = body["max_warm_cap"]
                self.max_warm_cap = max(0, int(v)) if v not in (None, "") else None

        if "lookahead" in body:
            self.lookahead = bool(body["lookahead"])
        if "top_p" in body:
            self.top_p = max(0.05, min(1.0, float(body["top_p"])))
        if "top_k" in body:
            self.top_k = max(0, min(200, int(body["top_k"])))
        if "repetition_penalty" in body:
            self.repetition_penalty = max(1.0, min(2.0, float(body["repetition_penalty"])))
        if "system_prompt" in body:
            sp = str(body["system_prompt"]).strip()
            self.system_prompt = sp or "You are a helpful AI assistant."
        if "show_planner" in body:
            self.show_planner = bool(body["show_planner"])
        if "show_telemetry" in body:
            self.show_telemetry = bool(body["show_telemetry"])
        if "sidebar_collapsed" in body:
            self.sidebar_collapsed = bool(body["sidebar_collapsed"])
        if "max_tokens" in body:
            self.default_max_tokens = max(32, min(4096, int(body["max_tokens"])))
        if "temperature" in body:
            self.default_temperature = max(0.0, min(2.0, float(body["temperature"])))

        if self.planner is not None:
            self.planner.vram_safety_headroom_gb = self.vram_headroom_gb
            self.planner.ram_safety_headroom_gb = self.ram_headroom_gb
            self.planner.max_hot_cap = self.max_hot_cap
            self.planner.max_warm_cap = self.max_warm_cap
        if self.model is not None:
            self.model.store.enable_lookahead = self.lookahead

        self._save_ui_prefs()
        return self.get_settings_payload()

    def get_models_payload(self) -> Dict[str, Any]:
        DEFAULT_30B_DIR.mkdir(parents=True, exist_ok=True)
        installed = []
        has_llamacpp = bool(self._llamacpp_exe or _find_llama_server_exe())
        for p in sorted(DEFAULT_30B_DIR.glob("*.gguf")):
            is_mmproj = _is_mmproj_gguf(p)
            info = _peek_gguf_info(p) if not is_mmproj else {"arch": "clip", "is_split": False, "split_part": None, "split_total": None}
            arch = "clip" if is_mmproj else str(info.get("arch") or "unknown")
            is_split = bool(info.get("is_split"))
            split_part = info.get("split_part")
            split_total = info.get("split_total")
            is_non_chat = arch in NON_CHAT_GGUF_ARCHS
            is_moe = (not is_mmproj) and (not is_split) and (arch in SUPPORTED_GGUF_ARCHS)
            is_llamacpp = (not is_mmproj) and (not is_split) and (not is_non_chat) and (not is_moe) and (arch != "unknown") and has_llamacpp
            mmproj = _find_matching_mmproj(p) if is_llamacpp else None
            supported = is_moe or is_llamacpp
            unsupported_reason = None
            if is_split:
                unsupported_reason = f"Multi-part split GGUF shard ({split_part}/{split_total}) — cannot load alone (safe to Delete)"
            elif is_non_chat:
                unsupported_reason = f"Non-chat GGUF architecture ({arch})"
            elif not is_mmproj and not supported:
                unsupported_reason = f"Unsupported architecture ({arch})"
            backend_name = "moe" if is_moe else ("llamacpp" if is_llamacpp else "moe")
            is_active = (
                (self.backend == "moe" and is_moe and p.resolve() == self.gguf_path.resolve())
                or (self.backend == "llamacpp" and is_llamacpp and p.resolve() == self.gguf_path.resolve())
            )
            installed.append({
                "filename": p.name,
                "path": str(p),
                "backend": backend_name,
                "size_gb": round(p.stat().st_size / (1024 ** 3), 2),
                "active": is_active,
                "is_mmproj": is_mmproj,
                "is_split": is_split,
                "split_part": split_part,
                "split_total": split_total,
                "arch": arch,
                "vision": (mmproj is not None),
                "mmproj_name": mmproj.name if mmproj is not None else None,
                "supported": supported,
                "unsupported_reason": unsupported_reason,
            })
        ollama_models = self._refresh_ollama_models(auto_start=False, max_age_s=15.0)
        for om in ollama_models:
            om_copy = dict(om)
            om_copy["active"] = (self.backend == "ollama" and self.ollama_model == om["filename"])
            installed.append(om_copy)
        active_cloud_target = (
            f"{CLOUD_PREFIX}{self.cloud_provider}:{self.cloud_model}"
            if (self.backend == "cloud" and self.cloud_provider and self.cloud_model)
            else None
        )
        installed.extend(self.api_hub.list_configured_cloud_models(active_target=active_cloud_target))
        vision_models = [
            {"name": m["filename"], "path": m["path"], "backend": m.get("backend", "ollama")}
            for m in installed
            if m.get("vision") and m.get("supported")
        ]
        IMAGE_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        active_img_model = _find_active_image_model(self._selected_image_model)
        active_vid_model = _find_active_video_model()
        _, _, _, flux_missing = _find_flux_companions()
        _, _, wan_missing = _find_wan_companions()
        image_installed = []
        for ip in sorted(IMAGE_MODELS_DIR.iterdir()):
            if ip.is_file() and ip.suffix.lower() in (".gguf", ".safetensors"):
                is_helper = _is_sd_helper_file(ip)
                is_vid = _is_video_gen_file(ip)
                is_flux_file = (not is_helper) and ("flux" in ip.name.lower())
                role = "helper" if is_helper else ("video" if is_vid else "image")
                missing_comps = wan_missing if is_vid else (flux_missing if is_flux_file else [])
                is_act = (
                    (role == "image" and active_img_model is not None and ip.resolve() == active_img_model.resolve())
                    or (role == "video" and active_vid_model is not None and ip.resolve() == active_vid_model.resolve() and not missing_comps)
                )
                image_installed.append({
                    "filename": ip.name,
                    "path": str(ip),
                    "size_gb": round(ip.stat().st_size / (1024 ** 3), 2),
                    "role": role,
                    "missing_companions": missing_comps,
                    "active": is_act,
                })
        catalog_by_id = {c["id"]: c for c in IMAGE_MODEL_CATALOG}
        image_catalog = []
        for item in IMAGE_MODEL_CATALOG:
            if item.get("hidden"):
                continue
            fpath = IMAGE_MODELS_DIR / item["filename"]
            ppath = IMAGE_MODELS_DIR / (item["filename"] + ".part")
            comp_ids = item.get("companions") or []
            missing_comp_files = []
            for cid in comp_ids:
                c_obj = catalog_by_id.get(cid)
                if c_obj and not (IMAGE_MODELS_DIR / c_obj["filename"]).exists():
                    missing_comp_files.append(c_obj["filename"])
            is_full_installed = fpath.exists() and (len(missing_comp_files) == 0)
            image_catalog.append({
                **item,
                "installed": is_full_installed,
                "main_installed": fpath.exists(),
                "missing_companions": missing_comp_files,
                "partial_gb": round(ppath.stat().st_size / (1024 ** 3), 2) if ppath.exists() else 0.0,
            })
        catalog = []
        for item in MODEL_CATALOG:
            fpath = DEFAULT_30B_DIR / item["filename"]
            ppath = DEFAULT_30B_DIR / (item["filename"] + ".part")
            catalog.append({
                **item,
                "installed": fpath.exists(),
                "partial_gb": round(ppath.stat().st_size / (1024 ** 3), 2) if ppath.exists() else 0.0,
            })
        partials = []
        raw_parts: List[Path] = []
        for d in (DEFAULT_30B_DIR, IMAGE_MODELS_DIR):
            if d.exists():
                raw_parts.extend(d.glob("*.gguf.part"))
                raw_parts.extend(d.glob("*.safetensors.part"))
        for pp in sorted(raw_parts, key=lambda p: p.stat().st_mtime, reverse=True):
            partials.append(self._read_part_meta(pp))
        with self.download_lock:
            dl = dict(self.download_state)
            queue_copy = [dict(q) for q in self.download_queue]
            # If idle and a partial exists, surface it cleanly so progress bar + Resume/Delete stay visible
            if dl.get("status") == "idle" and partials:
                p0 = partials[0]
                dl = {
                    "active": False,
                    "status": "paused",
                    "id": p0["id"],
                    "filename": p0["filename"],
                    "url": p0["url"],
                    "dest_kind": p0.get("dest_kind") or "chat",
                    "downloaded_bytes": p0["downloaded_bytes"],
                    "total_bytes": p0["total_bytes"],
                    "pct": p0["pct"],
                    "speed_mbs": 0.0,
                    "eta_min": 0.0,
                    "error": None,
                    "error_recoverable": True,
                    "error_detail": None,
                }
        return {
            "version": self.get_models_version(),
            "installed": installed,
            "vision_models": vision_models,
            "ollama_available": bool(self._ollama_exe),
            "sd_available": bool(self._sd_exe or _find_sd_cli_exe()),
            "image_installed": image_installed,
            "image_catalog": image_catalog,
            "catalog": catalog,
            "partials": partials,
            "download_queue": queue_copy,
            "active_gguf": (
                f"{CLOUD_PREFIX}{self.cloud_provider}:{self.cloud_model}"
                if (self.backend == "cloud" and self.cloud_provider and self.cloud_model)
                else f"{OLLAMA_PREFIX}{self.ollama_model}"
                if (self.backend == "ollama" and self.ollama_model)
                else str(self.gguf_path)
            ),
            "free_disk_gb": _get_free_disk_gb(DEFAULT_30B_DIR),
            "download": dl,
        }

    def delete_installed_model(self, model_path: str) -> Tuple[bool, str]:
        p = Path((model_path or "").strip())
        if not p.exists():
            return False, "Model file not found."
        allowed_parents = {DEFAULT_30B_DIR.resolve(), IMAGE_MODELS_DIR.resolve()}
        if p.resolve().parent not in allowed_parents:
            return False, "Refusing to delete files outside models_gguf or models_image."
        is_active_chat = (
            (self.backend == "moe" and self.model is not None and p.resolve() == self.gguf_path.resolve())
            or (self.backend == "llamacpp" and self._llamacpp_proc is not None and p.resolve() == self.gguf_path.resolve())
        )
        if is_active_chat:
            return False, "Cannot delete the currently active model. Switch to another model first."
        try:
            sz_gb = round(p.stat().st_size / (1024 ** 3), 2)
            p.unlink()
            self._bump_models_version()
            return True, f"Deleted {p.name} (freed {sz_gb} GB)."
        except Exception as exc:
            return False, f"Could not delete file: {exc}"

    def delete_model_part(self, filename: str) -> Tuple[bool, str]:
        safe_name = Path((filename or "").strip()).name
        if not safe_name:
            return False, "Filename is required."
        if safe_name.endswith(".part"):
            safe_name = safe_name[:-5]
        with self.download_lock:
            is_target = (self.download_state.get("filename") == safe_name)
            was_active = bool(self.download_state.get("active") and is_target)
            if is_target:
                self.download_state["status"] = "deleting"
                self._bump_models_version()
            if was_active:
                self.download_cancel.set()
        if was_active:
            # Wait briefly if a download was just cancelled
            for _ in range(20):
                with self.download_lock:
                    if not self.download_state["active"]:
                        break
                time.sleep(0.1)
        with self.download_lock:
            if self.download_state.get("filename") == safe_name and not self.download_state["active"]:
                self.download_state["status"] = "deleting"
                self._bump_models_version()
        try:
            for d in (DEFAULT_30B_DIR, IMAGE_MODELS_DIR):
                pp = d / (safe_name + ".part")
                if pp.exists():
                    pp.unlink()
            self._cleanup_part_meta(safe_name)
        except Exception as exc:
            with self.download_lock:
                if self.download_state.get("filename") == safe_name:
                    self.download_state.update({
                        "active": False,
                        "status": "error",
                        "error": f"Could not delete partial download: {exc}",
                        "error_recoverable": True,
                        "error_detail": str(exc),
                    })
                    self._bump_models_version()
            return False, f"Could not delete partial download: {exc}"
        with self.download_lock:
            if self.download_state.get("filename") == safe_name:
                self.download_state.update({
                    "active": False,
                    "status": "idle",
                    "id": None,
                    "filename": None,
                    "url": None,
                    "downloaded_bytes": 0,
                    "total_bytes": 0,
                    "pct": 0.0,
                    "speed_mbs": 0.0,
                    "eta_min": 0.0,
                    "error": None,
                    "error_recoverable": True,
                    "error_detail": None,
                })
            self._bump_models_version()
        return True, f"Deleted partial download {safe_name}.part"

    def _laptop_budget_for_tier(self, tier: str) -> Tuple[float, float]:
        _, total_vram = get_gpu_vram_gb()
        _, total_ram = get_system_memory_gb()
        presets = {
            "light": (0.0, 8.0),
            "mid": (4.0, 16.0),
            "pro": (8.0, 32.0),
        }
        return presets.get(tier, (total_vram, total_ram))

    def search_hf_models(self, query: str, tier: str = "auto") -> Dict[str, Any]:
        import requests
        q = (query or "").strip() or "Qwen3-30B-A3B GGUF"
        params = {
            "search": q,
            "filter": "gguf",
            "sort": "downloads",
            "direction": "-1",
            "limit": 12,
        }
        resp = requests.get("https://huggingface.co/api/models", params=params, timeout=12)
        resp.raise_for_status()
        items = resp.json()
        vram_gb, ram_gb = self._laptop_budget_for_tier(tier)
        results = []
        for it in items:
            rid = it.get("id") or it.get("modelId") or ""
            tags = it.get("tags") or []
            is_vision = any(t in ("image-text-to-text", "vision", "multimodal") for t in tags) or ("vl" in rid.lower() or "vision" in rid.lower())
            results.append({
                "id": rid,
                "downloads": int(it.get("downloads", 0)),
                "likes": int(it.get("likes", 0)),
                "vision": is_vision,
                "pipeline_tag": it.get("pipeline_tag") or "",
            })
        return {
            "query": q,
            "tier": tier,
            "vram_gb": round(vram_gb, 1),
            "ram_gb": round(ram_gb, 1),
            "results": results,
        }

    def list_hf_repo_ggufs(self, repo_id: str, tier: str = "auto") -> Dict[str, Any]:
        import requests
        rid = (repo_id or "").strip().strip("/")
        if not rid or "/" not in rid:
            raise ValueError("Invalid HuggingFace repo id")
        resp = requests.get(f"https://huggingface.co/api/models/{rid}", params={"blobs": "true"}, timeout=12)
        resp.raise_for_status()
        data = resp.json()
        vram_gb, ram_gb = self._laptop_budget_for_tier(tier)
        files = []
        for s in data.get("siblings", []):
            fname = s.get("rfilename", "")
            if not fname.lower().endswith(".gguf"):
                continue
            base_name = Path(fname).name
            split_fn = _detect_split_gguf_filename(base_name)
            is_split = split_fn is not None
            is_mmproj = _is_mmproj_gguf(Path(base_name))
            sz = int(s.get("size") or (s.get("lfs") or {}).get("size") or 0)
            sz_gb = round(sz / (1024 ** 3), 2) if sz > 0 else 0.0
            if sz_gb <= 0:
                fit = "Unknown"
            elif sz_gb <= max(2.0, vram_gb + ram_gb * 0.45):
                fit = "Fits Smoothly"
            elif sz_gb <= max(4.0, vram_gb + ram_gb * 0.85):
                fit = "3-Tier Streaming"
            else:
                fit = "Too Heavy"
            supported = not is_split
            unsupported_reason = (
                f"Multi-part split GGUF shard ({split_fn[0]}/{split_fn[1]}) — pick a single-file quant instead"
                if split_fn else None
            )
            files.append({
                "filename": base_name,
                "rfilename": fname,
                "size_gb": sz_gb,
                "fit": fit,
                "is_split": is_split,
                "split_part": split_fn[0] if split_fn else None,
                "split_total": split_fn[1] if split_fn else None,
                "is_mmproj": is_mmproj,
                "supported": supported,
                "unsupported_reason": unsupported_reason,
                "url": f"https://huggingface.co/{rid}/resolve/main/{quote(fname, safe='/')}",
            })
        files.sort(key=lambda x: (not x["supported"], x["is_mmproj"], x["size_gb"]))
        return {"repo": rid, "files": files}

    def start_model_install(
        self,
        quant: Optional[str] = None,
        image_preset: Optional[str] = None,
        url: Optional[str] = None,
        filename: Optional[str] = None,
        _from_queue: bool = False,
        _preverified_arch: Optional[str] = None,
    ) -> Tuple[bool, str]:
        dest_kind = "chat"
        target_id = quant or image_preset or "custom"
        verified_arch = _preverified_arch or "qwen3moe"
        has_llamacpp = bool(self._llamacpp_exe or _find_llama_server_exe())

        extra_companions: List[Dict[str, Any]] = []
        if quant:
            match = next((c for c in MODEL_CATALOG if c["id"] == quant), None)
            if not match:
                return False, f"Unknown quantization: {quant}"
            target_url = match["url"]
            target_name = match["filename"]
            dest_kind = "chat"
        elif image_preset:
            imatch = next((c for c in IMAGE_MODEL_CATALOG if c["id"] == image_preset), None)
            if not imatch:
                return False, f"Unknown image model preset: {image_preset}"
            dest_kind = "image"
            verified_arch = "sdcpp"
            IMAGE_MODELS_DIR.mkdir(parents=True, exist_ok=True)
            pack_items = [imatch]
            if not _from_queue:
                for cid in (imatch.get("companions") or []):
                    cobj = next((c for c in IMAGE_MODEL_CATALOG if c["id"] == cid), None)
                    if cobj is not None:
                        pack_items.append(cobj)
            missing_pack = [it for it in pack_items if not (IMAGE_MODELS_DIR / it["filename"]).exists()]
            if not missing_pack and not _from_queue:
                return False, f"{imatch['filename']} (and all companion files) are already installed."
            chosen = missing_pack[0] if missing_pack else imatch
            target_id = chosen["id"]
            target_url = chosen["url"]
            target_name = chosen["filename"]
            extra_companions = missing_pack[1:] if len(missing_pack) > 1 else []
        else:
            target_url = (url or "").strip()
            ok_url, url_err = _validate_custom_download_url(target_url)
            if not ok_url:
                return False, url_err
            raw_name = (filename or target_url.split("?")[0].rstrip("/").split("/")[-1] or "custom_model.gguf").strip()
            if not raw_name.endswith(".gguf"):
                raw_name += ".gguf"
            target_name = Path(raw_name).name
            if not _preverified_arch:
                ok_hdr, arch_lbl, hdr_err = _preflight_verify_remote_gguf(
                    target_url,
                    target_name,
                    has_llamacpp=has_llamacpp,
                )
                if not ok_hdr:
                    return False, hdr_err
                verified_arch = arch_lbl
            if verified_arch in IMAGE_GEN_GGUF_ARCHS:
                dest_kind = "image"

        dest_dir = IMAGE_MODELS_DIR if dest_kind == "image" else DEFAULT_30B_DIR
        dest_dir.mkdir(parents=True, exist_ok=True)
        final_check = dest_dir / target_name
        if final_check.exists() and not _from_queue:
            return False, f"{target_name} is already installed."

        part_path = dest_dir / (target_name + ".part")
        if part_path.exists() and part_path.stat().st_size >= 64:
            try:
                with open(part_path, "rb") as pf:
                    head64 = pf.read(65536)
                if dest_kind == "image":
                    ok_part, p_arch, part_err = _verify_sd_model_header(head64, target_name)
                    if not ok_part:
                        return False, part_err
                    verified_arch = p_arch
                else:
                    p_hdr = _parse_partial_gguf_header(head64)
                    ok_part, p_arch, part_err = _evaluate_gguf_header_support(p_hdr, target_name, has_llamacpp=has_llamacpp)
                    if not ok_part:
                        return False, part_err
                    if p_arch and p_arch != "gguf":
                        verified_arch = p_arch
            except Exception:
                pass

        arch_note = "vision projector" if verified_arch == "clip" else ("image/video pack" if dest_kind == "image" else verified_arch)

        def _enqueue_missing_companions_locked() -> int:
            added = 0
            existing_names = {self.download_state.get("filename")} | {q.get("filename") for q in self.download_queue}
            for comp in extra_companions:
                cname = comp["filename"]
                if cname in existing_names or (IMAGE_MODELS_DIR / cname).exists():
                    continue
                self.download_queue.append({
                    "queue_id": uuid.uuid4().hex[:10],
                    "id": comp["id"],
                    "filename": cname,
                    "url": comp["url"],
                    "dest_kind": "image",
                    "verified_arch": "sdcpp",
                    "queued_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                })
                existing_names.add(cname)
                added += 1
            if added > 0:
                self._save_download_queue()
            return added

        # If another download is active, enqueue instead of rejecting!
        with self.download_lock:
            if self.download_state["active"] and not _from_queue:
                already_active = (self.download_state.get("filename") == target_name)
                already_queued_idx = next(
                    (idx for idx, qit in enumerate(self.download_queue, 1) if qit.get("filename") == target_name),
                    None,
                )
                if not already_active and already_queued_idx is None:
                    q_entry = {
                        "queue_id": uuid.uuid4().hex[:10],
                        "id": target_id,
                        "filename": target_name,
                        "url": target_url,
                        "dest_kind": dest_kind,
                        "verified_arch": verified_arch,
                        "queued_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    }
                    self.download_queue.append(q_entry)
                    self._save_download_queue()
                comp_added = _enqueue_missing_companions_locked()
                if already_active and comp_added == 0:
                    return False, f"{target_name} is already downloading right now."
                if already_queued_idx is not None and comp_added == 0:
                    return False, f"{target_name} is already in the download queue (#{already_queued_idx})."
                self._bump_models_version()
                comp_txt = f" (+{comp_added} companion files queued)" if comp_added > 0 else ""
                return True, f"Verified ({arch_note}) — added {target_name} to download queue (#{len(self.download_queue)}){comp_txt}"

            prev_meta = self._read_part_meta(part_path) if part_path.exists() else {}
            prev_bytes = int(prev_meta.get("downloaded_bytes") or 0)
            prev_total = int(prev_meta.get("total_bytes") or 0)
            prev_pct = round(min(99.9, (prev_bytes / prev_total) * 100.0), 1) if prev_total > 0 else 0.0
            if prev_total > 0:
                rem_gb = max(0.0, (prev_total - prev_bytes) / (1024 ** 3))
                free_gb = _get_free_disk_gb(dest_dir)
                if free_gb > 0 and free_gb < rem_gb * 1.15:
                    return False, f"Not enough disk space: need ~{rem_gb * 1.15:.1f} GB free, only {free_gb:.1f} GB available."
            self._write_part_meta(target_name, target_id, target_url, total_bytes=prev_total, dest_dir=dest_dir, dest_kind=dest_kind)
            self.download_cancel.clear()
            self.download_state = {
                "active": True,
                "status": "queued",
                "id": target_id,
                "filename": target_name,
                "url": target_url,
                "dest_kind": dest_kind,
                "verified_arch": verified_arch,
                "downloaded_bytes": prev_bytes,
                "total_bytes": prev_total,
                "pct": prev_pct,
                "speed_mbs": 0.0,
                "eta_min": 0.0,
                "error": None,
                "error_recoverable": True,
                "error_detail": None,
            }
            comp_added = _enqueue_missing_companions_locked()
            self._bump_models_version()

        t = threading.Thread(
            target=self._download_worker,
            args=(target_id, target_name, target_url, dest_kind),
            name="model-downloader",
            daemon=True,
        )
        t.start()
        comp_txt = f" (+{comp_added} companion files auto-queued)" if comp_added > 0 else ""
        return True, f"Verified ({arch_note}) — downloading {target_name}{comp_txt}"

    def _download_worker(self, target_id: str, filename: str, url: str, dest_kind: str = "chat"):
        try:
            import requests
            dest_dir = IMAGE_MODELS_DIR if dest_kind == "image" else DEFAULT_30B_DIR
            dest_dir.mkdir(parents=True, exist_ok=True)
            final_path = dest_dir / filename
            part_path = dest_dir / (filename + ".part")

            if final_path.exists():
                with self.download_lock:
                    self.download_state.update({
                        "active": False,
                        "status": "ready",
                        "pct": 100.0,
                        "downloaded_bytes": final_path.stat().st_size,
                        "total_bytes": final_path.stat().st_size,
                        "speed_mbs": 0.0,
                        "eta_min": 0.0,
                        "error": None,
                        "error_recoverable": True,
                        "error_detail": None,
                    })
                    self._bump_models_version()
                return

            head = requests.head(url, allow_redirects=True, timeout=(15, 30))
            head.raise_for_status()
            total_bytes = int(head.headers.get("Content-Length", 0))
            existing = part_path.stat().st_size if part_path.exists() else 0
            headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}

            session_start = time.perf_counter()
            downloaded_session = 0

            with requests.get(url, headers=headers, stream=True, timeout=(20, 60)) as resp:
                if existing > 0 and resp.status_code == 200:
                    existing = 0
                    mode = "wb"
                elif resp.status_code in (200, 206):
                    mode = "ab" if existing > 0 else "wb"
                else:
                    resp.raise_for_status()
                    mode = "wb"

                if total_bytes == 0:
                    total_bytes = existing + int(resp.headers.get("Content-Length", 0))

                # Preflight disk check once remote size is known
                if total_bytes > existing:
                    rem_gb = (total_bytes - existing) / (1024 ** 3)
                    free_gb = _get_free_disk_gb(DEFAULT_30B_DIR)
                    if free_gb > 0 and free_gb < rem_gb * 1.15:
                        with self.download_lock:
                            self.download_state.update({
                                "active": False,
                                "status": "error",
                                "error": f"Low disk space: need ~{rem_gb * 1.15:.1f} GB free, only {free_gb:.1f} GB available.",
                                "error_recoverable": False,
                                "error_detail": None,
                            })
                            self._bump_models_version()
                        return

                self._write_part_meta(filename, target_id, url, total_bytes=total_bytes, dest_dir=dest_dir, dest_kind=dest_kind)
                with self.download_lock:
                    self.download_state.update({
                        "status": "downloading",
                        "downloaded_bytes": existing,
                        "total_bytes": total_bytes,
                        "pct": round((existing / total_bytes * 100.0), 1) if total_bytes else 0.0,
                        "error": None,
                        "error_detail": None,
                    })
                    self._bump_models_version()

                last_upd = 0.0
                checked_magic = (existing >= 4)
                with open(part_path, mode) as f:
                    for chunk in resp.iter_content(chunk_size=262144):
                        if self.download_cancel.is_set():
                            f.flush()
                            pct_now = round((existing / total_bytes * 100.0), 1) if total_bytes else 0.0
                            with self.download_lock:
                                self.download_state.update({
                                    "active": False,
                                    "status": "paused",
                                    "downloaded_bytes": existing,
                                    "total_bytes": total_bytes,
                                    "pct": pct_now,
                                    "speed_mbs": 0.0,
                                    "eta_min": 0.0,
                                })
                                self._bump_models_version()
                            return
                        if not chunk:
                            continue
                        if not checked_magic and len(chunk) >= 16 and existing == 0:
                            checked_magic = True
                            with self.download_lock:
                                self.download_state["status"] = "verifying"
                                self._bump_models_version()
                            is_st = filename.lower().endswith(".safetensors") and dest_kind == "image"
                            valid_first = _is_valid_safetensors_header(chunk[:64]) if is_st else (chunk[:4] == b"GGUF")
                            if not valid_first:
                                with self.download_lock:
                                    self.download_state.update({
                                        "active": False,
                                        "status": "error",
                                        "error": "This URL did not return a valid model file (wrong file format or login wall).",
                                        "error_recoverable": False,
                                        "error_detail": "Invalid safetensors header" if is_st else "Invalid GGUF magic header",
                                    })
                                    self._bump_models_version()
                                return
                            with self.download_lock:
                                self.download_state["status"] = "downloading"
                                self._bump_models_version()
                        f.write(chunk)
                        existing += len(chunk)
                        downloaded_session += len(chunk)
                        now = time.perf_counter()
                        if now - last_upd >= 0.4:
                            elapsed = max(1e-3, now - session_start)
                            speed_mbs = (downloaded_session / (1024 * 1024)) / elapsed
                            rem_mb = max(0, total_bytes - existing) / (1024 * 1024)
                            eta_min = (rem_mb / speed_mbs / 60.0) if speed_mbs > 0 else 0.0
                            pct = (existing / total_bytes * 100.0) if total_bytes else 0.0
                            with self.download_lock:
                                self.download_state.update({
                                    "downloaded_bytes": existing,
                                    "total_bytes": total_bytes,
                                    "pct": round(pct, 1),
                                    "speed_mbs": round(speed_mbs, 2),
                                    "eta_min": round(eta_min, 1),
                                })
                                self._bump_models_version()
                            last_upd = now
                    f.flush()

            with self.download_lock:
                self.download_state.update({
                    "status": "verifying",
                    "speed_mbs": 0.0,
                    "eta_min": 0.0,
                })
                self._bump_models_version()
            if not part_path.exists() or part_path.stat().st_size < 4:
                with self.download_lock:
                    self.download_state.update({
                        "active": False,
                        "status": "error",
                        "error": "Downloaded file is empty or missing.",
                        "error_recoverable": False,
                        "error_detail": "Partial file missing or shorter than 4 bytes",
                    })
                    self._bump_models_version()
                return
            with open(part_path, "rb") as vf:
                head_bytes = vf.read(65536)
            if dest_kind == "image":
                ok_final, final_arch, final_err = _verify_sd_model_header(head_bytes, filename)
            else:
                parsed_final = _parse_partial_gguf_header(head_bytes)
                has_llamacpp = bool(self._llamacpp_exe or _find_llama_server_exe())
                ok_final, final_arch, final_err = _evaluate_gguf_header_support(
                    parsed_final,
                    filename=filename,
                    has_llamacpp=has_llamacpp,
                )
            if not ok_final:
                with self.download_lock:
                    self.download_state.update({
                        "active": False,
                        "status": "error",
                        "error": final_err,
                        "error_recoverable": False,
                        "error_detail": f"Unsupported or invalid GGUF ({final_arch})",
                    })
                    self._bump_models_version()
                return

            part_path.rename(final_path)
            self._cleanup_part_meta(filename, dest_dir=dest_dir)
            with self.download_lock:
                self.download_state.update({
                    "active": False,
                    "status": "ready",
                    "downloaded_bytes": final_path.stat().st_size,
                    "total_bytes": final_path.stat().st_size,
                    "pct": 100.0,
                    "speed_mbs": 0.0,
                    "eta_min": 0.0,
                    "error": None,
                    "error_recoverable": True,
                    "error_detail": None,
                })
                self._bump_models_version()
            # Automatically advance to the next item in the download queue!
            self._pop_and_start_next_queued_download()
        except Exception as exc:
            msg = str(exc)
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            if status_code in (401, 403, 404, 410):
                recoverable = False
                user_msg = f"File not accessible or removed (HTTP {status_code}). Check the link or delete this partial download."
            elif status_code == 429:
                recoverable = True
                user_msg = "HuggingFace rate-limited the request (429). Wait a moment and click Resume."
            else:
                recoverable = True
                user_msg = f"Network error — your progress is saved. Click Resume to continue. ({type(exc).__name__})"
            with self.download_lock:
                self.download_state.update({
                    "active": False,
                    "status": "error",
                    "error": user_msg,
                    "error_detail": msg,
                    "error_recoverable": recoverable,
                })
                self._bump_models_version()

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.stop_event.set()
        try:
            self.memory.record_turns_summary(self.session_turns)
        except Exception:
            pass
        if self.model is not None:
            try:
                self.model.close()
            except Exception:
                pass
        self._stop_sd_proc()
        self._stop_llamacpp_server()
        self.tunnel.stop()
        if self.backend == "ollama" and self.ollama_model:
            self._ollama_unload_model(self.ollama_model)
        if self._ollama_proc is not None and self._ollama_proc.poll() is None:
            try:
                self._ollama_proc.terminate()
            except Exception:
                pass


def make_handler(state: EngineState):
    class WebUIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args):
            # Keep terminal output clean; log only non-200/errors if needed.
            pass

        def _is_valid_host(self) -> bool:
            host_hdr = (self.headers.get("Host") or "").strip().lower()
            if not host_hdr:
                return True
            if host_hdr.startswith("["):
                host_only = host_hdr.split("]")[0].lstrip("[")
            else:
                host_only = host_hdr.split(":")[0]
            return host_only in ALLOWED_HOSTS

        def _is_loopback_client(self) -> bool:
            cip = str(self.client_address[0] or "").strip()
            return cip in ("127.0.0.1", "::1", "::ffff:127.0.0.1")

        def _is_direct_local_desktop(self) -> bool:
            """True ONLY for direct local desktop requests (blocks LAN & reverse-proxy/tunnel access to admin UI)."""
            if not self._is_loopback_client() or not self._is_valid_host():
                return False
            for proxy_hdr in ("Cf-Connecting-Ip", "Cf-Ray", "X-Forwarded-For", "X-Forwarded-Host", "Forwarded"):
                if self.headers.get(proxy_hdr):
                    return False
            return True

        def _send_v1_json(self, code: int, payload: Dict[str, Any]):
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self._send_security_headers(include_csp=False)
            self.end_headers()
            self.wfile.write(raw)

        def _authorize_v1_request(self) -> bool:
            if not state.api_hub.export_enabled:
                self._send_v1_json(
                    HTTPStatus.FORBIDDEN,
                    {"error": {"message": "Remote API Export is currently disabled on this host. Enable it in Settings -> API & Remote Hub.", "type": "permission_error"}},
                )
                return False
            if not self._is_loopback_client() and not state.api_hub.export_lan_enabled:
                self._send_v1_json(
                    HTTPStatus.FORBIDDEN,
                    {"error": {"message": "LAN access is disabled on this host. Enable 'Allow Wi-Fi / LAN Devices' in Settings -> API & Remote Hub.", "type": "permission_error"}},
                )
                return False
            auth_hdr = self.headers.get("Authorization") or ""
            if not verify_bearer_token(auth_hdr, state.api_hub.export_api_key):
                self._send_v1_json(
                    HTTPStatus.UNAUTHORIZED,
                    {"error": {"message": "Invalid or missing Bearer API key.", "type": "authentication_error"}},
                )
                return False
            return True

        def do_OPTIONS(self):
            path = urlparse(self.path).path
            if path.startswith("/v1/") or path == "/v1":
                self.send_response(HTTPStatus.NO_CONTENT)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Max-Age", "86400")
                self.end_headers()
                return
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden"})

        def _send_security_headers(self, include_csp: bool = False):
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            if include_csp:
                self.send_header("Content-Security-Policy", CSP_POLICY)

        def _etag_matches(self, etag: str) -> bool:
            inm = self.headers.get("If-None-Match")
            if not inm:
                return False
            target_norm = etag[2:] if etag.startswith("W/") else etag
            for token in inm.split(","):
                t = token.strip()
                if t == "*":
                    return True
                t_norm = t[2:] if t.startswith("W/") else t
                if t == etag or t_norm == target_norm:
                    return True
            return False

        def _send_not_modified(self, etag: str):
            self.send_response(HTTPStatus.NOT_MODIFIED)
            self.send_header("ETag", etag)
            self.send_header("Cache-Control", "no-store")
            self._send_security_headers(include_csp=False)
            self.end_headers()

        def _send_json(self, code: int, payload: Dict[str, Any], etag: Optional[str] = None):
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            if etag:
                self.send_header("ETag", etag)
            self._send_security_headers(include_csp=False)
            self.end_headers()
            self.wfile.write(raw)

        def _send_static_file(self, file_path: Path, include_csp: bool = False):
            data = file_path.read_bytes()
            ext = file_path.suffix.lower()
            content_type = STATIC_MIME_TYPES.get(ext, "application/octet-stream")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self._send_security_headers(include_csp=include_csp)
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> Optional[Dict[str, Any]]:
            length_hdr = self.headers.get("Content-Length")
            if not length_hdr:
                return {}
            try:
                length = int(length_hdr)
            except ValueError:
                return None
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw.decode("utf-8"))
                return data if isinstance(data, dict) else None
            except Exception:
                return None

        def _send_sse(self, event: Dict[str, Any]) -> bool:
            line = f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode("utf-8")
            try:
                self.wfile.write(line)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return False

        def do_GET(self):
            path = urlparse(self.path).path

            # OpenAI-Compatible Exported /v1/* Routes (accessible via localhost, LAN, or Public Tunnel with API Key)
            if path in ("/v1/models", "/v1/models/"):
                if not self._authorize_v1_request():
                    return
                self._send_v1_json(HTTPStatus.OK, {"object": "list", "data": state.list_exported_v1_models()})
                return

            if path in ("/v1/health", "/v1"):
                if not self._authorize_v1_request():
                    return
                self._send_v1_json(HTTPStatus.OK, {
                    "ok": True,
                    "service": "Local MoE Studio API",
                    "active_model": state.model_name,
                    "backend": state.backend,
                    "status": state.status,
                })
                return

            if not self._is_direct_local_desktop():
                if path in ("/", "/index.html"):
                    self._send_v1_json(HTTPStatus.OK, {
                        "service": "Local MoE Studio — OpenAI-Compatible API Server",
                        "base_url": "/v1",
                        "endpoints": ["/v1/models", "/v1/chat/completions", "/v1/images/generations"],
                        "note": "Desktop Admin UI is restricted to the host machine. Authenticate to /v1/* with Authorization: Bearer <sk-moe-...>.",
                    })
                    return
                self._send_v1_json(HTTPStatus.FORBIDDEN, {"error": "Desktop admin route is restricted to localhost."})
                return

            if path in ("/", "/index.html"):
                if not UI_INDEX_PATH.exists():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "ui/index.html not found"})
                    return
                self._send_static_file(UI_INDEX_PATH, include_csp=True)
                return

            if path == "/styles.css":
                target, code = _resolve_safe_child(UI_DIR, "styles.css", allow_subdirs=False)
                if target is None:
                    self._send_json(code, {"error": "ui/styles.css not found"})
                    return
                self._send_static_file(target, include_csp=False)
                return

            if path.startswith("/js/"):
                rel = path[len("/js/"):]
                target, code = _resolve_safe_child(UI_DIR / "js", rel, allow_subdirs=True)
                if target is None:
                    msg = "Forbidden" if code == HTTPStatus.FORBIDDEN else "Script not found"
                    self._send_json(code, {"error": msg})
                    return
                self._send_static_file(target, include_csp=False)
                return

            if path.startswith("/api/attachments/"):
                raw_name = path[len("/api/attachments/"):]
                target, code = _resolve_safe_child(ATTACHMENTS_DIR, raw_name, allow_subdirs=False)
                if target is None:
                    msg = "Invalid attachment filename" if code == HTTPStatus.FORBIDDEN else "Attachment not found"
                    self._send_json(code, {"error": msg})
                    return
                total_len = target.stat().st_size
                ext = target.suffix.lower()
                mime = ALLOWED_ATTACHMENT_EXTS.get(ext) or STATIC_MIME_TYPES.get(ext) or "application/octet-stream"
                range_hdr = (self.headers.get("Range") or "").strip()
                if ext != ".svg" and range_hdr.startswith("bytes=") and total_len > 0:
                    m_rng = re.match(r"^bytes=(\d*)-(\d*)$", range_hdr)
                    if m_rng:
                        s_raw, e_raw = m_rng.group(1), m_rng.group(2)
                        start_b = int(s_raw) if s_raw else 0
                        end_b = int(e_raw) if e_raw else (total_len - 1)
                        end_b = min(end_b, total_len - 1)
                        if 0 <= start_b <= end_b:
                            with open(target, "rb") as rf:
                                rf.seek(start_b)
                                chunk_data = rf.read(end_b - start_b + 1)
                            self.send_response(HTTPStatus.PARTIAL_CONTENT)
                            self.send_header("Content-Type", mime)
                            self.send_header("Accept-Ranges", "bytes")
                            self.send_header("Content-Range", f"bytes {start_b}-{end_b}/{total_len}")
                            self.send_header("Content-Length", str(len(chunk_data)))
                            self.send_header("Cache-Control", "private, max-age=86400")
                            self._send_security_headers(include_csp=False)
                            self.end_headers()
                            self.wfile.write(chunk_data)
                            return
                data = target.read_bytes()
                self.send_response(HTTPStatus.OK)
                if ext == ".svg":
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Disposition", f'attachment; filename="{target.name}"')
                else:
                    self.send_header("Content-Type", mime)
                    self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "private, max-age=86400")
                self._send_security_headers(include_csp=False)
                self.end_headers()
                self.wfile.write(data)
                return

            if path == "/api/status":
                ver = state.get_status_version()
                etag = f'W/"{ver}"'
                if self._etag_matches(etag):
                    self._send_not_modified(etag)
                    return
                payload = state.get_status_payload()
                self._send_json(HTTPStatus.OK, payload, etag=f'W/"{payload["version"]}"')
                return

            if path == "/api/memory":
                self._send_json(HTTPStatus.OK, state.get_memory_payload())
                return

            if path == "/api/settings":
                self._send_json(HTTPStatus.OK, state.get_settings_payload())
                return

            if path == "/api/api_hub":
                self._send_json(HTTPStatus.OK, state.get_api_hub_payload())
                return

            if path == "/api/models":
                ver = state.get_models_version()
                etag = f'W/"{ver}"'
                if self._etag_matches(etag):
                    self._send_not_modified(etag)
                    return
                payload = state.get_models_payload()
                self._send_json(HTTPStatus.OK, payload, etag=f'W/"{payload["version"]}"')
                return

            if path == "/api/chats":
                self._send_json(HTTPStatus.OK, {
                    "chats": state.chat_history.list_chats(),
                    "active_chat_id": state.active_chat_id,
                })
                return

            if path.startswith("/api/chats/"):
                chat_id = path.split("/api/chats/", 1)[1].strip("/")
                chat = state.chat_history.get_chat(chat_id)
                if chat is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Chat not found"})
                    return
                self._send_json(HTTPStatus.OK, {"chat": chat, "active_chat_id": state.active_chat_id})
                return

            if path == "/api/models/search":
                qs = parse_qs(urlparse(self.path).query)
                q = (qs.get("q") or [""])[0]
                tier = (qs.get("tier") or ["auto"])[0]
                try:
                    self._send_json(HTTPStatus.OK, state.search_hf_models(q, tier))
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_GATEWAY, {"error": f"HuggingFace search failed: {exc}"})
                return

            if path == "/api/models/files":
                qs = parse_qs(urlparse(self.path).query)
                repo = (qs.get("repo") or [""])[0]
                tier = (qs.get("tier") or ["auto"])[0]
                try:
                    self._send_json(HTTPStatus.OK, state.list_hf_repo_ggufs(repo, tier))
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_GATEWAY, {"error": f"Failed to fetch repo files: {exc}"})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

        def do_POST(self):
            path = urlparse(self.path).path

            # OpenAI-Compatible Exported /v1/* POST Endpoints
            if path in ("/v1/chat/completions", "/v1/chat/completions/"):
                if not self._authorize_v1_request():
                    return
                body = self._read_json_body()
                if body is None:
                    self._send_v1_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "Invalid JSON body", "type": "invalid_request_error"}})
                    return
                messages = body.get("messages")
                if not isinstance(messages, list) or not messages:
                    self._send_v1_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "'messages' must be a non-empty array.", "type": "invalid_request_error"}})
                    return
                want_stream = bool(body.get("stream", False))
                raw_max = body.get("max_tokens") or body.get("max_completion_tokens") or state.default_max_tokens
                try:
                    max_tok = max(1, min(4096, int(raw_max)))
                except (TypeError, ValueError):
                    max_tok = state.default_max_tokens
                try:
                    temp = max(0.0, min(2.0, float(body.get("temperature", state.default_temperature))))
                except (TypeError, ValueError):
                    temp = state.default_temperature
                try:
                    top_p = max(0.05, min(1.0, float(body.get("top_p", state.top_p))))
                except (TypeError, ValueError):
                    top_p = state.top_p

                comp_id = f"chatcmpl-{uuid.uuid4().hex[:20]}"
                created_ts = int(time.time())
                model_label = str(body.get("model") or state.model_name)

                if not want_stream:
                    try:
                        chunks: List[str] = []
                        p_toks = 0
                        c_toks = 0
                        for delta, pt, ct in state.stream_local_export_completion(messages, max_tok, temp, top_p):
                            if delta:
                                chunks.append(delta)
                            p_toks = pt or p_toks
                            c_toks = ct or c_toks
                        full_text = "".join(chunks)
                        self._send_v1_json(HTTPStatus.OK, {
                            "id": comp_id,
                            "object": "chat.completion",
                            "created": created_ts,
                            "model": model_label,
                            "choices": [{
                                "index": 0,
                                "message": {"role": "assistant", "content": full_text},
                                "finish_reason": "stop",
                            }],
                            "usage": {
                                "prompt_tokens": p_toks,
                                "completion_tokens": c_toks,
                                "total_tokens": p_toks + c_toks,
                            },
                        })
                    except Exception as exc:
                        self._send_v1_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": str(exc), "type": "server_error"}})
                    return

                # Streaming OpenAI SSE response
                self.close_connection = True
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("Access-Control-Allow-Origin", "*")
                self._send_security_headers(include_csp=False)
                self.end_headers()

                def _write_oai_chunk(obj: Any) -> bool:
                    raw_line = (f"data: {obj}\n\n" if isinstance(obj, str) else f"data: {json.dumps(obj, ensure_ascii=False)}\n\n").encode("utf-8")
                    try:
                        self.wfile.write(raw_line)
                        self.wfile.flush()
                        return True
                    except OSError:
                        return False

                _write_oai_chunk({
                    "id": comp_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": model_label,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                })
                try:
                    for delta, _pt, _ct in state.stream_local_export_completion(messages, max_tok, temp, top_p):
                        if delta:
                            if not _write_oai_chunk({
                                "id": comp_id,
                                "object": "chat.completion.chunk",
                                "created": created_ts,
                                "model": model_label,
                                "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                            }):
                                break
                    _write_oai_chunk({
                        "id": comp_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": model_label,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    })
                    _write_oai_chunk("[DONE]")
                except Exception as exc:
                    _write_oai_chunk({"error": {"message": str(exc), "type": "server_error"}})
                return

            if path in ("/v1/images/generations", "/v1/images/generations/"):
                if not self._authorize_v1_request():
                    return
                body = self._read_json_body()
                if body is None:
                    self._send_v1_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "Invalid JSON body", "type": "invalid_request_error"}})
                    return
                img_prompt = str(body.get("prompt") or "").strip()
                if not img_prompt:
                    self._send_v1_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "'prompt' is required.", "type": "invalid_request_error"}})
                    return
                try:
                    b64_png = state.generate_local_export_image_b64(img_prompt)
                    self._send_v1_json(HTTPStatus.OK, {
                        "created": int(time.time()),
                        "data": [{"b64_json": b64_png}],
                    })
                except Exception as exc:
                    self._send_v1_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": str(exc), "type": "server_error"}})
                return

            if not self._is_direct_local_desktop():
                self._send_v1_json(HTTPStatus.FORBIDDEN, {"error": "Desktop admin route is restricted to localhost."})
                return

            if path == "/api/api_hub/save":
                body = self._read_json_body()
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                state.api_hub.update(body)
                state._bump_models_version()
                self._send_json(HTTPStatus.OK, {"ok": True, **state.get_api_hub_payload()})
                return

            if path == "/api/api_hub/regen_key":
                new_key = state.api_hub.regenerate_export_key()
                self._send_json(HTTPStatus.OK, {"ok": True, "api_key": new_key, **state.get_api_hub_payload()})
                return

            if path == "/api/api_hub/test":
                body = self._read_json_body() or {}
                provider = str(body.get("provider") or "").strip().lower()
                raw_key = str(body.get("api_key") or "").strip()
                if not raw_key or "•" in raw_key:
                    raw_key = state.api_hub.get_provider_key(provider)
                base_u = str(body.get("base_url") or state.api_hub.openai_base_url).strip()
                custom_m = str(body.get("model_id") or "").strip()
                ok_t, msg_t, discovered = test_cloud_provider(provider, raw_key, base_url=base_u, model_id=custom_m)
                if ok_t and provider == "openai" and discovered:
                    state.api_hub.discovered_openai_models = discovered[:25]
                    state.api_hub.save()
                    state._bump_models_version()
                self._send_json(HTTPStatus.OK if ok_t else HTTPStatus.BAD_REQUEST, {
                    "ok": ok_t,
                    "message": msg_t,
                    "discovered_models": discovered,
                    **state.get_api_hub_payload(),
                })
                return

            if path == "/api/api_hub/tunnel":
                body = self._read_json_body() or {}
                action = str(body.get("action") or "start").strip().lower()
                if action == "stop":
                    state.tunnel.stop()
                    self._send_json(HTTPStatus.OK, {"ok": True, "message": "Public tunnel stopped.", **state.get_api_hub_payload()})
                    return
                if not state.api_hub.export_enabled:
                    state.api_hub.export_enabled = True
                    state.api_hub.save()
                ok_tun, msg_tun = state.tunnel.start(state.server_port)
                self._send_json(HTTPStatus.OK if ok_tun else HTTPStatus.INTERNAL_SERVER_ERROR, {
                    "ok": ok_tun,
                    "message": msg_tun,
                    **state.get_api_hub_payload(),
                })
                return

            if path == "/api/stop":
                state.stop_event.set()
                self._send_json(HTTPStatus.OK, {"ok": True})
                return

            if path == "/api/extract_pdf":
                body = self._read_json_body()
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                b64 = str(body.get("data", ""))
                filename = str(body.get("filename", "document.pdf"))
                if not b64:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "No PDF data provided"})
                    return
                try:
                    raw = base64.b64decode(b64)
                    text, pages = extract_pdf_text(raw)
                    if not text:
                        self._send_json(HTTPStatus.OK, {
                            "ok": False,
                            "filename": filename,
                            "pages": pages,
                            "error": "No extractable text found (PDF may be scanned/image-only or encrypted).",
                        })
                        return
                    self._send_json(HTTPStatus.OK, {
                        "ok": True,
                        "filename": filename,
                        "pages": pages,
                        "text": text,
                    })
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Failed to parse PDF: {exc}"})
                return

            if path == "/api/clear":
                if state.status == "generating":
                    self._send_json(HTTPStatus.CONFLICT, {"error": "Cannot clear while generating. Stop generation first."})
                    return
                self._send_json(HTTPStatus.OK, state.clear_chat())
                return

            if path == "/api/memory":
                body = self._read_json_body()
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                text = str(body.get("text", "")).strip()
                category = str(body.get("category", "note")).strip() or "note"
                if not text:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Memory text is required"})
                    return
                if state.status == "generating":
                    self._send_json(HTTPStatus.CONFLICT, {"error": "Wait for generation to finish before editing memory."})
                    return
                self._send_json(HTTPStatus.OK, state.add_memory(text, category))
                return

            if path == "/api/memory/forget":
                body = self._read_json_body()
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                if state.status == "generating":
                    self._send_json(HTTPStatus.CONFLICT, {"error": "Wait for generation to finish before editing memory."})
                    return
                target = str(body.get("target", "all")).strip() or "all"
                self._send_json(HTTPStatus.OK, state.forget_memory(target))
                return

            if path == "/api/settings":
                body = self._read_json_body()
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                if state.status == "generating":
                    self._send_json(HTTPStatus.CONFLICT, {"error": "Wait for generation to finish."})
                    return
                self._send_json(HTTPStatus.OK, state.update_settings(body))
                return

            if path == "/api/models/install":
                body = self._read_json_body()
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                ok, msg = state.start_model_install(
                    quant=body.get("quant"),
                    image_preset=body.get("image_preset"),
                    url=body.get("url"),
                    filename=body.get("filename"),
                )
                self._send_json(HTTPStatus.OK if ok else HTTPStatus.CONFLICT, {"ok": ok, "message": msg})
                return

            if path == "/api/models/queue_remove":
                body = self._read_json_body()
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                target_q = str(body.get("queue_id") or body.get("filename") or "").strip()
                ok, msg = state.remove_from_download_queue(target_q)
                self._send_json(HTTPStatus.OK if ok else HTTPStatus.NOT_FOUND, {"ok": ok, "message": msg})
                return

            if path == "/api/models/queue_clear":
                self._send_json(HTTPStatus.OK, state.clear_download_queue())
                return

            if path == "/api/models/select_image":
                body = self._read_json_body()
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                p = Path(str(body.get("path") or "").strip())
                if not p.exists() or p.resolve().parent != IMAGE_MODELS_DIR.resolve():
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Image model not found in models_image/."})
                    return
                state._selected_image_model = p
                state._bump_models_version()
                self._send_json(HTTPStatus.OK, {"ok": True, "active_image_model": p.name})
                return

            if path == "/api/models/cancel":
                with state.download_lock:
                    if state.download_state.get("active"):
                        state.download_state["status"] = "pausing"
                        state._bump_models_version()
                state.download_cancel.set()
                for _ in range(15):
                    with state.download_lock:
                        if not state.download_state["active"]:
                            break
                    time.sleep(0.1)
                self._send_json(HTTPStatus.OK, {"ok": True})
                return

            if path == "/api/models/resume":
                with state.download_lock:
                    url = state.download_state.get("url")
                    fname = state.download_state.get("filename")
                    qid = state.download_state.get("id")
                    dkind = state.download_state.get("dest_kind") or "chat"
                ok, msg = state.start_model_install(
                    quant=qid if (qid and qid != "custom" and dkind == "chat") else None,
                    image_preset=qid if (qid and qid != "custom" and dkind == "image") else None,
                    url=url,
                    filename=fname,
                )
                self._send_json(HTTPStatus.OK if ok else HTTPStatus.CONFLICT, {"ok": ok, "message": msg})
                return

            if path == "/api/models/delete_part":
                body = self._read_json_body()
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                ok, msg = state.delete_model_part(str(body.get("filename", "")))
                self._send_json(HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST, {"ok": ok, "message": msg})
                return

            if path == "/api/models/delete":
                body = self._read_json_body()
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                ok, msg = state.delete_installed_model(str(body.get("path", "")))
                self._send_json(HTTPStatus.OK if ok else HTTPStatus.CONFLICT, {"ok": ok, "message": msg})
                return

            if path == "/api/client_error":
                body = self._read_json_body() or {}
                print(
                    f"[UI Error] {body.get('msg', 'Unknown')} "
                    f"(line={body.get('line')}, col={body.get('col')})"
                )
                self._send_json(HTTPStatus.OK, {"ok": True})
                return

            if path == "/api/models/switch":
                body = self._read_json_body()
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                target_path = str(body.get("path", "")).strip()
                if not target_path:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Model path is required"})
                    return
                if not _is_ollama_target(target_path) and not is_cloud_target(target_path):
                    target_p = Path(target_path)
                    ok_target, _, target_err = _validate_switch_target(target_p)
                    if not ok_target:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": target_err})
                        return
                if state.status == "generating" or state.status == "loading":
                    self._send_json(HTTPStatus.CONFLICT, {"error": "Engine is busy."})
                    return
                done_ev = threading.Event()
                result_box: Dict[str, Any] = {}
                state._work_queue.put(("switch_model", target_path, done_ev, result_box))
                done_ev.wait()
                if result_box.get("ok"):
                    self._send_json(HTTPStatus.OK, {"ok": True, "model_name": state.model_name})
                else:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": result_box.get("error", "Switch failed")})
                return

            if path == "/api/chats/load":
                body = self._read_json_body()
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                if state.status == "generating":
                    self._send_json(HTTPStatus.CONFLICT, {"error": "Stop generation before switching chats."})
                    return
                chat_id = str(body.get("id", "")).strip()
                chat = state.load_chat(chat_id)
                if chat is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Chat not found"})
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, "chat": chat, "active_chat_id": state.active_chat_id})
                return

            if path == "/api/attachments":
                body = self._read_json_body()
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                raw_fname = str(body.get("filename", "")).strip()
                ext = Path(raw_fname).suffix.lower()
                if ext not in ALLOWED_ATTACHMENT_EXTS:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": f"Unsupported image extension '{ext or '(none)'}'. Allowed: png, jpg, jpeg, gif, webp, bmp."},
                    )
                    return
                b64 = str(body.get("data", "")).strip()
                if not b64:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "No image data provided"})
                    return
                if b64.lower().startswith("data:") and "," in b64:
                    data_hdr, b64 = b64.split(",", 1)
                    if "svg" in data_hdr.lower():
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "SVG uploads are not allowed."})
                        return
                b64_compact = "".join(b64.split())
                if len(b64_compact) > (MAX_ATTACHMENT_BYTES * 4) // 3 + 16:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Attachment exceeds 10 MB limit."})
                    return
                try:
                    raw_bytes = base64.b64decode(b64_compact, validate=True)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid base64 image data: {exc}"})
                    return
                if not raw_bytes or len(raw_bytes) > MAX_ATTACHMENT_BYTES:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Attachment must be between 1 byte and 10 MB."})
                    return
                if b"<svg" in raw_bytes[:512].lower():
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "SVG content is not allowed."})
                    return
                ATTACHMENTS_DIR.mkdir(parents=True, exist_ok=True)
                att_id = f"{uuid.uuid4().hex}{ext}"
                dest = (ATTACHMENTS_DIR / att_id).resolve()
                if dest.parent != ATTACHMENTS_DIR.resolve():
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid attachment destination."})
                    return
                dest.write_bytes(raw_bytes)
                self._send_json(HTTPStatus.OK, {
                    "ok": True,
                    "id": att_id,
                    "url": f"/api/attachments/{att_id}",
                    "mime": ALLOWED_ATTACHMENT_EXTS[ext],
                    "size": len(raw_bytes),
                })
                return

            if path == "/api/chats/rename":
                body = self._read_json_body()
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                chat_id = str(body.get("id", "")).strip()
                title = str(body.get("title", "")).strip()
                if not title:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Title cannot be empty"})
                    return
                if not chat_id:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Chat id is required"})
                    return
                try:
                    res = state.rename_chat(chat_id, title)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                if res is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Chat not found"})
                    return
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/chats/delete":
                body = self._read_json_body()
                if body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                    return
                if state.status == "generating":
                    self._send_json(HTTPStatus.CONFLICT, {"error": "Stop generation before deleting a chat."})
                    return
                chat_id = str(body.get("id", "")).strip()
                self._send_json(HTTPStatus.OK, state.delete_chat(chat_id))
                return

            if path == "/api/chat":
                self._handle_chat()
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

        def _handle_chat(self):
            body = self._read_json_body()
            if body is None:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                return

            prompt = str(body.get("prompt", "")).strip()
            if not prompt:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Prompt cannot be empty"})
                return

            video_mode = bool(body.get("video_mode"))
            image_mode = bool(body.get("image_mode")) and not video_mode
            if video_mode and _parse_video_gen_prompt(prompt) is None:
                prompt = f"/video {prompt}"
            elif image_mode and _parse_image_gen_prompt(prompt) is None:
                prompt = f"/image {prompt}"
            is_media_req = (_parse_image_gen_prompt(prompt) is not None) or (_parse_video_gen_prompt(prompt) is not None)

            display_text = str(body.get("display_text", prompt))
            raw_atts = body.get("attachments_meta")
            attachments_meta = raw_atts if isinstance(raw_atts, list) else []
            request_id = str(body.get("request_id") or uuid.uuid4().hex[:10])

            try:
                max_tokens = max(1, min(4096, int(body.get("max_tokens", 300))))
            except (TypeError, ValueError):
                max_tokens = 300

            try:
                temperature = max(0.0, min(2.0, float(body.get("temperature", 0.7))))
            except (TypeError, ValueError):
                temperature = 0.7

            engine_ready = (
                is_media_req
                or (state.backend == "cloud" and bool(state.cloud_provider) and bool(state.cloud_model))
                or (state.backend == "ollama" and bool(state.ollama_model))
                or (state.backend == "llamacpp" and state._llamacpp_proc is not None and state._llamacpp_proc.poll() is None)
                or (state.model is not None and state.planner is not None)
            )
            if not is_media_req and (state.status == "loading" or not engine_ready):
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Model is still loading. Please wait a moment."})
                return
            if not is_media_req and state.status == "error":
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": state.error_msg or "Model failed to load."})
                return

            if not state.gen_lock.acquire(blocking=False):
                self._send_json(HTTPStatus.CONFLICT, {"error": "Engine is already generating a response."})
                return

            self.close_connection = True
            state.stop_event.clear()
            state.status = "generating"
            state._bump_status_version()

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            evt_q: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
            state._work_queue.put(("chat", prompt, display_text, attachments_meta, max_tokens, temperature, request_id, evt_q))

            while True:
                evt = evt_q.get()
                if evt is None:
                    break
                if not self._send_sse(evt):
                    state.stop_event.set()
                    break

    return WebUIHandler


class ReuseThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True





ROOT_DIR = Path(__file__).resolve().parent
APP_PROFILE_DIR = ROOT_DIR / ".app_profile"


def find_free_port(preferred: int = 7860, host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, preferred))
            return preferred
        except OSError:
            s.bind((host, 0))
            return s.getsockname()[1]


def find_app_browser() -> Optional[str]:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    for name in ("msedge", "chrome", "chromium"):
        found = shutil.which(name)
        if found:
            return found
    return None


def main():
    parser = argparse.ArgumentParser(description="Launch Local MoE Studio as a Desktop App")
    parser.add_argument("--gguf", type=str, default=str(find_30b_gguf()), help="Path to Qwen3-30B-A3B GGUF file")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host interface to bind")
    parser.add_argument("--port", type=int, default=7860, help="Preferred HTTP port")
    parser.add_argument("--hot-experts", type=int, default=None, help="Optional upper cap on Active VRAM experts")
    parser.add_argument("--warm-experts", type=int, default=None, help="Optional upper cap on Warm RAM experts")
    parser.add_argument("--preload", action="store_true", help="Pre-warm experts at startup instead of on-demand")
    parser.add_argument("--memory-file", type=str, default="user_memory.json", help="Long-term memory JSON path")
    parser.add_argument("--profile-file", type=str, default="expert_profiles.json", help="Learned MoE expert profile path")
    parser.add_argument("--width", type=int, default=1280, help="App window width")
    parser.add_argument("--height", type=int, default=840, help="App window height")
    args = parser.parse_args()

    bind_host = "0.0.0.0" if args.host == "127.0.0.1" else args.host
    try:
        port = find_free_port(args.port, bind_host)
        state = EngineState(args)
        state.server_port = port
        server = ReuseThreadingHTTPServer((bind_host, port), make_handler(state))
    except OSError:
        bind_host = "127.0.0.1"
        port = find_free_port(args.port, bind_host)
        state = EngineState(args)
        state.server_port = port
        server = ReuseThreadingHTTPServer((bind_host, port), make_handler(state))
    local_host = "127.0.0.1" if bind_host == "0.0.0.0" else bind_host
    url = f"http://{local_host}:{port}"

    print("=" * 76)
    print(" LOCAL MoE STUDIO — DESKTOP APP MODE")
    print("=" * 76)
    print(f"[App] URL:   {url}")
    print(f"[App] Model: {state.gguf_path}")

    srv_thread = threading.Thread(target=server.serve_forever, name="http-server", daemon=True)
    srv_thread.start()
    state.start_loader()

    browser_exe = find_app_browser()
    proc: Optional[subprocess.Popen] = None

    try:
        if browser_exe:
            APP_PROFILE_DIR.mkdir(parents=True, exist_ok=True)
            cmd = [
                browser_exe,
                f"--app={url}",
                f"--user-data-dir={APP_PROFILE_DIR}",
                f"--window-size={args.width},{args.height}",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-features=Translate",
            ]
            print(f"[App] Launching desktop window via {Path(browser_exe).name}...")
            proc = subprocess.Popen(cmd)
            proc.wait()
            print("[App] Window closed. Shutting down engine...")
        else:
            print("[App] Edge/Chrome not found; opening default browser instead (Ctrl+C to exit).")
            webbrowser.open(url)
            while True:
                time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[App] Interrupted. Shutting down...")
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
        server.shutdown()
        server.server_close()
        state.close()


if __name__ == "__main__":
    main()
