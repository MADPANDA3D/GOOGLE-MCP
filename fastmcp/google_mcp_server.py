import asyncio
import base64
import binascii
import contextvars
import copy
import hashlib
import hmac
import io
import ipaddress
import json
import logging
import os
import random
import re
import socket
import ssl
import tempfile
import threading
import time
import urllib.parse
import uuid
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from email import policy
from email.message import EmailMessage, MIMEPart
from email.parser import BytesParser
from email.utils import parseaddr
from functools import lru_cache
from html import escape as html_escape
from html.parser import HTMLParser
from typing import Any, Callable

import dkim
import urllib3
import uvicorn
from google.auth.exceptions import RefreshError
from google.auth.transport.requests import AuthorizedSession, Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaInMemoryUpload
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from starlette.middleware.trustedhost import TrustedHostMiddleware
from tool_manifest import (
    CATALOG_VERSION,
    build_tool_manifest,
    resolve_descriptor,
    search_manifest,
)

DEFAULT_SCOPES = (
    "https://www.googleapis.com/auth/drive",
    "https://www.googleapis.com/auth/documents",
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/presentations",
    "https://www.googleapis.com/auth/gmail.modify",
    "https://www.googleapis.com/auth/gmail.send",
    "https://www.googleapis.com/auth/calendar",
    "https://www.googleapis.com/auth/youtube.readonly",
    "https://www.googleapis.com/auth/analytics.readonly",
    "https://www.googleapis.com/auth/webmasters.readonly",
    "https://www.googleapis.com/auth/business.manage",
    "https://www.googleapis.com/auth/content",
    "https://www.googleapis.com/auth/adsense.readonly",
)
DEFAULT_DRIVE_FIELDS = "files(id,name,mimeType,modifiedTime,size),nextPageToken"
DEFAULT_DRIVE_GET_FIELDS = "id,name,mimeType,modifiedTime,size,parents"
DEFAULT_DRIVE_UPLOAD_FIELDS = "id,name,mimeType,parents"
DRIVE_RESUMABLE_CHUNK_MULTIPLE = 256 * 1024
DRIVE_RESUMABLE_UPLOAD_THRESHOLD_BYTES = DRIVE_RESUMABLE_CHUNK_MULTIPLE
DRIVE_RESUMABLE_MAX_CHUNK_CALL_MULTIPLIER = 2
DEFAULT_DOCS_FIELDS = "documentId,title"
DEFAULT_SHEETS_FIELDS = "spreadsheetId,properties.title,sheets.properties"
DEFAULT_SLIDES_FIELDS = "presentationId,title,slides(objectId)"
DEFAULT_CALENDAR_LIST_FIELDS = "items(id,summary,timeZone,accessRole),nextPageToken"
DEFAULT_CALENDAR_FIELDS = "id,summary,description,location,timeZone,accessRole"
DEFAULT_EVENT_FIELDS = "id,summary,description,location,start,end,status,updated"
DEFAULT_EVENT_LIST_FIELDS = "items(id,summary,start,end,status,updated),nextPageToken"
DEFAULT_GMAIL_METADATA_HEADERS = (
    "From",
    "To",
    "Cc",
    "Bcc",
    "Subject",
    "Date",
    "Message-ID",
)
GMAIL_METADATA_BATCH_SIZE = 5
GMAIL_SIGNATURE_MARKER = "data-madpanda-gmail-signature"
DEFAULT_GMAIL_BODY_MAX_CHARS = 8000
MAX_GMAIL_BODY_MAX_CHARS = 100000
MAX_GMAIL_ATTACHMENT_SUMMARIES = 50
MAX_GMAIL_UNSUBSCRIBE_RAW_BYTES = 2_000_000

MCP_HTTP_PORT = int(os.getenv("MCP_HTTP_PORT", "8086"))
MCP_BIND_ADDRESS = os.getenv("MCP_BIND_ADDRESS", "0.0.0.0")
MCP_MODE = os.getenv("MCP_MODE", "standalone").strip().lower()
MCP_ACCESS_TOKEN = os.getenv("MCP_ACCESS_TOKEN", "")
MCP_REQUEST_BODY_MAX_BYTES = max(int(os.getenv("MCP_REQUEST_BODY_MAX_BYTES", "131072")), 1024)
MCP_PROVIDER_RESPONSE_MAX_BYTES = max(
    int(os.getenv("MCP_PROVIDER_RESPONSE_MAX_BYTES", "4194304")),
    4096,
)
MCP_GMAIL_ATTACHMENT_TRANSFER_MAX_BYTES = max(
    int(os.getenv("MCP_GMAIL_ATTACHMENT_TRANSFER_MAX_BYTES", "26214400")),
    4096,
)
MCP_TOOL_OUTPUT_MAX_BYTES = max(int(os.getenv("MCP_TOOL_OUTPUT_MAX_BYTES", "1048576")), 4096)
MCP_PROVIDER_ERROR_MAX_CHARS = max(int(os.getenv("MCP_PROVIDER_ERROR_MAX_CHARS", "1024")), 128)
MCP_ALLOWED_HOSTS = tuple(
    host.strip().lower()
    for host in os.getenv(
        "MCP_ALLOWED_HOSTS",
        "localhost,127.0.0.1,[::1],testserver,google-mcp,google-mcp.madpanda3d.com",
    ).split(",")
    if host.strip()
)
MCP_ALLOWED_ORIGINS = tuple(
    origin.strip() for origin in os.getenv("MCP_ALLOWED_ORIGINS", "").split(",") if origin.strip()
)
GOOGLE_TOKEN_URI = "https://oauth2.googleapis.com/token"
GOOGLE_CREDENTIALS_PATH = os.getenv("GOOGLE_CREDENTIALS_PATH", "fastmcp/.google/credentials.json")
GOOGLE_TOKEN_PATH = os.getenv("GOOGLE_TOKEN_PATH", "fastmcp/.google/token.json")
GOOGLE_SCOPES_RAW = os.getenv("GOOGLE_SCOPES", " ".join(DEFAULT_SCOPES))
MCP_WORKERS = int(os.getenv("MCP_WORKERS", "1"))
MCP_PRETTY_JSON = os.getenv("MCP_PRETTY_JSON", "").lower() in {"1", "true", "yes"}
MCP_RESPONSE_ENVELOPE = os.getenv("MCP_RESPONSE_ENVELOPE", "true").lower() in {
    "1",
    "true",
    "yes",
}
MCP_LOG_REQUESTS = os.getenv("MCP_LOG_REQUESTS", "").lower() in {"1", "true", "yes"}
MCP_LOG_LEVEL = os.getenv("MCP_LOG_LEVEL", "INFO")
MCP_RETRY_MAX = int(os.getenv("MCP_RETRY_MAX", "2"))
MCP_RETRY_BASE_SECONDS = float(os.getenv("MCP_RETRY_BASE_SECONDS", "0.5"))
MCP_RETRY_MAX_SECONDS = float(os.getenv("MCP_RETRY_MAX_SECONDS", "4.0"))
MCP_MAX_BATCH_ITEMS = max(1, min(int(os.getenv("MCP_MAX_BATCH_ITEMS", "1000")), 10000))
MCP_MAX_PROVIDER_CALLS_PER_TOOL = max(
    1,
    min(int(os.getenv("MCP_MAX_PROVIDER_CALLS_PER_TOOL", "128")), 1000),
)
MCP_DRIVE_ALLOWLIST_PARENT_ID = os.getenv("MCP_DRIVE_ALLOWLIST_PARENT_ID", "")
DEFAULT_MAX_DOWNLOAD_BYTES = max(int(os.getenv("MCP_MAX_DOWNLOAD_BYTES", "5000000")), 4096)
DEFAULT_ATTACHMENT_CHUNK_BYTES = 32 * 1024
# FastMCP serializes string tool results into both content and structuredContent.
# Keep the complete MCP envelope below Portal's 56 KiB provider-result budget.
PORTAL_MAX_ATTACHMENT_CHUNK_BYTES = 19 * 1024
MCP_BUILD_SHA = os.getenv("MCP_BUILD_SHA", "development").strip() or "development"
MCP_SERVER_VERSION = os.getenv("MCP_SERVER_VERSION", MCP_BUILD_SHA).strip() or MCP_BUILD_SHA
MCP_SOURCE_FINGERPRINT = os.getenv("MCP_SOURCE_FINGERPRINT", "development").strip() or "development"
MCP_IMAGE_REFERENCE = os.getenv("MCP_IMAGE_REFERENCE", "development").strip() or "development"
MCP_STRICT_PARAMS = os.getenv("MCP_STRICT_PARAMS", "").lower() in {"1", "true", "yes"}
MCP_ALLOW_REQUEST_OVERRIDES = os.getenv("MCP_ALLOW_REQUEST_OVERRIDES", "true").lower() in {
    "1",
    "true",
    "yes",
}
MCP_REQUIRE_REQUEST_GOOGLE_CLIENT_ID = os.getenv(
    "MCP_REQUIRE_REQUEST_GOOGLE_CLIENT_ID", "true"
).lower() in {"1", "true", "yes"}
MCP_REQUIRE_REQUEST_GOOGLE_CLIENT_SECRET = os.getenv(
    "MCP_REQUIRE_REQUEST_GOOGLE_CLIENT_SECRET", "true"
).lower() in {"1", "true", "yes"}
MCP_REQUIRE_REQUEST_GOOGLE_REFRESH_TOKEN = os.getenv(
    "MCP_REQUIRE_REQUEST_GOOGLE_REFRESH_TOKEN", "true"
).lower() in {"1", "true", "yes"}
MCP_DISABLE_DEFAULT_GOOGLE_FALLBACK = os.getenv(
    "MCP_DISABLE_DEFAULT_GOOGLE_FALLBACK", "true"
).lower() in {"1", "true", "yes"}
MCP_GOOGLE_CLIENT_ID_HEADER = (
    os.getenv("MCP_GOOGLE_CLIENT_ID_HEADER", "x-google-client-id").strip().lower()
)
MCP_GOOGLE_CLIENT_SECRET_HEADER = (
    os.getenv("MCP_GOOGLE_CLIENT_SECRET_HEADER", "x-google-client-secret").strip().lower()
)
MCP_GOOGLE_REFRESH_TOKEN_HEADER = (
    os.getenv("MCP_GOOGLE_REFRESH_TOKEN_HEADER", "x-google-refresh-token").strip().lower()
)
MCP_GOOGLE_MAPS_API_KEY_HEADER = (
    os.getenv("MCP_GOOGLE_MAPS_API_KEY_HEADER", "x-google-maps-api-key").strip().lower()
)
MCP_PORTAL_GRANT_HEADER = (
    os.getenv("MCP_PORTAL_GRANT_HEADER", "x-madpanda-portal-grant").strip().lower()
)
MCP_PORTAL_GRANT_TOKEN = os.getenv("MCP_PORTAL_GRANT_TOKEN", "")
GOOGLE_MAPS_API_KEY = os.getenv("GOOGLE_MAPS_API_KEY", "")
MCP_BYOK_CLIENT_CACHE_SIZE = max(int(os.getenv("MCP_BYOK_CLIENT_CACHE_SIZE", "0")), 0)
MCP_BYOK_CLIENT_CACHE_TTL_SECONDS = max(
    float(os.getenv("MCP_BYOK_CLIENT_CACHE_TTL_SECONDS", "0")),
    0.0,
)
EXPECTED_TOOL_COUNT = 154

SERVER_START_TIME = time.time()
SERVER_START_MONO = time.monotonic()
SERVER_INSTANCE_ID = f"{os.getpid()}-{int(SERVER_START_TIME)}"


mcp = FastMCP(
    name="google-mcp",
    stateless_http=True,
    json_response=True,
    host="0.0.0.0",
)

logger = logging.getLogger("google_mcp")
if MCP_LOG_REQUESTS:
    logging.basicConfig(
        level=getattr(logging, MCP_LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
    )
# urllib3 DEBUG records include full request targets, including unsubscribe tokens.
logging.getLogger("urllib3.connectionpool").setLevel(logging.INFO)


def _write_private_text(path: str, value: str) -> None:
    """Atomically write credential material with owner-only permissions."""
    target = os.path.abspath(path)
    directory = os.path.dirname(target)
    descriptor, temporary = tempfile.mkstemp(prefix=".google-token-", dir=directory, text=True)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            descriptor = -1
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        os.chmod(target, 0o600)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        if os.path.exists(temporary):
            os.unlink(temporary)


def registered_tool_count() -> int:
    manager = getattr(mcp, "_tool_manager", None)
    for attr in ("_tools", "tools"):
        tools = getattr(manager, attr, None)
        if isinstance(tools, dict):
            return len(tools)
        if isinstance(tools, (list, tuple, set)):
            return len(tools)
    list_tools = getattr(manager, "list_tools", None)
    if callable(list_tools):
        try:
            tools = list_tools()
            if isinstance(tools, (list, tuple, set)):
                return len(tools)
        except Exception:
            pass
    return EXPECTED_TOOL_COUNT


def parse_scopes(raw: str) -> list[str]:
    if not raw:
        return []
    cleaned = raw.replace(",", " ")
    return [scope.strip() for scope in cleaned.split() if scope.strip()]


def _scope_list(value: Any) -> list[str]:
    if not value:
        return []
    if isinstance(value, str):
        return parse_scopes(value)
    if isinstance(value, (list, tuple, set)):
        return [str(scope) for scope in value if str(scope)]
    return []


class GoogleWorkspaceClient:
    def __init__(
        self,
        credentials_path: str | None,
        token_path: str | None,
        scopes: list[str],
        *,
        authorized_user_info: dict[str, str] | None = None,
        persist_token: bool = True,
    ):
        self.credentials_path = credentials_path
        self.token_path = token_path
        self.scopes = scopes
        self.authorized_user_info = authorized_user_info
        self.persist_token = persist_token
        self._lock = threading.Lock()
        self._creds: Credentials | None = None
        # google-api-python-client services own an httplib2.Http transport, which
        # is not thread-safe. Provider calls run through asyncio.to_thread(), so
        # keep discovery services local to the worker thread instead of sharing
        # one transport across concurrent tool calls.
        self._thread_services = threading.local()
        self._session: AuthorizedSession | None = None

    def _service_cache(self) -> dict[tuple[str, str, tuple[str, ...]], Any]:
        cache = getattr(self._thread_services, "cache", None)
        if cache is None:
            cache = {}
            self._thread_services.cache = cache
        return cache

    def _save_token(self, creds: Credentials) -> None:
        if not self.persist_token or not self.token_path:
            return
        token_dir = os.path.dirname(self.token_path)
        if token_dir:
            os.makedirs(token_dir, exist_ok=True)
        _write_private_text(self.token_path, creds.to_json())

    def _load_credentials(self) -> Credentials:
        with self._lock:
            if self._creds is None:
                if self.authorized_user_info:
                    self._creds = Credentials.from_authorized_user_info(
                        self.authorized_user_info,
                    )
                else:
                    if not self.token_path or not os.path.exists(self.token_path):
                        raise FileNotFoundError(
                            "Missing configured fallback token file. Public profiles require "
                            "request-scoped Google BYOK headers; use file fallback only in an "
                            "explicitly opted-in private deployment."
                        )
                    self._creds = Credentials.from_authorized_user_file(self.token_path)
            creds = self._creds
            if not creds.valid:
                if creds.expired and creds.refresh_token:
                    creds.refresh(Request())
                    self._save_token(creds)
                else:
                    raise RuntimeError(
                        "Token is invalid or expired without refresh token. Re-run the local auth flow."
                    )
            return creds

    def get_service(self, api_name: str, api_version: str) -> tuple[Any, bool]:
        creds = self._load_credentials()
        cache_key = (api_name, api_version, tuple(self.scopes))
        service_cache = self._service_cache()
        if cache_key in service_cache:
            return service_cache[cache_key], True
        service = build(api_name, api_version, credentials=creds, cache_discovery=False)
        service_cache[cache_key] = service
        return service, False

    def build_service(self, api_name: str, api_version: str):
        service, _ = self.get_service(api_name, api_version)
        return service

    def get_session(self) -> tuple[AuthorizedSession, bool]:
        creds = self._load_credentials()
        with self._lock:
            if self._session is None:
                self._session = AuthorizedSession(creds)
                return self._session, False
            return self._session, True

    def authed_session(self) -> AuthorizedSession:
        session, _ = self.get_session()
        return session

    def is_service_cached(self, api_name: str, api_version: str) -> bool:
        cache_key = (api_name, api_version, tuple(self.scopes))
        return cache_key in self._service_cache()

    def is_session_cached(self) -> bool:
        with self._lock:
            return self._session is not None


@dataclass(frozen=True)
class RequestGoogleOverrides:
    client_id: str
    client_secret: str
    refresh_token: str


class ByokClientCache:
    def __init__(self, max_size: int, ttl_seconds: float):
        self.max_size = max(0, max_size)
        self.ttl_seconds = max(0.0, ttl_seconds)
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, tuple[GoogleWorkspaceClient, float]] = OrderedDict()

    def _prune_locked(self, now_mono: float) -> None:
        expired = [
            cache_key
            for cache_key, (_, expires_at) in self._cache.items()
            if expires_at <= now_mono
        ]
        for cache_key in expired:
            self._cache.pop(cache_key, None)

    def get_or_create(
        self,
        cache_key: str,
        factory: Callable[[], GoogleWorkspaceClient],
    ) -> tuple[GoogleWorkspaceClient, bool]:
        if self.max_size <= 0 or self.ttl_seconds <= 0:
            return factory(), False

        now_mono = time.monotonic()
        with self._lock:
            self._prune_locked(now_mono)
            cached = self._cache.get(cache_key)
            if cached is not None:
                client_obj, expires_at = cached
                if expires_at > now_mono:
                    self._cache.move_to_end(cache_key)
                    return client_obj, True
                self._cache.pop(cache_key, None)

        client_obj = factory()
        now_mono = time.monotonic()
        with self._lock:
            self._prune_locked(now_mono)
            self._cache[cache_key] = (client_obj, now_mono + self.ttl_seconds)
            self._cache.move_to_end(cache_key)
            while len(self._cache) > self.max_size:
                self._cache.popitem(last=False)
        return client_obj, False


def _build_authorized_user_info(overrides: RequestGoogleOverrides) -> dict[str, str]:
    return {
        "client_id": overrides.client_id,
        "client_secret": overrides.client_secret,
        "refresh_token": overrides.refresh_token,
        "token_uri": GOOGLE_TOKEN_URI,
        "type": "authorized_user",
    }


def _fingerprint_request_overrides(overrides: RequestGoogleOverrides) -> str:
    digest_source = "\n".join(
        (
            overrides.client_id,
            overrides.client_secret,
            overrides.refresh_token,
            " ".join(SCOPES),
        )
    ).encode("utf-8")
    return hashlib.sha256(digest_source).hexdigest()


def _normalize_header_map(header_items: list[tuple[bytes, bytes]]) -> dict[str, str]:
    normalized: dict[str, str] = {}
    for key, value in header_items:
        try:
            key_text = key.decode("utf-8", errors="ignore").strip().lower()
            value_text = value.decode("utf-8", errors="ignore").strip()
        except Exception:
            continue
        if key_text:
            normalized[key_text] = value_text
    return normalized


def _build_request_overrides(headers: dict[str, str]) -> RequestGoogleOverrides | None:
    if not MCP_ALLOW_REQUEST_OVERRIDES:
        return None

    client_id = headers.get(MCP_GOOGLE_CLIENT_ID_HEADER, "")
    client_secret = headers.get(MCP_GOOGLE_CLIENT_SECRET_HEADER, "")
    refresh_token = headers.get(MCP_GOOGLE_REFRESH_TOKEN_HEADER, "")
    missing_required: list[str] = []
    if MCP_REQUIRE_REQUEST_GOOGLE_CLIENT_ID and not client_id:
        missing_required.append(MCP_GOOGLE_CLIENT_ID_HEADER)
    if MCP_REQUIRE_REQUEST_GOOGLE_CLIENT_SECRET and not client_secret:
        missing_required.append(MCP_GOOGLE_CLIENT_SECRET_HEADER)
    if MCP_REQUIRE_REQUEST_GOOGLE_REFRESH_TOKEN and not refresh_token:
        missing_required.append(MCP_GOOGLE_REFRESH_TOKEN_HEADER)
    if missing_required:
        raise ValueError("Missing required header(s): " + ", ".join(missing_required) + ".")

    if not any((client_id, client_secret, refresh_token)):
        return None

    if not all((client_id, client_secret, refresh_token)):
        raise ValueError(
            "Partial Google BYOK headers supplied. Provide all of: "
            + ", ".join(
                [
                    MCP_GOOGLE_CLIENT_ID_HEADER,
                    MCP_GOOGLE_CLIENT_SECRET_HEADER,
                    MCP_GOOGLE_REFRESH_TOKEN_HEADER,
                ]
            )
            + "."
        )

    return RequestGoogleOverrides(
        client_id=client_id,
        client_secret=client_secret,
        refresh_token=refresh_token,
    )


def _resolve_request_client(
    header_items: list[tuple[bytes, bytes]],
) -> tuple[GoogleWorkspaceClient | None, dict[str, Any]]:
    headers = _normalize_header_map(header_items)
    overrides = _build_request_overrides(headers)
    if overrides is None:
        if MCP_DISABLE_DEFAULT_GOOGLE_FALLBACK:
            missing = [
                MCP_GOOGLE_CLIENT_ID_HEADER,
                MCP_GOOGLE_CLIENT_SECRET_HEADER,
                MCP_GOOGLE_REFRESH_TOKEN_HEADER,
            ]
            raise ValueError("Missing required header(s): " + ", ".join(missing) + ".")
        return None, {"auth_mode": "default_credentials"}

    cache_key = _fingerprint_request_overrides(overrides)
    byok_client, cache_hit = BYOK_CLIENT_CACHE.get_or_create(
        cache_key,
        lambda: GoogleWorkspaceClient(
            credentials_path=None,
            token_path=None,
            scopes=SCOPES,
            authorized_user_info=_build_authorized_user_info(overrides),
            persist_token=False,
        ),
    )
    return byok_client, {"auth_mode": "byok", "byok_cache_hit": cache_hit}


class ActiveClientProxy:
    def __init__(self, default_client: GoogleWorkspaceClient):
        self.default_client = default_client

    def _resolve(self) -> GoogleWorkspaceClient:
        request_client = ACTIVE_GOOGLE_CLIENT.get()
        return request_client or self.default_client

    def __getattr__(self, item: str):
        return getattr(self._resolve(), item)


SCOPES = parse_scopes(GOOGLE_SCOPES_RAW)
if not SCOPES:
    raise RuntimeError("GOOGLE_SCOPES is not set")

if MCP_DISABLE_DEFAULT_GOOGLE_FALLBACK and not MCP_ALLOW_REQUEST_OVERRIDES:
    raise RuntimeError(
        "MCP_DISABLE_DEFAULT_GOOGLE_FALLBACK=true requires MCP_ALLOW_REQUEST_OVERRIDES=true."
    )

DEFAULT_CLIENT = GoogleWorkspaceClient(
    credentials_path=GOOGLE_CREDENTIALS_PATH,
    token_path=GOOGLE_TOKEN_PATH,
    scopes=SCOPES,
)
BYOK_CLIENT_CACHE = ByokClientCache(
    max_size=MCP_BYOK_CLIENT_CACHE_SIZE,
    ttl_seconds=MCP_BYOK_CLIENT_CACHE_TTL_SECONDS,
)
ACTIVE_GOOGLE_CLIENT: contextvars.ContextVar[GoogleWorkspaceClient | None] = contextvars.ContextVar(
    "active_google_client", default=None
)
ACTIVE_REQUEST_HEADERS: contextvars.ContextVar[dict[str, str]] = contextvars.ContextVar(
    "active_request_headers", default={}
)
client = ActiveClientProxy(DEFAULT_CLIENT)


def normalize_url(url: str) -> str:
    if not url:
        raise ValueError("url cannot be empty")
    if url.startswith("http://") or url.startswith("https://"):
        return url
    if not url.startswith("/"):
        url = "/" + url
    return f"https://www.googleapis.com{url}"


def json_dumps(data: Any) -> str:
    if MCP_PRETTY_JSON:
        return json.dumps(data, indent=2, sort_keys=True)
    return json.dumps(data, separators=(",", ":"), ensure_ascii=True)


def _estimate_bytes(data: Any) -> int:
    if data is None:
        return 0
    if isinstance(data, (bytes, bytearray)):
        return len(data)
    if isinstance(data, str):
        return len(data.encode("utf-8"))
    try:
        return len(json.dumps(data, separators=(",", ":"), ensure_ascii=True).encode("utf-8"))
    except (TypeError, ValueError):
        return len(str(data).encode("utf-8"))


def _validate_raw_request_url(url: str) -> str:
    cleaned = (url or "").strip()
    if not cleaned:
        raise ValueError(
            "raw_request url cannot be empty. Example: /drive/v3/files or https://www.googleapis.com/drive/v3/files"
        )
    allowed_hosts = {
        "www.googleapis.com",
        "gmail.googleapis.com",
        "drive.googleapis.com",
        "sheets.googleapis.com",
        "docs.googleapis.com",
        "slides.googleapis.com",
        "calendar.googleapis.com",
        "people.googleapis.com",
        "youtube.googleapis.com",
        "analyticsdata.googleapis.com",
        "searchconsole.googleapis.com",
        "mybusiness.googleapis.com",
        "mybusinessaccountmanagement.googleapis.com",
        "mybusinessbusinessinformation.googleapis.com",
        "mybusinessnotifications.googleapis.com",
        "mybusinessplaceactions.googleapis.com",
        "mybusinessqanda.googleapis.com",
        "mybusinessverifications.googleapis.com",
        "businessprofileperformance.googleapis.com",
        "shoppingcontent.googleapis.com",
        "merchantapi.googleapis.com",
        "adsense.googleapis.com",
        "geocode.googleapis.com",
        "places.googleapis.com",
        "routes.googleapis.com",
        "maps.googleapis.com",
    }
    if not cleaned.startswith(("http://", "https://")):
        if not cleaned.startswith("/"):
            cleaned = "/" + cleaned
        cleaned = f"https://www.googleapis.com{cleaned}"

    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme.lower() != "https":
        raise ValueError("raw_request requires HTTPS for every provider request.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("raw_request url cannot contain user information.")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("raw_request url contains an invalid port.") from exc
    if port not in {None, 443}:
        raise ValueError("raw_request only permits the standard HTTPS port.")
    host = (parsed.hostname or "").lower()
    if host not in allowed_hosts:
        raise ValueError(
            "raw_request url host is not allowed. "
            "Use an approved Google API host or a relative path like /drive/v3/files."
        )
    try:
        query_items = urllib.parse.parse_qsl(
            parsed.query,
            keep_blank_values=True,
            max_num_fields=100,
        )
    except ValueError as exc:
        raise ValueError("raw_request url query is invalid or too large.") from exc
    _validate_raw_request_params({key: value for key, value in query_items})
    return cleaned


def _validate_raw_request_params(params: dict[str, Any] | None) -> None:
    if not params:
        return
    sensitive_fragments = ("token", "secret", "password", "credential", "api_key")
    unsafe = [
        str(key)
        for key in params
        if any(fragment in str(key).lower() for fragment in sensitive_fragments)
        or str(key).lower() == "key"
    ]
    if unsafe:
        raise ValueError(
            "raw_request params cannot contain credential-bearing keys: "
            + ", ".join(sorted(unsafe))
            + "."
        )


def _retry_after_seconds(headers: dict[str, Any] | None) -> float | None:
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if not raw:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _header_value(headers: Any, name: str) -> str:
    if not headers:
        return ""
    value = headers.get(name)
    if value is not None:
        return str(value)
    lowered = name.lower()
    for key, item in dict(headers).items():
        if str(key).lower() == lowered:
            return str(item)
    return ""


class GoogleProviderError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        error_type: str = "api_error",
        status: int | None = None,
        details: Any = None,
        action: str = "Review the Google API error and adjust the request.",
        retry_after: float | None = None,
    ):
        super().__init__(message)
        self.error_type = error_type
        self.status = status
        self.details = details
        self.action = action
        self.retry_after = retry_after


def _bounded_provider_payload(
    response: Any,
    provider: str,
    *,
    max_bytes: int | None = None,
    absolute_max_bytes: int | None = None,
) -> dict[str, Any]:
    """Read and decode a direct provider response without unbounded buffering."""
    if max_bytes is not None and absolute_max_bytes is not None:
        raise ValueError("Only one provider response limit may be supplied.")
    response_limit = MCP_PROVIDER_RESPONSE_MAX_BYTES
    requested_response_limit = absolute_max_bytes if absolute_max_bytes is not None else max_bytes
    if requested_response_limit is not None:
        try:
            requested_limit = int(requested_response_limit)
        except (TypeError, ValueError) as exc:
            raise ValueError("Provider response limit must be a positive integer.") from exc
        if requested_limit <= 0:
            raise ValueError("Provider response limit must be a positive integer.")
        response_limit = (
            requested_limit
            if absolute_max_bytes is not None
            else min(response_limit, requested_limit)
        )
    status = int(getattr(response, "status_code", 0) or 0)
    headers = getattr(response, "headers", {}) or {}
    content_length = _header_value(headers, "content-length")
    if content_length:
        try:
            declared_length = int(content_length)
        except (TypeError, ValueError):
            declared_length = None
        if declared_length is not None and declared_length > response_limit:
            close = getattr(response, "close", None)
            if callable(close):
                close()
            raise GoogleProviderError(
                f"{provider} response exceeded the configured provider-response limit.",
                error_type="bounded_response",
                status=status or None,
                action="Narrow the provider request and try again.",
            )

    chunks: list[bytes] = []
    total = 0
    iterator = getattr(response, "iter_content", None)
    close = getattr(response, "close", None)
    try:
        if callable(iterator):
            for chunk in iterator(chunk_size=64 * 1024):
                if not chunk:
                    continue
                total += len(chunk)
                if total > response_limit:
                    raise GoogleProviderError(
                        f"{provider} response exceeded the configured provider-response limit.",
                        error_type="bounded_response",
                        status=status or None,
                        action="Narrow the provider request and try again.",
                    )
                chunks.append(bytes(chunk))
        else:
            raw_content = getattr(response, "content", None)
            if raw_content is None:
                raw_text = getattr(response, "text", "")
                raw_content = raw_text.encode("utf-8") if isinstance(raw_text, str) else b""
            body = bytes(raw_content)
            if len(body) > response_limit:
                raise GoogleProviderError(
                    f"{provider} response exceeded the configured provider-response limit.",
                    error_type="bounded_response",
                    status=status or None,
                    action="Narrow the provider request and try again.",
                )
            chunks.append(body)
    finally:
        if callable(close):
            close()

    body = b"".join(chunks)
    payload: dict[str, Any] = {"status": status}
    content_type = _header_value(headers, "content-type").lower()
    if "application/json" in content_type:
        if not body.strip():
            payload["body_empty"] = True
        else:
            try:
                payload["json"] = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise GoogleProviderError(
                    f"{provider} returned invalid JSON.",
                    error_type="invalid_provider_response",
                    status=status or None,
                    action="Retry the provider request or narrow its response fields.",
                ) from exc
    elif body:
        payload["text"] = _clip_string(
            body.decode("utf-8", errors="replace"),
            max_chars=max(MCP_TOOL_OUTPUT_MAX_BYTES // 2, 1024),
        )
    else:
        payload["body_empty"] = True
    return payload


def _safe_error_message(value: Any) -> str:
    text = "" if value is None else str(value)
    credential_key = (
        r"(?:access[_-]?token|refresh[_-]?token|client[_-]?secret|"
        r"api[_-]?key|password|credential)"
    )
    text = re.sub(
        r"(?i)(\bauthorization\s*[:=]\s*bearer\s+|\bbearer\s+)[^\s,;}]+",
        r"\1[REDACTED]",
        text,
    )
    text = re.sub(
        rf"(?i)([\"']?{credential_key}[\"']?\s*[:=]\s*)([\"'])(.*?)(\2)",
        lambda match: f"{match.group(1)}{match.group(2)}[REDACTED]{match.group(2)}",
        text,
    )
    text = re.sub(
        rf"(?i)([\"']?{credential_key}[\"']?\s*[:=]\s*)[^\"'\s,;}}&]+",
        r"\1[REDACTED]",
        text,
    )
    text = re.sub(
        r"(?i)([?&](?:key|access_token|refresh_token|client_secret)=)[^&\s]+",
        r"\1[REDACTED]",
        text,
    )
    if len(text) > MCP_PROVIDER_ERROR_MAX_CHARS:
        text = text[: MCP_PROVIDER_ERROR_MAX_CHARS - 3].rstrip() + "..."
    return text


def _classify_error(exc: Exception) -> dict[str, Any]:
    if isinstance(exc, (ValueError, FileNotFoundError)):
        return {
            "type": "invalid_params",
            "message": _safe_error_message(exc),
            "action": "Verify inputs and try again.",
        }
    if isinstance(exc, GoogleProviderError):
        return {
            "type": exc.error_type,
            "message": _safe_error_message(exc),
            "status": exc.status,
            "retry_after": exc.retry_after,
            "action": _safe_error_message(exc.action),
        }
    if isinstance(exc, RefreshError):
        return {
            "type": "auth_error",
            "message": "Google OAuth credential refresh failed.",
            "action": "Verify the request-scoped Google OAuth credentials.",
        }
    if isinstance(exc, TimeoutError):
        return {
            "type": "upstream_timeout",
            "message": "Google API request timed out.",
            "action": "Retry after a short delay.",
        }
    if isinstance(exc, (ConnectionError, ssl.SSLError)):
        return {
            "type": "upstream_connection_error",
            "message": "Google API connection failed.",
            "action": "Retry after a short delay.",
        }
    if isinstance(exc, HttpError):
        status = getattr(exc, "status_code", None)
        if status is None and getattr(exc, "resp", None) is not None:
            status = getattr(exc.resp, "status", None)
        headers = dict(getattr(exc, "resp", {}) or {})
        retry_after = _retry_after_seconds(headers)
        error_type = "api_error"
        action = "Review the Google API error and adjust the request."
        if status == 401:
            error_type = "auth_error"
            action = "Verify the request-scoped Google OAuth credentials."
        elif status == 403:
            error_type = "permission_denied"
            action = (
                "Verify the required OAuth scopes, enable the Google API, and confirm the "
                "authenticated account can access the requested resource."
            )
        elif status == 404:
            error_type = "not_found"
            action = "Confirm the resource ID exists and is accessible."
        elif status == 429:
            error_type = "rate_limited"
            action = "Retry later or reduce request rate."
        elif status and status >= 500:
            error_type = "upstream_error"
            action = "Retry after a short delay."
        return {
            "type": error_type,
            "message": f"Google API request failed with HTTP status {status or 'unknown'}.",
            "status": status,
            "retry_after": retry_after,
            "action": action,
        }
    return {
        "type": "unknown_error",
        "message": _safe_error_message(exc) or "Tool execution failed.",
        "action": "Check server logs for details.",
    }


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError, ssl.SSLError)):
        return True
    if not isinstance(exc, HttpError):
        return False
    status = getattr(exc, "status_code", None)
    if status is None and getattr(exc, "resp", None) is not None:
        status = getattr(exc.resp, "status", None)
    return status in {429, 500, 502, 503, 504}


def _retry_delay_seconds(exc: Exception, attempt: int) -> float:
    if isinstance(exc, HttpError):
        headers = dict(getattr(exc, "resp", {}) or {})
        retry_after = _retry_after_seconds(headers)
        if retry_after is not None:
            return min(retry_after, MCP_RETRY_MAX_SECONDS)
    base = MCP_RETRY_BASE_SECONDS * (2 ** max(attempt - 1, 0))
    jitter = random.uniform(0, MCP_RETRY_BASE_SECONDS)
    return min(base + jitter, MCP_RETRY_MAX_SECONDS)


def _clip_string(value: Any, max_chars: int = 240) -> str:
    text = "" if value is None else str(value)
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max_chars]
    return text[: max_chars - 3].rstrip() + "..."


def _response_payload(
    ok: bool,
    data: Any,
    error: dict[str, Any] | None,
    meta: dict[str, Any],
) -> str:
    payload: dict[str, Any] = {
        "ok": ok,
        "data": data if ok else None,
        "error": error if not ok else None,
        "meta": meta,
    }
    payload["meta"].setdefault("bytes_out", 0)
    payload["meta"].setdefault("serialization_ms", 0.0)
    start = time.perf_counter()
    initial_raw = json_dumps(payload)
    initial_bytes = len(initial_raw.encode("utf-8"))
    if initial_bytes > MCP_TOOL_OUTPUT_MAX_BYTES:
        payload["data"] = (
            {
                "truncated": True,
                "original_bytes": initial_bytes,
                "message": "Tool output exceeded the configured response limit.",
            }
            if ok
            else None
        )
        if not ok:
            payload["error"] = {
                "type": "bounded_error",
                "message": "Provider error exceeded the configured response limit.",
                "action": "Narrow the request and try again.",
            }
        payload["meta"]["truncated"] = True
        payload["meta"]["original_bytes_out"] = initial_bytes
    last_len = -1
    raw = ""
    for _ in range(3):
        raw = json_dumps(payload)
        raw_len = len(raw.encode("utf-8"))
        if raw_len == last_len:
            break
        payload["meta"]["bytes_out"] = raw_len
        last_len = raw_len
    payload["meta"]["serialization_ms"] = round((time.perf_counter() - start) * 1000, 2)
    raw = json_dumps(payload)
    payload["meta"]["bytes_out"] = len(raw.encode("utf-8"))
    return json_dumps(payload)


def _bounded_json_dumps(data: Any) -> str:
    raw = json_dumps(data)
    raw_bytes = len(raw.encode("utf-8"))
    if raw_bytes <= MCP_TOOL_OUTPUT_MAX_BYTES:
        return raw
    return json_dumps(
        {
            "truncated": True,
            "original_bytes": raw_bytes,
            "message": "Tool output exceeded the configured response limit.",
        }
    )


async def run_tool(
    api: str,
    action: str,
    func: Callable[[], Any],
    *,
    allow_retry: bool = True,
    meta_extra: dict[str, Any] | None = None,
    suggested_fields: str | None = None,
) -> str:
    request_id = uuid.uuid4().hex
    start = time.perf_counter()
    retries = 0
    last_error: dict[str, Any] | None = None
    while True:
        try:
            result = await run_blocking(func)
            result_meta: dict[str, Any] = {}
            if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
                result, result_meta = result
            meta = {
                "api": api,
                "action": action,
                "elapsed_ms": round((time.perf_counter() - start) * 1000, 2),
                "retry_count": retries,
                "bytes_in": _estimate_bytes(result),
                "request_id": request_id,
            }
            meta.update(_server_meta())
            if meta_extra:
                meta.update(meta_extra)
            if result_meta:
                meta.update(result_meta)
            if "cached_session" not in meta:
                meta["cached_session"] = client.is_session_cached()
            if MCP_LOG_REQUESTS:
                logger.info(
                    "tool_ok request_id=%s api=%s action=%s elapsed_ms=%s retries=%s",
                    request_id,
                    api,
                    action,
                    meta["elapsed_ms"],
                    retries,
                )
            if MCP_RESPONSE_ENVELOPE:
                return _response_payload(True, result, None, meta)
            return _bounded_json_dumps(result)
        except Exception as exc:
            last_error = _classify_error(exc)
            if suggested_fields:
                last_error["suggested_fields"] = suggested_fields
            if allow_retry and retries < MCP_RETRY_MAX and _is_retryable(exc):
                delay = _retry_delay_seconds(exc, retries + 1)
                retries += 1
                await asyncio.sleep(delay)
                continue
            meta = {
                "api": api,
                "action": action,
                "elapsed_ms": round((time.perf_counter() - start) * 1000, 2),
                "retry_count": retries,
                "bytes_in": 0,
                "request_id": request_id,
            }
            meta.update(_server_meta())
            if meta_extra:
                meta.update(meta_extra)
            if "cached_session" not in meta:
                meta["cached_session"] = client.is_session_cached()
            if MCP_LOG_REQUESTS:
                logger.warning(
                    "tool_error request_id=%s api=%s action=%s retries=%s error_type=%s status=%s",
                    request_id,
                    api,
                    action,
                    retries,
                    last_error.get("type"),
                    last_error.get("status"),
                )
            if MCP_RESPONSE_ENVELOPE:
                return _response_payload(False, None, last_error, meta)
            return _bounded_json_dumps({"error": last_error, "meta": meta})


def _ensure_confirmed(action: str, confirm: bool) -> None:
    if not confirm:
        raise ValueError(f"confirm=true is required to {action}.")


def _require_confirm(action: str, confirm: bool) -> None:
    if not confirm:
        raise ValueError(f"confirm=true is required to {action}.")


def _attach_page_meta(data: Any, cached: bool) -> tuple[Any, dict[str, Any]]:
    meta: dict[str, Any] = {"cached_service": cached}
    if isinstance(data, dict):
        next_token = data.get("nextPageToken")
        if next_token:
            meta["next_page_token"] = next_token
    return data, meta


def _server_meta() -> dict[str, Any]:
    return {
        "server_instance_id": SERVER_INSTANCE_ID,
        "server_uptime_ms": round((time.monotonic() - SERVER_START_MONO) * 1000, 2),
        "server_version": MCP_SERVER_VERSION,
        "build_sha": MCP_BUILD_SHA,
        "source_fingerprint": MCP_SOURCE_FINGERPRINT,
        "image_reference": MCP_IMAGE_REFERENCE,
    }


def _enforce_drive_allowlist(parent_id: str, allow_any_parent: bool) -> str:
    if not MCP_DRIVE_ALLOWLIST_PARENT_ID:
        return parent_id
    if not parent_id:
        return MCP_DRIVE_ALLOWLIST_PARENT_ID
    if parent_id != MCP_DRIVE_ALLOWLIST_PARENT_ID and not allow_any_parent:
        raise ValueError("parent_id is outside the configured Drive allowlist.")
    return parent_id


def _execute_resumable_upload(request: Any, upload_size: int) -> Any:
    """Drive a resumable upload to completion without unbounded chunk calls."""
    ideal_chunk_calls = max(
        1,
        (upload_size + DRIVE_RESUMABLE_CHUNK_MULTIPLE - 1) // DRIVE_RESUMABLE_CHUNK_MULTIPLE,
    )
    max_chunk_calls = ideal_chunk_calls * DRIVE_RESUMABLE_MAX_CHUNK_CALL_MULTIPLIER
    for _ in range(max_chunk_calls):
        _, response = request.next_chunk(num_retries=0)
        if response is not None:
            return response
    raise GoogleProviderError(
        "Google Drive resumable upload did not complete within the bounded chunk-call limit.",
        error_type="invalid_provider_response",
        action="Retry the upload; Google Drive did not acknowledge the final bounded chunk call.",
    )


CellValue = str | int | float | bool | None
Values = list[list[CellValue]]


@dataclass(frozen=True)
class GmailSendAsSignature:
    alias: str
    html: str
    fingerprint: str


class _GmailSignatureTextParser(HTMLParser):
    _BREAK_TAGS = {
        "br",
        "div",
        "p",
        "li",
        "tr",
        "table",
        "blockquote",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        if tag.lower() in self._BREAK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in self._BREAK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        self._parts.append(data)

    def text(self) -> str:
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in "".join(self._parts).splitlines()]
        return "\n".join(line for line in lines if line).strip()


def _gmail_signature_plain_text(signature_html: str) -> str:
    if not signature_html.strip():
        return ""
    parser = _GmailSignatureTextParser()
    parser.feed(signature_html)
    parser.close()
    return parser.text()


def _gmail_signature_fingerprint(signature_html: str) -> str:
    normalized = signature_html.strip()
    if not normalized:
        return ""
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _resolve_gmail_send_as_signature(
    service: Any,
    from_alias: str = "",
) -> GmailSendAsSignature:
    response = service.users().settings().sendAs().list(userId="me").execute()
    aliases = response.get("sendAs", []) if isinstance(response, dict) else []
    aliases = [entry for entry in aliases if isinstance(entry, dict)]
    requested_email = parseaddr(from_alias)[1].strip().lower()

    selected: dict[str, Any] | None = None
    if requested_email:
        selected = next(
            (
                entry
                for entry in aliases
                if str(entry.get("sendAsEmail", "")).strip().lower() == requested_email
            ),
            None,
        )
        if selected is None:
            raise ValueError("from_alias is not a configured Gmail send-as alias.")
    else:
        selected = next(
            (entry for entry in aliases if entry.get("isDefault") is True),
            None,
        )
        selected = selected or next(
            (entry for entry in aliases if entry.get("isPrimary") is True),
            None,
        )
        selected = selected or (aliases[0] if aliases else None)

    if selected is None:
        raise ValueError("Gmail did not return a send-as identity for this mailbox.")

    alias = str(selected.get("sendAsEmail", "")).strip()
    signature_html = str(selected.get("signature", "")).strip()
    if not signature_html:
        raise ValueError(
            "No Gmail signature is configured for the selected send-as identity. "
            "Configure it in Gmail settings before creating or sending email."
        )
    return GmailSendAsSignature(
        alias=alias,
        html=signature_html,
        fingerprint=_gmail_signature_fingerprint(signature_html),
    )


def _normalize_signature_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


def _gmail_current_plain_text(body_text: str) -> str:
    lines = body_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith(">"):
            return "\n".join(lines[:index]).rstrip()
        if re.match(r"^On .+\bwrote:\s*$", stripped, flags=re.IGNORECASE):
            return "\n".join(lines[:index]).rstrip()
        if re.match(
            r"^-{2,}\s*(?:Original|Forwarded) Message\s*-{2,}$",
            stripped,
            flags=re.IGNORECASE,
        ):
            return "\n".join(lines[:index]).rstrip()
    return body_text


def _gmail_html_contains_signature(body_html: str, signature_html: str) -> bool:
    normalized_signature = signature_html.strip()
    if not normalized_signature:
        return False
    fingerprint = _gmail_signature_fingerprint(normalized_signature)
    signature_block = (
        f'<div {GMAIL_SIGNATURE_MARKER}="{fingerprint[:16]}">{normalized_signature}</div>'
    )
    suffix = re.sub(
        r"(?:</(?:body|html)>\s*)+$",
        "",
        body_html.rstrip(),
        flags=re.IGNORECASE,
    ).rstrip()
    return suffix.endswith(signature_block) or suffix.endswith(normalized_signature)


def _gmail_plain_contains_signature(body_text: str, signature_html: str) -> bool:
    signature_text = _normalize_signature_text(_gmail_signature_plain_text(signature_html))
    return bool(
        signature_text
        and _normalize_signature_text(_gmail_current_plain_text(body_text)).endswith(signature_text)
    )


def _gmail_signature_html_block(signature: GmailSendAsSignature) -> str:
    return f'<div {GMAIL_SIGNATURE_MARKER}="{signature.fingerprint[:16]}">{signature.html}</div>'


def _append_gmail_html_signature(
    body_html: str,
    signature: GmailSendAsSignature,
) -> tuple[str, bool]:
    if not signature.html or _gmail_html_contains_signature(
        body_html,
        signature.html,
    ):
        return body_html, False
    return f"{body_html}<br><br>{_gmail_signature_html_block(signature)}", True


def _append_gmail_plain_signature(
    body_text: str,
    signature: GmailSendAsSignature,
) -> tuple[str, bool]:
    signature_text = _gmail_signature_plain_text(signature.html)
    if not signature_text or _gmail_plain_contains_signature(
        body_text,
        signature.html,
    ):
        return body_text, False
    return f"{body_text.rstrip()}\n\n-- \n{signature_text}\n", True


def _plain_email_body_to_html(body: str) -> str:
    return html_escape(body).replace("\r\n", "\n").replace("\r", "\n").replace("\n", "<br>")


def _decode_email_bytes(raw_base64: str) -> bytes:
    try:
        padded = raw_base64 + "=" * (-len(raw_base64) % 4)
        return base64.b64decode(
            padded.encode("ascii"),
            altchars=b"-_",
            validate=True,
        )
    except (UnicodeEncodeError, ValueError) as exc:
        raise ValueError("raw_base64 must be a valid base64url MIME message.") from exc


def _decode_email_message(raw_base64: str) -> EmailMessage:
    try:
        parsed = BytesParser(policy=policy.default).parsebytes(_decode_email_bytes(raw_base64))
    except (KeyError, LookupError, UnicodeDecodeError, ValueError) as exc:
        raise ValueError("raw_base64 must contain a valid MIME message.") from exc
    if not isinstance(parsed, EmailMessage):
        raise ValueError("raw_base64 must contain a valid MIME message.")
    return parsed


def _gmail_raw_message_fingerprint(raw_base64: str) -> str:
    return hashlib.sha256(_decode_email_bytes(raw_base64)).hexdigest()


def _verify_gmail_signature_fingerprint(
    signature: GmailSendAsSignature,
    expected_fingerprint: str = "",
) -> None:
    expected = expected_fingerprint.strip().lower()
    if not expected:
        return
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("expected_signature_fingerprint must be a SHA-256 hex digest.")
    if not hmac.compare_digest(signature.fingerprint, expected):
        raise ValueError(
            "The configured Gmail signature changed after preview. "
            "Preview the final email again before continuing."
        )


def _verify_gmail_message_fingerprint(
    raw_base64: str,
    expected_fingerprint: str = "",
) -> None:
    expected = expected_fingerprint.strip().lower()
    if not expected:
        return
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("expected_message_fingerprint must be a SHA-256 hex digest.")
    if not hmac.compare_digest(
        _gmail_raw_message_fingerprint(raw_base64),
        expected,
    ):
        raise ValueError(
            "The Gmail draft changed after preview. Preview the final draft again before sending."
        )


def _gmail_message_contains_signature(
    message: EmailMessage,
    signature: GmailSendAsSignature,
) -> bool:
    if not signature.html:
        return False
    visible_parts: list[MIMEPart] = []
    pending: list[MIMEPart] = [message]
    while pending:
        part = pending.pop()
        if part is not message and (
            part.get_content_disposition() == "attachment"
            or part.get_content_maintype() == "message"
        ):
            continue
        if part.is_multipart():
            pending.extend(reversed(list(part.iter_parts())))
            continue
        visible_parts.append(part)

    for part in visible_parts:
        content_type = part.get_content_type()
        if content_type not in {"text/plain", "text/html"}:
            continue
        try:
            content = part.get_content()
        except (KeyError, LookupError, UnicodeDecodeError):
            continue
        if not isinstance(content, str):
            continue
        if content_type == "text/html":
            if _gmail_html_contains_signature(content, signature.html):
                return True
    return False


def build_email_message(
    to: str,
    subject: str,
    body: str,
    cc: str = "",
    bcc: str = "",
    reply_to: str = "",
    from_alias: str = "",
    is_html: bool = False,
    signature: GmailSendAsSignature | None = None,
) -> EmailMessage:
    message = EmailMessage()
    message["To"] = to
    message["Subject"] = subject
    if cc:
        message["Cc"] = cc
    if bcc:
        message["Bcc"] = bcc
    if reply_to:
        message["Reply-To"] = reply_to
    if from_alias:
        message["From"] = from_alias
    active_signature = signature or GmailSendAsSignature("", "", "")
    if is_html:
        html_body, _ = _append_gmail_html_signature(body, active_signature)
        message.add_alternative(html_body, subtype="html")
    else:
        plain_body, _ = _append_gmail_plain_signature(
            body,
            active_signature,
        )
        message.set_content(plain_body)
        if active_signature.html:
            html_body, _ = _append_gmail_html_signature(
                _plain_email_body_to_html(body),
                active_signature,
            )
            message.add_alternative(html_body, subtype="html")
    return message


def encode_email_message(message: EmailMessage) -> str:
    return base64.urlsafe_b64encode(message.as_bytes()).decode("ascii")


def _decode_gmail_body(data: str) -> str:
    padded = data + "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8", errors="replace")


def _extract_gmail_bodies(payload: dict[str, Any] | None) -> dict[str, str]:
    results: dict[str, list[str]] = defaultdict(list)
    if not payload:
        return {}

    def _walk(part: dict[str, Any]) -> None:
        mime_type = part.get("mimeType")
        body = part.get("body", {}) if isinstance(part, dict) else {}
        data = body.get("data")
        if data and mime_type in {"text/plain", "text/html"}:
            results[mime_type].append(_decode_gmail_body(data))
        for sub in part.get("parts", []) or []:
            if isinstance(sub, dict):
                _walk(sub)

    _walk(payload)
    return {
        mime_type: "\n".join(part for part in parts if part) for mime_type, parts in results.items()
    }


def _bounded_gmail_text(value: str, max_chars: int) -> tuple[str, bool, int]:
    original_chars = len(value)
    if original_chars <= max_chars:
        return value, False, original_chars
    return value[:max_chars], True, original_chars


def _gmail_body_limit(max_body_chars: int) -> int:
    if max_body_chars < 1:
        raise ValueError("max_body_chars must be at least 1")
    return min(max_body_chars, MAX_GMAIL_BODY_MAX_CHARS)


def _gmail_attachment_summaries(
    payload: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], bool]:
    attachments: list[dict[str, Any]] = []
    total = 0

    def _walk(part: dict[str, Any]) -> None:
        nonlocal total
        body = part.get("body", {}) if isinstance(part.get("body"), dict) else {}
        attachment_id = body.get("attachmentId")
        filename = str(part.get("filename") or "")
        if attachment_id or filename:
            total += 1
            if len(attachments) < MAX_GMAIL_ATTACHMENT_SUMMARIES:
                attachments.append(
                    {
                        "filename": _clip_string(filename, 240),
                        "mimeType": str(part.get("mimeType") or ""),
                        "size": int(body.get("size") or 0),
                        "attachmentId": attachment_id,
                    }
                )
        for sub in part.get("parts", []) or []:
            if isinstance(sub, dict):
                _walk(sub)

    if payload:
        _walk(payload)
    return attachments, total > len(attachments)


def _project_gmail_full_message(
    data: dict[str, Any],
    max_body_chars: int,
) -> dict[str, Any]:
    raw_payload = data.get("payload")
    payload: dict[str, Any] = raw_payload if isinstance(raw_payload, dict) else {}
    bodies = _extract_gmail_bodies(payload)
    text_plain, plain_truncated, plain_chars = _bounded_gmail_text(
        bodies.get("text/plain", ""), max_body_chars
    )
    text_html, html_truncated, html_chars = _bounded_gmail_text(
        bodies.get("text/html", ""), max_body_chars
    )
    attachments, attachments_truncated = _gmail_attachment_summaries(payload)
    all_headers = _header_map(payload.get("headers", []) or [])
    safe_headers = {
        name.lower(): all_headers[name.lower()]
        for name in DEFAULT_GMAIL_METADATA_HEADERS
        if name.lower() in all_headers
    }
    return {
        "id": data.get("id"),
        "threadId": data.get("threadId"),
        "labelIds": data.get("labelIds", []),
        "snippet": data.get("snippet", ""),
        "internalDate": data.get("internalDate"),
        "sizeEstimate": data.get("sizeEstimate"),
        "headers": safe_headers,
        "text_plain": text_plain,
        "text_html": text_html,
        "body_truncated": plain_truncated or html_truncated,
        "body_original_chars": {
            "text_plain": plain_chars,
            "text_html": html_chars,
        },
        "max_body_chars": max_body_chars,
        "attachments": attachments,
        "attachments_truncated": attachments_truncated,
    }


def _header_map(headers: list[dict[str, str]]) -> dict[str, str]:
    return {
        str(entry.get("name", "")).lower(): str(entry.get("value", ""))
        for entry in headers or []
        if entry.get("name")
    }


def _gmail_sender_key(headers: dict[str, str]) -> dict[str, str]:
    from_header = headers.get("from", "")
    sender_name, sender_email = parseaddr(from_header)
    sender_email = sender_email.lower()
    domain = sender_email.split("@", 1)[1] if "@" in sender_email else ""
    list_id = headers.get("list-id", "").strip()
    key = list_id.lower() or domain or sender_email or "unknown"
    return {
        "key": key,
        "sender_name": sender_name,
        "sender_email": sender_email,
        "domain": domain,
        "list_id": list_id,
    }


def _gmail_one_click_unsubscribe_url(
    headers: dict[str, str], *, resolve_host: bool
) -> tuple[str, str | None]:
    post_header = headers.get("list-unsubscribe-post", "").strip()
    if post_header.lower() != "list-unsubscribe=one-click":
        raise ValueError(
            "Message is not eligible for HTTPS one-click unsubscribe: "
            "List-Unsubscribe-Post is missing or unsupported."
        )
    raw_header = headers.get("list-unsubscribe", "").strip()
    if not re.fullmatch(r"<[^<>]+>(?:\s*,\s*<[^<>]+>)*", raw_header):
        raise ValueError(
            "Message is not eligible for HTTPS one-click unsubscribe: "
            "List-Unsubscribe has invalid URI syntax."
        )
    candidates = [item.strip() for item in re.findall(r"<([^<>]+)>", raw_header)]
    try:
        schemes = [urllib.parse.urlsplit(item).scheme.lower() for item in candidates]
    except ValueError:
        raise ValueError("List-Unsubscribe contains a malformed URI.") from None
    urls = [item for item, scheme in zip(candidates, schemes) if scheme == "https"]
    if len(urls) != 1 or any(not scheme or scheme == "http" for scheme in schemes):
        raise ValueError("List-Unsubscribe requires exactly one HTTPS URI and no HTTP URI.")
    url = str(urls[0])
    try:
        parsed = urllib.parse.urlsplit(url)
        hostname = parsed.hostname
        username = parsed.username
        password = parsed.password
        port = parsed.port
    except ValueError:
        raise ValueError("One-click unsubscribe URL is malformed.") from None
    if parsed.scheme.lower() != "https" or not hostname:
        raise ValueError("One-click unsubscribe requires a valid HTTPS URL.")
    if username is not None or password is not None or parsed.fragment:
        raise ValueError("One-click unsubscribe URL contains unsupported components.")
    if port not in {None, 443}:
        raise ValueError("One-click unsubscribe only permits the standard HTTPS port.")
    hostname = hostname.rstrip(".").lower()
    if hostname == "localhost" or hostname.endswith(".localhost"):
        raise ValueError("One-click unsubscribe URL host is not public.")
    address = None
    if resolve_host:
        try:
            addresses = {
                str(item[4][0])
                for item in socket.getaddrinfo(hostname, 443, type=socket.SOCK_STREAM)
            }
        except OSError as exc:
            raise ValueError(
                "One-click unsubscribe URL host could not be resolved safely."
            ) from exc
        if not addresses or any(
            not ipaddress.ip_address(address).is_global for address in addresses
        ):
            raise ValueError("One-click unsubscribe URL host is not public.")
        address = sorted(addresses)[0]
    return url, address


def _gmail_unsubscribe_http_post(url: str, address: str) -> int:
    parsed = urllib.parse.urlsplit(url)
    hostname = (parsed.hostname or "").rstrip(".").lower()
    host_header = f"[{hostname}]" if ":" in hostname else hostname.encode("idna").decode("ascii")
    target = parsed.path or "/"
    if parsed.query:
        target += f"?{parsed.query}"
    pool = urllib3.HTTPSConnectionPool(
        address,
        server_hostname=hostname,
        assert_hostname=hostname,
        cert_reqs="CERT_REQUIRED",
    )
    try:
        response = pool.request(
            "POST",
            target,
            body=b"List-Unsubscribe=One-Click",
            headers={
                "Host": host_header,
                "Content-Type": "application/x-www-form-urlencoded",
                "User-Agent": "MADPANDA3D-Google-MCP/one-click-unsubscribe",
            },
            assert_same_host=False,
            redirect=False,
            retries=False,
            timeout=urllib3.Timeout(connect=5.0, read=10.0),
            preload_content=False,
        )
        try:
            return int(response.status)
        finally:
            response.release_conn()
    finally:
        pool.close()


def _gmail_verified_one_click_headers(raw_message: bytes) -> dict[str, str]:
    try:
        verifier = dkim.DKIM(raw_message, timeout=5)
    except Exception as exc:
        raise ValueError("Message cannot be parsed for DKIM verification.") from exc
    headers = [(name.lower(), value) for name, value in verifier.headers]
    names = [name for name, _ in headers]
    for name in (b"from", b"list-unsubscribe", b"list-unsubscribe-post"):
        if names.count(name) != 1:
            raise ValueError("Message has missing or duplicate one-click unsubscribe headers.")
    signatures = [value for name, value in headers if name == b"dkim-signature"]
    if not 1 <= len(signatures) <= 5:
        raise ValueError("Message lacks a bounded DKIM signature set for one-click unsubscribe.")
    required = {b"from", b"list-unsubscribe", b"list-unsubscribe-post"}
    for index, signature in enumerate(signatures):
        signed = re.search(rb"(?:^|;)\s*h\s*=\s*([^;]+)", signature, re.IGNORECASE)
        if not signed:
            continue
        signed_headers = {part.strip().lower() for part in signed[1].split(b":")}
        if not required <= signed_headers:
            continue
        try:
            if verifier.verify(idx=index):
                verified_headers = {
                    name.decode("ascii", "ignore"): value.decode("utf-8", "replace").strip()
                    for name, value in headers
                }
                if names.count(b"list-id") != 1 or b"list-id" not in signed_headers:
                    verified_headers.pop("list-id", None)
                return verified_headers
        except Exception:
            # DNS and malformed-signature failures must fail closed without exposing header data.
            continue
    raise ValueError(
        "Message lacks a valid DKIM signature covering From and both one-click headers."
    )


def _clamp_int(value: int, *, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = minimum
    return max(minimum, min(parsed, maximum))


def _effective_download_limit(requested: int) -> int:
    try:
        value = int(requested)
    except (TypeError, ValueError) as exc:
        raise ValueError("max_bytes must be a positive integer.") from exc
    if value <= 0:
        raise ValueError("max_bytes must be a positive integer.")
    return min(value, DEFAULT_MAX_DOWNLOAD_BYTES)


def _validate_fanout_items(
    values: list[Any] | None,
    argument_name: str,
    *,
    items_per_provider_call: int = 1,
) -> None:
    count = len(values or [])
    provider_batch_size = max(1, int(items_per_provider_call))
    effective_limit = min(
        MCP_MAX_BATCH_ITEMS,
        MCP_MAX_PROVIDER_CALLS_PER_TOOL * provider_batch_size,
    )
    if count > effective_limit:
        raise ValueError(
            f"{argument_name} exceeds the {effective_limit}-item execution limit "
            "for one tool call. Split the work into smaller requests."
        )


def _validate_gmail_scan_fanout(max_messages: int, page_size: int) -> tuple[int, int]:
    effective_messages = _clamp_int(max_messages, minimum=1, maximum=MCP_MAX_BATCH_ITEMS)
    effective_page_size = _clamp_int(page_size, minimum=1, maximum=500)
    list_calls = (effective_messages + effective_page_size - 1) // effective_page_size
    metadata_calls = (effective_messages + GMAIL_METADATA_BATCH_SIZE - 1) // (
        GMAIL_METADATA_BATCH_SIZE
    )
    estimated_calls = list_calls + metadata_calls
    if estimated_calls > MCP_MAX_PROVIDER_CALLS_PER_TOOL:
        raise ValueError(
            "max_messages and page_size would exceed the per-tool provider-call limit. "
            "Reduce max_messages or increase page_size."
        )
    return effective_messages, effective_page_size


def _chunked(items: list[Any], size: int) -> list[list[Any]]:
    size = max(1, size)
    return [items[index : index + size] for index in range(0, len(items), size)]


def _gmail_list_message_ids(
    service,
    *,
    query: str,
    label_ids: list[str] | None = None,
    include_spam_trash: bool = False,
    max_messages: int = 500,
    page_size: int = 500,
    page_token: str = "",
) -> tuple[list[dict[str, Any]], str, int | None, int]:
    remaining = _clamp_int(max_messages, minimum=1, maximum=5000)
    page_size = _clamp_int(page_size, minimum=1, maximum=500)
    next_token = page_token or ""
    messages: list[dict[str, Any]] = []
    estimate: int | None = None
    pages = 0
    while remaining > 0:
        request = (
            service.users()
            .messages()
            .list(
                userId="me",
                q=query or None,
                labelIds=label_ids or None,
                includeSpamTrash=include_spam_trash,
                maxResults=min(page_size, remaining),
                pageToken=next_token or None,
            )
        )
        data = request.execute()
        pages += 1
        if estimate is None and data.get("resultSizeEstimate") is not None:
            try:
                estimate = int(data.get("resultSizeEstimate"))
            except (TypeError, ValueError):
                estimate = None
        batch = data.get("messages", []) or []
        messages.extend(batch)
        remaining -= len(batch)
        next_token = data.get("nextPageToken", "") or ""
        if not next_token or not batch:
            break
    return messages, next_token, estimate, pages


def _gmail_metadata_entry(data: dict[str, Any]) -> dict[str, Any]:
    header_map = _header_map(data.get("payload", {}).get("headers", []) or [])
    return {
        "id": data.get("id"),
        "threadId": data.get("threadId"),
        "labelIds": data.get("labelIds", []) or [],
        "snippet": data.get("snippet", ""),
        "internalDate": data.get("internalDate"),
        "headers": header_map,
    }


def _gmail_get_metadata_batch(
    service,
    message_ids: list[str],
    metadata_headers: list[str] | None = None,
    *,
    max_messages: int = 500,
    preserve_raw_response: bool = False,
) -> list[dict[str, Any]]:
    headers = metadata_headers or [
        "From",
        "To",
        "Subject",
        "Date",
        "List-ID",
        "List-Unsubscribe",
    ]
    results: list[dict[str, Any]] = []
    ids = [
        message_id
        for message_id in message_ids[: _clamp_int(max_messages, minimum=1, maximum=5000)]
        if message_id
    ]
    if hasattr(service, "new_batch_http_request"):
        for chunk in _chunked(ids, GMAIL_METADATA_BATCH_SIZE):
            batch_results: dict[str, dict[str, Any]] = {}
            batch_errors: list[Exception] = []

            def _callback(request_id, response, exception):
                if exception is not None:
                    batch_errors.append(exception)
                    return
                batch_results[str(request_id)] = (
                    response or {}
                    if preserve_raw_response
                    else _gmail_metadata_entry(response or {})
                )

            batch = service.new_batch_http_request(callback=_callback)
            for index, message_id in enumerate(chunk):
                request_kwargs = {
                    "userId": "me",
                    "id": message_id,
                    "format": "metadata",
                    "metadataHeaders": headers,
                }
                if not preserve_raw_response:
                    request_kwargs["fields"] = (
                        "id,threadId,labelIds,snippet,internalDate,payload/headers"
                    )
                batch.add(
                    service.users().messages().get(**request_kwargs),
                    request_id=str(index),
                )
            batch.execute()
            if batch_errors:
                raise batch_errors[0]
            results.extend(
                batch_results[str(index)]
                for index in range(len(chunk))
                if str(index) in batch_results
            )
        return results

    _validate_fanout_items(ids, "message_ids")
    for message_id in ids:
        if not message_id:
            continue
        request_kwargs = {
            "userId": "me",
            "id": message_id,
            "format": "metadata",
            "metadataHeaders": headers,
        }
        if not preserve_raw_response:
            request_kwargs["fields"] = "id,threadId,labelIds,snippet,internalDate,payload/headers"
        data = service.users().messages().get(**request_kwargs).execute()
        results.append(data if preserve_raw_response else _gmail_metadata_entry(data))
    return results


def _require_maps_api_key() -> str:
    headers = ACTIVE_REQUEST_HEADERS.get() or {}
    api_key = headers.get(MCP_GOOGLE_MAPS_API_KEY_HEADER, "")
    if not api_key and not MCP_DISABLE_DEFAULT_GOOGLE_FALLBACK:
        api_key = GOOGLE_MAPS_API_KEY
    if not api_key:
        message = (
            f"Missing Google Maps API key. Provide {MCP_GOOGLE_MAPS_API_KEY_HEADER} on the request."
        )
        if not MCP_DISABLE_DEFAULT_GOOGLE_FALLBACK:
            message += " GOOGLE_MAPS_API_KEY is also accepted because fallback mode is enabled."
        raise ValueError(message)
    return api_key


def _clean_query_params(params: dict[str, Any] | None) -> dict[str, Any]:
    return {key: value for key, value in (params or {}).items() if value is not None}


def _provider_error(
    provider: str,
    payload: dict[str, Any],
    *,
    status: int | None = None,
    message: str = "",
    retry_after: float | None = None,
) -> GoogleProviderError:
    error_payload = (
        payload.get("json", {}).get("error") if isinstance(payload.get("json"), dict) else None
    )
    provider_status = ""
    if isinstance(payload.get("json"), dict):
        provider_status = str(payload["json"].get("status") or "")
    message = message or str(
        (error_payload or {}).get("message") or payload.get("text") or f"{provider} request failed"
    )
    error_type = "api_error"
    action = "Review the Google API error and adjust the request."
    if status in {401, 403} or provider_status in {"REQUEST_DENIED"}:
        error_type = "auth_error"
        action = "Verify API key, OAuth scopes, credentials, and API enablement."
    elif status == 404:
        error_type = "not_found"
        action = "Confirm the resource ID exists and is accessible."
    elif status == 429 or provider_status in {"OVER_QUERY_LIMIT", "OVER_DAILY_LIMIT"}:
        error_type = "rate_limited"
        action = "Retry later, reduce request rate, or review provider quota."
    elif status and status >= 500 or provider_status in {"UNKNOWN_ERROR"}:
        error_type = "upstream_error"
        action = "Retry after a short delay."
    elif provider_status in {"INVALID_REQUEST"}:
        error_type = "invalid_params"
        action = "Verify inputs and try again."
    return GoogleProviderError(
        message,
        error_type=error_type,
        status=status,
        details=payload,
        action=action,
        retry_after=retry_after,
    )


def _maps_request(
    method: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    api_key_location: str = "header",
) -> dict[str, Any]:
    session, _ = client.get_session()
    api_key = _require_maps_api_key()
    request_params = _clean_query_params(params)
    request_headers = dict(headers or {})
    if api_key_location == "query":
        request_params.setdefault("key", api_key)
    else:
        request_headers.setdefault("X-Goog-Api-Key", api_key)
    response = session.request(
        method.upper(),
        url,
        params=request_params or None,
        json=json_body,
        headers=request_headers,
        stream=True,
        allow_redirects=False,
    )
    payload = _bounded_provider_payload(response, "Maps")
    if not response.ok:
        raise _provider_error(
            "Maps",
            payload,
            status=response.status_code,
            retry_after=_retry_after_seconds(dict(response.headers or {})),
        )
    provider_status = ""
    if isinstance(payload.get("json"), dict):
        provider_status = str(payload["json"].get("status") or "")
    if provider_status and provider_status not in {"OK", "ZERO_RESULTS"}:
        raise _provider_error(
            "Maps",
            payload,
            status=response.status_code,
            message=payload["json"].get("error_message")
            or f"Maps request returned provider status {provider_status}",
        )
    return payload


def _google_json_request(
    method: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    session, _ = client.get_session()
    response = session.request(
        method.upper(),
        url,
        params=params,
        json=json_body,
        stream=True,
        allow_redirects=False,
    )
    payload = _bounded_provider_payload(response, "Google API")
    if not response.ok:
        raise _provider_error(
            "Google API",
            payload,
            status=response.status_code,
            retry_after=_retry_after_seconds(dict(response.headers or {})),
        )
    return payload


async def run_blocking(func, *args, **kwargs):
    return await asyncio.to_thread(func, *args, **kwargs)


READ_GOOGLE_TOOL = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=True,
)
WRITE_GOOGLE_TOOL = ToolAnnotations(
    readOnlyHint=False,
    destructiveHint=False,
    idempotentHint=False,
    openWorldHint=True,
)
DESTRUCTIVE_GOOGLE_TOOL = ToolAnnotations(
    readOnlyHint=False,
    destructiveHint=True,
    idempotentHint=False,
    openWorldHint=True,
)
BILLABLE_READ_GOOGLE_TOOL = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=True,
    idempotentHint=False,
    openWorldHint=True,
)
NAVIGATION_TOOL = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
)

READ_ONLY_TOOLS = {
    "google_raw_request",
    "drive_list_files",
    "drive_search_files",
    "drive_batch_get_metadata",
    "drive_get_file",
    "drive_download_file",
    "docs_get_document",
    "sheets_get_spreadsheet",
    "sheets_get_values",
    "sheets_batch_get_values",
    "slides_get_presentation",
    "gmail_list_labels",
    "gmail_list_messages",
    "gmail_search_messages",
    "gmail_get_message",
    "gmail_get_message_headers",
    "gmail_get_message_body",
    "gmail_preview_one_click_unsubscribe",
    "gmail_batch_get_metadata",
    "gmail_list_threads",
    "gmail_get_thread",
    "gmail_signature_preflight",
    "calendar_list_calendars",
    "calendar_get_calendar",
    "calendar_list_events",
    "calendar_search_events",
    "calendar_batch_get_events",
    "calendar_get_event",
    "mcp_health_check",
}
WRITE_TOOLS = {
    "drive_create_folder",
    "drive_upload_file",
    "docs_create_document",
    "docs_insert_text",
    "sheets_create_spreadsheet",
    "slides_create_presentation",
    "gmail_create_label",
    "gmail_create_draft",
    "gmail_untrash_message",
    "calendar_create_calendar",
    "calendar_create_event",
    "calendar_quick_add",
}
DESTRUCTIVE_TOOLS = {
    "drive_delete_file",
    "drive_empty_trash",
    "drive_purge_trash",
    "docs_replace_text",
    "sheets_update_values",
    "slides_replace_text",
    "gmail_delete_label",
    "gmail_send_message",
    "gmail_send_raw_message",
    "gmail_send_draft",
    "gmail_modify_message_labels",
    "gmail_trash_message",
    "gmail_delete_message",
    "gmail_one_click_unsubscribe",
    "calendar_delete_calendar",
    "calendar_update_event",
    "calendar_delete_event",
}
BILLABLE_MAPS_TOOLS = {
    "maps_geocode",
    "maps_reverse_geocode",
    "maps_place_text_search",
    "maps_place_details",
    "maps_compute_routes",
}
NAVIGATION_TOOLS = {
    "check_configuration",
    "list_capabilities",
    "get_endpoint_coverage",
    "get_tool_usage",
    "find_tools",
    "google_mcp_welcome",
    "google_mcp_list_capabilities",
    "google_mcp_get_endpoint_coverage",
    "google_mcp_get_tool_usage",
}
TOOL_DESCRIPTIONS = {
    "google_raw_request": (
        "Use this hidden read-only Google API escape hatch only when a documented GET "
        "or HEAD endpoint is not covered by a curated tool. Hosts, parameters, headers, "
        "methods, and returned data are constrained and bounded."
    ),
    "drive_list_files": (
        "Use this read-only Google Drive tool to list accessible files with optional "
        "query, ordering, pagination, and fields selection. Returns compact file "
        "metadata plus pagination metadata."
    ),
    "drive_search_files": (
        "Use this read-only Google Drive tool when you have a Drive query string and "
        "need matching files. Returns compact file metadata and the next page token."
    ),
    "drive_batch_get_metadata": (
        "Use this read-only Google Drive tool to fetch metadata for known file IDs in "
        "one call. Prefer fields selection to keep output small."
    ),
    "drive_get_file": (
        "Use this read-only Google Drive tool to fetch metadata for one known file ID. "
        "Returns ID, name, MIME type, parents, and other requested fields."
    ),
    "drive_create_folder": (
        "Use this Google Drive write tool to create a folder, optionally under a "
        "parent folder. It writes a new Drive folder and returns its ID and name."
    ),
    "drive_upload_file": (
        "Use this Google Drive write tool to upload text or base64 content as a new "
        "file, or set upload_mode='resumable' to start a metadata-only large-file "
        "upload session that avoids portal JSON payload limits."
    ),
    "drive_download_file": (
        "Use this read-only Google Drive tool to get a download/export URL or bounded "
        "base64 content for a file. Prefer return_mode='url' unless bytes are required."
    ),
    "drive_delete_file": (
        "Use this Google Drive destructive tool to trash a file or permanently delete "
        "one with confirm=true. Permanent deletion cannot be recovered through this MCP."
    ),
    "drive_empty_trash": (
        "Use this destructive Google Drive tool only to permanently delete all trashed "
        "files after confirm=true. It affects the authenticated user's trash."
    ),
    "drive_purge_trash": (
        "Compatibility alias for drive_empty_trash. Use only with confirm=true when the "
        "user explicitly wants Drive trash permanently emptied."
    ),
    "docs_create_document": (
        "Use this Google Docs write tool to create a blank document by title. It writes "
        "a new Doc and returns the provider response."
    ),
    "docs_get_document": (
        "Use this read-only Google Docs tool to fetch one document by ID. Use fields to "
        "avoid returning full document structure unless needed."
    ),
    "docs_insert_text": (
        "Use this Google Docs write tool to insert text at a document index. It changes "
        "the target document and returns the batchUpdate response."
    ),
    "docs_replace_text": (
        "Use this destructive Google Docs tool to replace matching document text. It can "
        "overwrite content across the document and returns the batchUpdate response."
    ),
    "sheets_create_spreadsheet": (
        "Use this Google Sheets write tool to create a blank spreadsheet by title. It "
        "writes a new Sheet and returns the provider response."
    ),
    "sheets_get_spreadsheet": (
        "Use this read-only Google Sheets tool to fetch spreadsheet metadata. Use fields "
        "to keep responses compact."
    ),
    "sheets_get_values": (
        "Use this read-only Google Sheets values tool to read one A1 range from a "
        "spreadsheet. Returns the values response from Google."
    ),
    "sheets_batch_get_values": (
        "Use this read-only Google Sheets values tool to read multiple A1 ranges in one "
        "call. Returns range values and render metadata."
    ),
    "sheets_update_values": (
        "Use this destructive Google Sheets values tool to overwrite cells in one A1 "
        "range. It writes values and returns update counts."
    ),
    "slides_create_presentation": (
        "Use this Google Slides write tool to create a blank presentation by title. It "
        "writes a new deck and returns the provider response."
    ),
    "slides_get_presentation": (
        "Use this read-only Google Slides tool to fetch presentation metadata and slide "
        "IDs. Use fields for compact output."
    ),
    "slides_replace_text": (
        "Use this destructive Google Slides tool to replace matching text throughout a "
        "presentation. It can overwrite slide content."
    ),
    "gmail_list_labels": (
        "Use this read-only Gmail tool to list labels for the authenticated mailbox. It "
        "defaults to compact label IDs and names."
    ),
    "gmail_create_label": (
        "Use this Gmail write tool to create a mailbox label. It writes a new label and "
        "returns the label resource."
    ),
    "gmail_delete_label": (
        "Use this destructive Gmail tool to delete a mailbox label. Set confirm=true "
        "when confirmation is required by runtime config."
    ),
    "gmail_list_messages": (
        "Use this read-only Gmail tool to list message IDs by query or label. It returns "
        "message stubs and pagination, not full message bodies."
    ),
    "gmail_search_messages": (
        "Use this read-only Gmail tool when you have a Gmail search query and need "
        "matching message IDs. Fetch bodies separately only when needed."
    ),
    "gmail_get_message": (
        "Use this read-only Gmail tool to fetch one message by ID. It defaults to "
        "metadata to avoid large or private body output."
    ),
    "gmail_get_message_headers": (
        "Use this read-only Gmail tool to fetch selected headers for one message. It "
        "returns a compact header map, snippet, labels, and thread ID."
    ),
    "gmail_get_message_body": (
        "Use this read-only Gmail tool to extract text/plain or text/html body content "
        "for one message when the user has asked to inspect email content."
    ),
    "gmail_batch_get_metadata": (
        "Use this read-only Gmail tool to fetch metadata for multiple message IDs. It "
        "accepts snake_case arguments and common camelCase aliases through the MCP wrapper."
    ),
    "gmail_list_threads": (
        "Use this read-only Gmail tool to list thread IDs by query or labels. Fetch a "
        "thread by ID for message-level details."
    ),
    "gmail_get_thread": (
        "Use this read-only Gmail tool to fetch one thread by ID. It defaults to "
        "metadata to reduce private content exposure."
    ),
    "gmail_signature_preflight": (
        "Internal read-only Gmail signature preflight. It returns only the selected "
        "send-as alias and SHA-256 binding fingerprints, never signature HTML."
    ),
    "gmail_send_message": (
        "Use this Gmail irreversible send tool only when the user explicitly approves "
        "sending. It sends from the authenticated mailbox and automatically appends "
        "that send-as identity's configured Gmail signature exactly once; it refuses "
        "to send when no signature is configured."
    ),
    "gmail_send_raw_message": (
        "Use this Gmail irreversible send tool only for approved raw MIME sends. It "
        "preserves the supplied base64url MIME payload and refuses to send when the "
        "configured Gmail signature is missing. Prefer gmail_send_message."
    ),
    "gmail_create_draft": (
        "Use this Gmail write tool to create a draft instead of sending. Prefer drafts "
        "when user approval is still needed. The configured send-as signature is "
        "included automatically; no unsigned draft is created when it is missing."
    ),
    "gmail_send_draft": (
        "Use this Gmail irreversible send tool only after explicit approval to send an "
        "existing draft. It refuses to send when the configured Gmail signature is "
        "missing; update the draft first when needed."
    ),
    "gmail_modify_message_labels": (
        "Use this destructive Gmail tool to add or remove labels from a message. It "
        "changes mailbox organization for the target message."
    ),
    "gmail_trash_message": (
        "Use this destructive Gmail tool to move a message to trash. It changes mailbox "
        "state and may require confirm=true."
    ),
    "gmail_untrash_message": (
        "Use this Gmail write tool to restore a trashed message. It changes mailbox "
        "state but does not permanently delete data."
    ),
    "gmail_delete_message": (
        "Use this destructive Gmail tool only when the user explicitly requests permanent "
        "message deletion. It cannot be undone through this MCP."
    ),
    "gmail_preview_one_click_unsubscribe": (
        "Use this read-only Gmail tool to preview RFC 8058 HTTPS one-click unsubscribe "
        "eligibility for one selected mailbox message. It verifies DKIM coverage of both "
        "unsubscribe headers and identifies the mailbox, sender, list, and message without "
        "returning the personalized unsubscribe URL or token."
    ),
    "gmail_one_click_unsubscribe": (
        "Use this Gmail destructive tool to execute RFC 8058 HTTPS one-click "
        "unsubscribe for one selected mailbox message. It verifies DKIM coverage of both "
        "headers, pins the public HTTPS destination, never accepts a caller URL or returns the personalized "
        "URL or token, and requires confirm=true for execution. A successful provider response "
        "means the request was accepted, not that future mail is guaranteed to stop."
    ),
    "calendar_list_calendars": (
        "Use this read-only Google Calendar tool to list calendars visible to the user. "
        "Returns compact calendar metadata and pagination."
    ),
    "calendar_get_calendar": (
        "Use this read-only Google Calendar tool to fetch metadata for one calendar ID. "
        "Returns summary, timezone, access role, and requested fields."
    ),
    "calendar_create_calendar": (
        "Use this Google Calendar write tool to create a secondary calendar. It writes "
        "a new calendar and returns the provider response."
    ),
    "calendar_delete_calendar": (
        "Use this destructive Google Calendar tool only when the user explicitly wants "
        "to delete a calendar. It may require confirm=true."
    ),
    "calendar_list_events": (
        "Use this read-only Google Calendar tool to list events, usually with time_min "
        "and time_max. The wrapper accepts common camelCase aliases such as timeMin and timeMax."
    ),
    "calendar_search_events": (
        "Use this read-only Google Calendar tool to search events with a query and "
        "optional time window. Returns compact event metadata and pagination."
    ),
    "calendar_batch_get_events": (
        "Use this read-only Google Calendar tool to fetch multiple known event IDs from "
        "one calendar. Returns compact event metadata."
    ),
    "calendar_get_event": (
        "Use this read-only Google Calendar tool to fetch one event by calendar ID and "
        "event ID. Use fields to keep output compact."
    ),
    "calendar_create_event": (
        "Use this Google Calendar write tool to create an event in a calendar. It can "
        "invite attendees, request conference creation, send attendee updates, and write "
        "to the authenticated user's calendar."
    ),
    "calendar_update_event": (
        "Use this destructive Google Calendar tool to patch an existing event. It can "
        "overwrite event details and send attendee updates."
    ),
    "calendar_delete_event": (
        "Use this destructive Google Calendar tool to delete an event. It may notify "
        "attendees depending on send_updates and requires confirmed intent."
    ),
    "calendar_quick_add": (
        "Use this Google Calendar write tool to create an event from natural language "
        "text. Prefer explicit create_event when dates or attendees must be controlled."
    ),
    "mcp_health_check": (
        "Use this diagnostic tool to verify Google OAuth readiness, scopes, cache state, "
        "and optional safe API checks. It never returns credential values."
    ),
    "google_mcp_welcome": (
        "Use this read-only navigation tool first to understand Google MCP setup, tool "
        "groups, safety rules, and recommended next discovery calls."
    ),
    "google_mcp_list_capabilities": (
        "Use this read-only navigation tool to list Google provider categories, grouped "
        "tools, and read/write/destructive risk levels."
    ),
    "google_mcp_get_endpoint_coverage": (
        "Use this read-only navigation tool to inspect endpoint parity against official "
        "Google REST discovery resources by API, resource, or coverage status."
    ),
    "google_mcp_get_tool_usage": (
        "Use this read-only navigation tool to get usage, side effects, and related "
        "tools for a specific Google MCP tool."
    ),
    "check_configuration": (
        "Use this local read-only navigation tool to check service-access readiness and "
        "whether the current request supplied every Google BYOK header, without "
        "contacting Google or exposing credential values."
    ),
    "list_capabilities": (
        "Use this local read-only navigation tool to return Google ToolManifest counts "
        "or the complete lossless provider-owned descriptor catalog."
    ),
    "get_endpoint_coverage": (
        "Use this local read-only navigation tool to inspect bounded Google endpoint "
        "coverage by provider API and implementation status."
    ),
    "get_tool_usage": (
        "Use this local read-only navigation tool to resolve one native, canonical, or "
        "alias identity to its complete lossless ToolManifest descriptor."
    ),
    "find_tools": (
        "Use this local read-only navigation tool to rank Google tools for a task using "
        "punctuation-normalized multi-token search and optional category or risk filters."
    ),
}

COMMON_PARAMETER_DESCRIPTIONS = {
    "query": "Provider query string used to filter results.",
    "page_size": "Maximum number of items to request from Google for this page.",
    "max_results": "Maximum number of items to request from Google for this page.",
    "fields": "Optional Google partial-response fields selector for compact output.",
    "order_by": "Optional provider order expression.",
    "page_token": "Provider pagination token returned by a previous list call.",
    "file_id": "Google Drive file ID.",
    "file_ids": "List of Google Drive file IDs.",
    "name": "Provider-visible resource name.",
    "parent_id": (
        "Optional Google Drive parent folder ID. Folder-style aliases such as "
        "folder_id, folderId, parent_folder_id, parentFolderId, and parents are "
        "normalized here."
    ),
    "allow_any_parent": "Set true only when intentionally bypassing the configured Drive parent allowlist.",
    "content": "Text or base64 content for direct uploads. Leave empty for resumable sessions.",
    "mime_type": "MIME type for uploaded content.",
    "is_base64": "Set true when content is base64 encoded.",
    "upload_mode": "Use direct for small content in the MCP request, or resumable to create a Google upload session for large files.",
    "file_size": "Optional byte size for a resumable upload session.",
    "export_mime_type": "MIME type to export Google-native files as.",
    "include_content": "Set true to include bounded base64 content in the response.",
    "offset": "Zero-based decoded byte offset for paginated attachment content.",
    "chunk_bytes": (
        "Maximum decoded attachment bytes to return in this page. Portal mode caps pages at "
        "19456 bytes so the complete MCP envelope remains inside the broker result boundary."
    ),
    "drive_file_name": "File name to create in Google Drive for a Gmail attachment transfer.",
    "drive_parent_id": "Optional private Google Drive folder ID for the transferred attachment.",
    "return_mode": "Return mode for Drive downloads.",
    "max_bytes": "Maximum bytes to return when including file content.",
    "max_body_chars": (
        "Maximum characters returned per plain-text or HTML Gmail body. "
        "Defaults to 8000 and is capped at 100000."
    ),
    "range_start": "Optional byte-range start for downloads.",
    "range_end": "Optional byte-range end for downloads.",
    "mode": "Deletion mode.",
    "confirm": "Required true for destructive operations and billable Google Maps calls.",
    "title": "Provider-visible title for the new resource.",
    "document_id": "Google Docs document ID.",
    "text": "Text to insert or quick-add.",
    "index": "Google Docs structural insertion index.",
    "contains_text": "Text to find and replace.",
    "replace_text": "Replacement text.",
    "match_case": "Whether text matching should be case-sensitive.",
    "spreadsheet_id": "Google Sheets spreadsheet ID.",
    "range_a1": "A1 notation range, for example Sheet1!A1:C20.",
    "ranges": "List of A1 notation ranges.",
    "value_render_option": "Google Sheets value render option.",
    "date_time_render_option": "Google Sheets date/time render option.",
    "major_dimension": "Google Sheets major dimension.",
    "values": "Two-dimensional array of cell values.",
    "value_input_option": "How Google Sheets should interpret written values.",
    "presentation_id": "Google Slides presentation ID.",
    "label_id": "Gmail label ID.",
    "label_list_visibility": "Gmail label list visibility value.",
    "message_list_visibility": "Gmail message list visibility value.",
    "label_ids": "Gmail label IDs used to filter results.",
    "include_spam_trash": "Whether to include spam and trash in Gmail list/search results.",
    "message_id": "Gmail message ID.",
    "expected_mailbox": (
        "Exact Gmail profile address selected by the user. The tool fails closed if it does "
        "not match the authenticated mailbox."
    ),
    "message_ids": "List of Gmail message IDs.",
    "format": "Gmail message or thread format.",
    "metadata_headers": "Gmail metadata headers to return.",
    "headers": "Deprecated raw-request argument; caller-supplied raw HTTP headers are rejected.",
    "prefer_html": "Return HTML body when available instead of plain text.",
    "thread_id": "Gmail thread ID.",
    "to": "Recipient email address list accepted by Gmail.",
    "subject": "Email subject line.",
    "body": "Email body content.",
    "cc": "Optional CC recipients.",
    "bcc": "Optional BCC recipients.",
    "reply_to": "Optional Reply-To header.",
    "from_alias": "Optional configured Gmail send-as alias.",
    "expected_signature_fingerprint": (
        "Portal-generated SHA-256 binding for the configured Gmail signature. "
        "Leave blank outside the Portal preflight flow."
    ),
    "expected_message_fingerprint": (
        "Portal-generated SHA-256 binding for an existing Gmail draft. "
        "Leave blank outside the Portal preflight flow."
    ),
    "is_html": "Set true when email body is HTML.",
    "raw_base64": "Base64url-encoded raw MIME message.",
    "draft_id": "Gmail draft ID.",
    "add_label_ids": "Gmail label IDs to add.",
    "remove_label_ids": "Gmail label IDs to remove.",
    "calendar_id": "Google Calendar calendar ID, often 'primary'.",
    "time_min": "Inclusive lower event time bound as RFC3339 timestamp.",
    "time_max": "Exclusive upper event time bound as RFC3339 timestamp.",
    "single_events": "Whether recurring events should be expanded into instances.",
    "event_ids": "List of Google Calendar event IDs.",
    "event_id": "Google Calendar event ID.",
    "summary": "Calendar summary or event title.",
    "description": "Optional provider-visible description.",
    "time_zone": "IANA time zone such as America/New_York or UTC.",
    "start_iso": "Event start as RFC3339 date-time or date for all-day events.",
    "end_iso": "Event end as RFC3339 date-time or date for all-day events.",
    "location": "Optional event location.",
    "attendees": "Optional attendee email addresses.",
    "all_day": "Set true to create all-day date events.",
    "event_patch": "Google Calendar events.patch request body.",
    "send_updates": "How Google Calendar should notify attendees.",
    "run_checks": "Whether to call safe Google API health checks.",
    "warm_all": "Whether to warm all supported Google service clients.",
    "doc_id": "Optional document ID for deeper Docs health check.",
    "sheet_id": "Optional spreadsheet ID for deeper Sheets health check.",
    "slide_id": "Optional presentation ID for deeper Slides health check.",
    "method": "HTTP method for google_raw_request.",
    "url": "Google API URL or relative path for google_raw_request.",
    "params": "Optional query parameters for google_raw_request.",
    "json_body": "Deprecated raw-request argument; raw request bodies are rejected.",
    "category": "Optional capability category filter.",
    "risk": "Optional exact read, write, or destructive manifest risk filter.",
    "limit": "Maximum bounded result count; defaults to 8 and cannot exceed 25 for tool search.",
    "include_descriptors": "When true, return every complete ToolManifest descriptor; false returns counts only.",
    "include_legacy": "When true, include legacy broker-reachable tools in discovery; hidden tools remain excluded.",
    "api": "Optional Google API filter such as drive, docs, sheets, slides, gmail, or calendar.",
    "resource": "Optional provider resource filter such as files, users.messages, or events.",
    "status": "Optional coverage status filter.",
    "tool_name": "Google MCP tool name to describe.",
}

PARAMETER_ENUMS = {
    "method": ["GET", "HEAD"],
    "return_mode": ["", "url", "base64", "both"],
    "upload_mode": ["direct", "resumable"],
    "mode": ["trash", "permanent"],
    "format": ["minimal", "metadata", "full", "raw"],
    "value_input_option": ["RAW", "USER_ENTERED"],
    "label_list_visibility": ["labelShow", "labelShowIfUnread", "labelHide"],
    "message_list_visibility": ["show", "hide"],
    "send_updates": ["all", "externalOnly", "none"],
    "risk": ["", "read", "write", "destructive"],
    "status": [
        "",
        "implemented",
        "partially_implemented",
        "missing",
        "intentionally_excluded",
        "blocked_scope",
    ],
    "api": ["", "drive", "docs", "sheets", "slides", "gmail", "calendar"],
}

TOOL_PARAMETER_ENUMS = {
    ("slides_get_page_thumbnail", "mime_type"): ["PNG", "JPEG"],
}

CAPABILITY_GROUPS = [
    {
        "category": "Drive API v3 files",
        "read": [
            "drive_list_files",
            "drive_search_files",
            "drive_batch_get_metadata",
            "drive_get_file",
            "drive_download_file",
        ],
        "write": ["drive_create_folder", "drive_upload_file"],
        "destructive": ["drive_delete_file", "drive_empty_trash", "drive_purge_trash"],
    },
    {
        "category": "Docs API v1 documents",
        "read": ["docs_get_document"],
        "write": ["docs_create_document", "docs_insert_text"],
        "destructive": ["docs_replace_text"],
    },
    {
        "category": "Sheets API v4 spreadsheets and values",
        "read": [
            "sheets_get_spreadsheet",
            "sheets_get_values",
            "sheets_batch_get_values",
        ],
        "write": ["sheets_create_spreadsheet"],
        "destructive": ["sheets_update_values"],
    },
    {
        "category": "Slides API v1 presentations",
        "read": ["slides_get_presentation"],
        "write": ["slides_create_presentation"],
        "destructive": ["slides_replace_text"],
    },
    {
        "category": "Gmail API v1 labels, messages, threads, drafts",
        "read": [
            "gmail_list_labels",
            "gmail_list_messages",
            "gmail_search_messages",
            "gmail_get_message",
            "gmail_get_message_headers",
            "gmail_get_message_body",
            "gmail_batch_get_metadata",
            "gmail_list_threads",
            "gmail_get_thread",
            "gmail_signature_preflight",
        ],
        "write": ["gmail_create_label", "gmail_create_draft", "gmail_untrash_message"],
        "destructive": [
            "gmail_delete_label",
            "gmail_send_message",
            "gmail_send_raw_message",
            "gmail_send_draft",
            "gmail_modify_message_labels",
            "gmail_trash_message",
            "gmail_delete_message",
        ],
    },
    {
        "category": "Calendar API v3 calendars and events",
        "read": [
            "calendar_list_calendars",
            "calendar_get_calendar",
            "calendar_list_events",
            "calendar_search_events",
            "calendar_batch_get_events",
            "calendar_get_event",
        ],
        "write": [
            "calendar_create_calendar",
            "calendar_create_event",
            "calendar_quick_add",
        ],
        "destructive": [
            "calendar_delete_calendar",
            "calendar_update_event",
            "calendar_delete_event",
        ],
    },
    {
        "category": "MCP navigation and diagnostics",
        "read": [
            "google_mcp_welcome",
            "google_mcp_list_capabilities",
            "google_mcp_get_endpoint_coverage",
            "google_mcp_get_tool_usage",
            "mcp_health_check",
            "google_raw_request",
        ],
        "write": [],
        "destructive": [],
    },
]

ENDPOINT_COVERAGE = [
    {
        "api": "drive",
        "resource": "files",
        "status": "partially_implemented",
        "implemented": ["create", "delete", "emptyTrash", "export", "get", "list"],
        "missing": [
            "copy",
            "download",
            "generateCseToken",
            "generateIds",
            "listLabels",
            "modifyLabels",
            "update",
            "watch",
        ],
        "tool_refs": [
            "drive_list_files",
            "drive_search_files",
            "drive_get_file",
            "drive_batch_get_metadata",
            "drive_create_folder",
            "drive_upload_file",
            "drive_download_file",
            "drive_delete_file",
            "drive_empty_trash",
        ],
    },
    {
        "api": "drive",
        "resource": "about/apps/changes/comments/replies/permissions/drives/revisions/channels",
        "status": "missing",
        "implemented": [],
        "missing": [
            "about.get",
            "apps.get",
            "apps.list",
            "changes.getStartPageToken",
            "changes.list",
            "comments.*",
            "replies.*",
            "permissions.*",
            "drives.*",
            "revisions.*",
            "channels.stop",
        ],
        "tool_refs": ["google_raw_request"],
    },
    {
        "api": "docs",
        "resource": "documents",
        "status": "implemented",
        "implemented": ["create", "get", "batchUpdate"],
        "missing": [],
        "tool_refs": [
            "docs_create_document",
            "docs_get_document",
            "docs_insert_text",
            "docs_replace_text",
        ],
    },
    {
        "api": "sheets",
        "resource": "spreadsheets",
        "status": "partially_implemented",
        "implemented": ["create", "get"],
        "missing": ["batchUpdate", "getByDataFilter"],
        "tool_refs": ["sheets_create_spreadsheet", "sheets_get_spreadsheet"],
    },
    {
        "api": "sheets",
        "resource": "spreadsheets.values",
        "status": "partially_implemented",
        "implemented": ["batchGet", "get", "update"],
        "missing": [
            "append",
            "batchClear",
            "batchClearByDataFilter",
            "batchGetByDataFilter",
            "batchUpdate",
            "batchUpdateByDataFilter",
            "clear",
        ],
        "tool_refs": [
            "sheets_get_values",
            "sheets_batch_get_values",
            "sheets_update_values",
        ],
    },
    {
        "api": "sheets",
        "resource": "spreadsheets.developerMetadata/spreadsheets.sheets",
        "status": "missing",
        "implemented": [],
        "missing": ["developerMetadata.get", "developerMetadata.search", "sheets.copyTo"],
        "tool_refs": ["google_raw_request"],
    },
    {
        "api": "slides",
        "resource": "presentations",
        "status": "implemented",
        "implemented": ["batchUpdate", "create", "get"],
        "missing": [],
        "tool_refs": [
            "slides_create_presentation",
            "slides_get_presentation",
            "slides_replace_text",
        ],
    },
    {
        "api": "slides",
        "resource": "presentations.pages",
        "status": "missing",
        "implemented": [],
        "missing": ["get", "getThumbnail"],
        "tool_refs": ["google_raw_request"],
    },
    {
        "api": "gmail",
        "resource": "users.labels/users.messages/users.threads/users.drafts",
        "status": "partially_implemented",
        "implemented": [
            "labels.create",
            "labels.delete",
            "labels.list",
            "messages.delete",
            "messages.get",
            "messages.list",
            "messages.modify",
            "messages.send",
            "messages.trash",
            "messages.untrash",
            "threads.get",
            "threads.list",
            "drafts.create",
            "drafts.send",
        ],
        "missing": [
            "labels.get",
            "labels.patch",
            "labels.update",
            "messages.batchDelete",
            "messages.batchModify",
            "messages.import",
            "messages.insert",
            "messages.attachments.get",
            "threads.delete",
            "threads.modify",
            "threads.trash",
            "threads.untrash",
            "drafts.delete",
            "drafts.get",
            "drafts.list",
            "drafts.update",
        ],
        "tool_refs": [
            "gmail_list_labels",
            "gmail_create_label",
            "gmail_delete_label",
            "gmail_list_messages",
            "gmail_search_messages",
            "gmail_get_message",
            "gmail_get_message_headers",
            "gmail_get_message_body",
            "gmail_batch_get_metadata",
            "gmail_list_threads",
            "gmail_get_thread",
            "gmail_create_draft",
            "gmail_send_draft",
            "gmail_send_message",
            "gmail_send_raw_message",
            "gmail_modify_message_labels",
            "gmail_trash_message",
            "gmail_untrash_message",
            "gmail_delete_message",
        ],
    },
    {
        "api": "gmail",
        "resource": "users.history/users.settings/users.watch",
        "status": "blocked_scope",
        "implemented": [],
        "missing": ["history.list", "settings.*", "users.getProfile", "users.stop", "users.watch"],
        "tool_refs": ["mcp_health_check", "google_raw_request"],
    },
    {
        "api": "calendar",
        "resource": "calendars/calendarList/events",
        "status": "partially_implemented",
        "implemented": [
            "calendars.delete",
            "calendars.get",
            "calendars.insert",
            "calendarList.list",
            "events.delete",
            "events.get",
            "events.insert",
            "events.list",
            "events.patch",
            "events.quickAdd",
        ],
        "missing": [
            "calendars.clear",
            "calendars.patch",
            "calendars.update",
            "calendarList.delete",
            "calendarList.get",
            "calendarList.insert",
            "calendarList.patch",
            "calendarList.update",
            "calendarList.watch",
            "events.import",
            "events.instances",
            "events.move",
            "events.update",
            "events.watch",
        ],
        "tool_refs": [
            "calendar_list_calendars",
            "calendar_get_calendar",
            "calendar_create_calendar",
            "calendar_delete_calendar",
            "calendar_list_events",
            "calendar_search_events",
            "calendar_batch_get_events",
            "calendar_get_event",
            "calendar_create_event",
            "calendar_update_event",
            "calendar_delete_event",
            "calendar_quick_add",
        ],
    },
    {
        "api": "calendar",
        "resource": "acl/channels/colors/freebusy/settings",
        "status": "missing",
        "implemented": [],
        "missing": ["acl.*", "channels.stop", "colors.get", "freebusy.query", "settings.*"],
        "tool_refs": ["google_raw_request"],
    },
]


def _tool_registry() -> dict[str, Any]:
    manager = getattr(mcp, "_tool_manager", None)
    tools = getattr(manager, "_tools", None)
    if isinstance(tools, dict):
        return tools
    tools = getattr(manager, "tools", None)
    if isinstance(tools, dict):
        return tools
    return {}


def _annotation_for_tool(tool_name: str) -> ToolAnnotations:
    if tool_name in NAVIGATION_TOOLS:
        return NAVIGATION_TOOL
    if tool_name in BILLABLE_MAPS_TOOLS:
        return BILLABLE_READ_GOOGLE_TOOL
    if tool_name in READ_ONLY_TOOLS:
        return READ_GOOGLE_TOOL
    if tool_name in WRITE_TOOLS:
        return WRITE_GOOGLE_TOOL
    if tool_name in DESTRUCTIVE_TOOLS:
        return DESTRUCTIVE_GOOGLE_TOOL
    return WRITE_GOOGLE_TOOL


def _parameter_description(tool_name: str, parameter_name: str) -> str:
    if tool_name == "google_mcp_get_endpoint_coverage" and parameter_name == "status":
        return "Coverage status filter: implemented, missing, intentionally_excluded, or blocked_scope."
    if tool_name == "google_mcp_get_endpoint_coverage" and parameter_name == "resource":
        return "Provider resource filter, for example files, users.messages, or events."
    return COMMON_PARAMETER_DESCRIPTIONS.get(
        parameter_name,
        f"Argument for {tool_name}.",
    )


def _apply_tool_metadata() -> None:
    for name, tool in _tool_registry().items():
        tool.annotations = _annotation_for_tool(name)
        description = TOOL_DESCRIPTIONS.get(name)
        if description:
            tool.description = description
        properties = tool.parameters.get("properties", {})
        for parameter_name, schema in properties.items():
            if isinstance(schema, dict):
                schema.setdefault("description", _parameter_description(name, parameter_name))
                enum_values = TOOL_PARAMETER_ENUMS.get(
                    (name, parameter_name),
                    PARAMETER_ENUMS.get(parameter_name),
                )
                if enum_values and "enum" not in schema:
                    schema["enum"] = enum_values


@mcp.tool()
async def google_raw_request(
    method: str,
    url: str,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> str:
    """Send a constrained read-only request to an allowlisted Google API host."""
    normalized_method = method.strip().upper()
    if normalized_method not in {"GET", "HEAD"}:
        raise ValueError("raw_request only permits GET and HEAD methods.")
    if json_body is not None:
        raise ValueError("raw_request does not permit a JSON request body.")
    if headers:
        raise ValueError("raw_request does not permit caller-supplied HTTP headers.")
    _validate_raw_request_params(params)

    def _request():
        session, cached = client.get_session()
        response = session.request(
            normalized_method,
            _validate_raw_request_url(url),
            params=params,
            stream=True,
            allow_redirects=False,
        )
        payload = _bounded_provider_payload(response, "Google raw request")
        return payload, {"cached_session": cached}

    return await run_tool(
        "raw",
        "google_raw_request",
        _request,
        allow_retry=False,
    )


@mcp.tool()
async def drive_list_files(
    query: str = "",
    page_size: int = 100,
    fields: str = "",
    order_by: str = "",
    page_token: str = "",
) -> str:
    """List files in Google Drive using the v3 API."""

    effective_fields = fields or DEFAULT_DRIVE_FIELDS

    def _list_files():
        service, cached = client.get_service("drive", "v3")
        request = service.files().list(
            q=query or None,
            pageSize=page_size,
            fields=effective_fields,
            orderBy=order_by or None,
            pageToken=page_token or None,
        )
        data = request.execute()
        return _attach_page_meta(data, cached)

    return await run_tool(
        "drive",
        "list_files",
        _list_files,
        allow_retry=True,
        suggested_fields=DEFAULT_DRIVE_FIELDS,
    )


@mcp.tool()
async def drive_search_files(
    query: str,
    page_size: int = 100,
    fields: str = "",
    order_by: str = "",
    page_token: str = "",
) -> str:
    """Search Drive files using a query string."""

    effective_fields = fields or DEFAULT_DRIVE_FIELDS

    def _search_files():
        if not query:
            raise ValueError("query cannot be empty")
        service, cached = client.get_service("drive", "v3")
        request = service.files().list(
            q=query,
            pageSize=page_size,
            fields=effective_fields,
            orderBy=order_by or None,
            pageToken=page_token or None,
            supportsAllDrives=True,
            includeItemsFromAllDrives=True,
        )
        data = request.execute()
        return _attach_page_meta(data, cached)

    return await run_tool(
        "drive",
        "search_files",
        _search_files,
        allow_retry=True,
        suggested_fields=DEFAULT_DRIVE_FIELDS,
    )


@mcp.tool()
async def drive_batch_get_metadata(
    file_ids: list[str],
    fields: str = "",
) -> str:
    """Fetch Drive file metadata for multiple file IDs."""

    effective_fields = fields or DEFAULT_DRIVE_GET_FIELDS

    def _batch_get():
        if not file_ids:
            raise ValueError("file_ids cannot be empty")
        _validate_fanout_items(file_ids, "file_ids")
        service, cached = client.get_service("drive", "v3")
        files = []
        for file_id in file_ids:
            if not file_id:
                continue
            request = service.files().get(fileId=file_id, fields=effective_fields)
            files.append(request.execute())
        return {"files": files}, {"cached_service": cached}

    return await run_tool(
        "drive",
        "batch_get_metadata",
        _batch_get,
        allow_retry=True,
        suggested_fields=DEFAULT_DRIVE_GET_FIELDS,
    )


@mcp.tool()
async def drive_get_file(
    file_id: str,
    fields: str = "",
) -> str:
    """Get Drive file metadata."""

    effective_fields = fields or DEFAULT_DRIVE_GET_FIELDS

    def _get_file():
        if not file_id:
            raise ValueError("file_id cannot be empty")
        service, cached = client.get_service("drive", "v3")
        request = service.files().get(fileId=file_id, fields=effective_fields)
        return request.execute(), {"cached_service": cached}

    return await run_tool(
        "drive",
        "get_file",
        _get_file,
        allow_retry=True,
        suggested_fields=DEFAULT_DRIVE_GET_FIELDS,
    )


@mcp.tool()
async def drive_create_folder(
    name: str,
    parent_id: str = "",
    allow_any_parent: bool = False,
) -> str:
    """Create a Drive folder."""

    def _create_folder():
        if not name:
            raise ValueError("name cannot be empty")
        service, cached = client.get_service("drive", "v3")
        effective_parent_id = _enforce_drive_allowlist(parent_id, allow_any_parent)
        body: dict[str, Any] = {
            "name": name,
            "mimeType": "application/vnd.google-apps.folder",
        }
        if effective_parent_id:
            body["parents"] = [effective_parent_id]
        request = service.files().create(body=body, fields="id,name")
        return request.execute(), {"cached_service": cached}

    return await run_tool("drive", "create_folder", _create_folder, allow_retry=False)


@mcp.tool()
async def drive_upload_file(
    name: str,
    content: str | None = None,
    mime_type: str = "text/plain",
    parent_id: str = "",
    is_base64: bool = False,
    allow_any_parent: bool = False,
    upload_mode: str = "direct",
    file_size: int | None = None,
    fields: str = "",
) -> str:
    """Upload a file to Drive directly or start a resumable upload session."""

    def _upload():
        if not name:
            raise ValueError("name cannot be empty")
        mode = (upload_mode or "direct").strip().lower()
        if mode not in {"direct", "resumable"}:
            raise ValueError("upload_mode must be one of: direct, resumable.")
        effective_fields = fields or DEFAULT_DRIVE_UPLOAD_FIELDS
        effective_parent_id = _enforce_drive_allowlist(parent_id, allow_any_parent)
        body: dict[str, Any] = {"name": name}
        if effective_parent_id:
            body["parents"] = [effective_parent_id]

        if mode == "resumable":
            if content not in {None, ""}:
                raise ValueError(
                    "content must be empty when upload_mode='resumable'. "
                    "Upload the file bytes to the returned upload_url."
                )
            upload_size: int | None = None
            if file_size is not None:
                try:
                    upload_size = int(file_size)
                except (TypeError, ValueError) as exc:
                    raise ValueError("file_size must be a non-negative integer.") from exc
                if upload_size < 0:
                    raise ValueError("file_size must be a non-negative integer.")
            if not mime_type:
                mime = "application/octet-stream"
            else:
                mime = mime_type

            session, cached = client.get_session()
            headers = {
                "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Type": mime,
            }
            if upload_size is not None:
                headers["X-Upload-Content-Length"] = str(upload_size)
            response = session.post(
                "https://www.googleapis.com/upload/drive/v3/files",
                params={"uploadType": "resumable", "fields": effective_fields},
                json=body,
                headers=headers,
                stream=True,
                allow_redirects=False,
            )
            response_payload = _bounded_provider_payload(response, "Google Drive")
            payload: dict[str, Any] = {
                **response_payload,
                "headers": {
                    "content_type": response.headers.get("content-type", ""),
                    "location_present": bool(response.headers.get("Location")),
                },
            }
            if not response.ok:
                raise _provider_error(
                    "Google Drive",
                    payload,
                    status=response.status_code,
                    retry_after=_retry_after_seconds(dict(response.headers or {})),
                )
            upload_url = response.headers.get("Location")
            if not upload_url:
                raise _provider_error(
                    "Google Drive",
                    payload,
                    status=response.status_code,
                    message="Google Drive did not return a resumable upload session URI.",
                )
            upload_headers: dict[str, Any] = {"Content-Type": mime}
            if upload_size is not None:
                upload_headers["Content-Length"] = upload_size
            return (
                {
                    "upload_mode": "resumable",
                    "file": body,
                    "upload_url": upload_url,
                    "upload_method": "PUT",
                    "upload_headers": upload_headers,
                    "chunk_size_multiple_bytes": DRIVE_RESUMABLE_CHUNK_MULTIPLE,
                    "expires_after": "Google Drive resumable session URIs expire after one week.",
                    "warning": "Treat upload_url as a temporary capability URL for this file upload only.",
                },
                {"cached_session": cached},
            )

        if content is None:
            raise ValueError(
                "content is required for direct uploads. For large files, use upload_mode='resumable'."
            )
        service, cached = client.get_service("drive", "v3")
        data = base64.b64decode(content.encode("ascii")) if is_base64 else content.encode("utf-8")
        use_resumable_upload = len(data) >= DRIVE_RESUMABLE_UPLOAD_THRESHOLD_BYTES
        media = MediaInMemoryUpload(
            data,
            mimetype=mime_type,
            chunksize=DRIVE_RESUMABLE_CHUNK_MULTIPLE,
            resumable=use_resumable_upload,
        )
        request = service.files().create(
            body=body,
            media_body=media,
            fields=effective_fields,
        )
        response = (
            _execute_resumable_upload(request, len(data))
            if use_resumable_upload
            else request.execute()
        )
        return response, {"cached_service": cached}

    return await run_tool("drive", "upload_file", _upload, allow_retry=False)


@mcp.tool()
async def drive_download_file(
    file_id: str,
    export_mime_type: str = "",
    include_content: bool = False,
    return_mode: str = "",
    max_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES,
    range_start: int | None = None,
    range_end: int | None = None,
) -> str:
    """Download a file from Drive. For Google Docs/Sheets/Slides, use export."""

    def _download():
        if not file_id:
            raise ValueError("file_id cannot be empty")
        effective_max_bytes = _effective_download_limit(max_bytes)
        mode = (return_mode or "").strip().lower()
        if mode and mode not in {"url", "base64", "both"}:
            raise ValueError("return_mode must be one of: url, base64, both.")
        include_data = include_content
        if mode:
            include_data = mode in {"base64", "both"}
        include_url = mode in {"", "url", "both"}
        service, cached_service = client.get_service("drive", "v3")
        metadata = (
            service.files()
            .get(fileId=file_id, fields="id,name,mimeType,size,webViewLink,webContentLink")
            .execute()
        )
        mime_type = metadata.get("mimeType", "")

        download_mime = export_mime_type
        if mime_type.startswith("application/vnd.google-apps") and not export_mime_type:
            if mime_type.endswith("document"):
                download_mime = "text/plain"
            elif mime_type.endswith("spreadsheet"):
                download_mime = "text/csv"
            elif mime_type.endswith("presentation"):
                download_mime = "application/pdf"
            else:
                download_mime = "application/pdf"

        if mime_type.startswith("application/vnd.google-apps"):
            download_url = (
                "https://www.googleapis.com/drive/v3/files/"
                f"{file_id}/export?mimeType={urllib.parse.quote(download_mime)}"
            )
        else:
            download_url = f"https://www.googleapis.com/drive/v3/files/{file_id}?alt=media"
            download_mime = mime_type

        response_payload: dict[str, Any] = {
            "file": metadata,
            "download_mime_type": download_mime,
        }
        if include_url:
            response_payload["download_url"] = download_url
        if not include_data:
            return response_payload, {"cached_service": cached_service}

        size = metadata.get("size")
        if size is not None:
            try:
                size_int = int(size)
            except (TypeError, ValueError):
                size_int = None
            else:
                if size_int > effective_max_bytes:
                    response_payload["too_large"] = True
                    response_payload["size"] = size_int
                    response_payload["max_bytes"] = effective_max_bytes
                    return response_payload, {"cached_service": cached_service}

        session, cached_session = client.get_session()
        headers: dict[str, str] = {}
        if range_start is not None or range_end is not None:
            if range_start is not None and range_start < 0:
                raise ValueError("range_start must be non-negative.")
            if range_end is not None and range_end < 0:
                raise ValueError("range_end must be non-negative.")
            if range_start is not None and range_end is not None and range_end < range_start:
                raise ValueError("range_end must be greater than or equal to range_start.")
            start = range_start or 0
            end = "" if range_end is None else str(range_end)
            headers["Range"] = f"bytes={start}-{end}"
        response = session.get(download_url, headers=headers, stream=True)
        if not response.ok:
            raise RuntimeError(f"Drive download failed with status {response.status_code}.")

        content_length = response.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > effective_max_bytes:
                    response_payload["too_large"] = True
                    response_payload["size"] = int(content_length)
                    response_payload["max_bytes"] = effective_max_bytes
                    response.close()
                    return response_payload, {
                        "cached_service": cached_service,
                        "cached_session": cached_session,
                    }
            except (TypeError, ValueError):
                pass

        buffer = io.BytesIO()
        total = 0
        for chunk in response.iter_content(chunk_size=1024 * 256):
            if not chunk:
                continue
            total += len(chunk)
            if total > effective_max_bytes:
                response_payload["too_large"] = True
                response_payload["size"] = total
                response_payload["max_bytes"] = effective_max_bytes
                response.close()
                return response_payload, {
                    "cached_service": cached_service,
                    "cached_session": cached_session,
                }
            buffer.write(chunk)

        content_bytes = buffer.getvalue()
        response_payload["content_base64"] = base64.b64encode(content_bytes).decode("ascii")
        response_payload["content_bytes"] = len(content_bytes)
        return response_payload, {
            "cached_service": cached_service,
            "cached_session": cached_session,
        }

    return await run_tool("drive", "download_file", _download, allow_retry=True)


@mcp.tool()
async def drive_delete_file(
    file_id: str,
    mode: str = "trash",
    confirm: bool = False,
) -> str:
    """Trash or permanently delete a Drive file."""

    def _delete_file():
        if not file_id:
            raise ValueError("file_id cannot be empty")
        action = (mode or "trash").strip().lower()
        if action not in {"trash", "permanent"}:
            raise ValueError("mode must be one of: trash, permanent.")
        service, cached = client.get_service("drive", "v3")
        if action == "trash":
            request = service.files().update(
                fileId=file_id,
                body={"trashed": True},
                fields="id,trashed",
            )
            return request.execute(), {"cached_service": cached}
        _require_confirm("permanently delete a Drive file", confirm)
        service.files().delete(fileId=file_id).execute()
        return {"id": file_id, "deleted": True}, {"cached_service": cached}

    return await run_tool("drive", "delete_file", _delete_file, allow_retry=False)


@mcp.tool()
async def drive_empty_trash(confirm: bool = False) -> str:
    """Permanently delete all files in Drive trash."""

    def _empty_trash():
        _require_confirm("empty Drive trash", confirm)
        service, cached = client.get_service("drive", "v3")
        request = service.files().emptyTrash()
        request.execute()
        return {"status": "ok"}, {"cached_service": cached}

    return await run_tool("drive", "empty_trash", _empty_trash, allow_retry=False)


@mcp.tool()
async def drive_purge_trash(confirm: bool = False) -> str:
    """Alias for emptying Drive trash."""

    def _purge_trash():
        _require_confirm("purge Drive trash", confirm)
        service, cached = client.get_service("drive", "v3")
        request = service.files().emptyTrash()
        request.execute()
        return {"status": "ok"}, {"cached_service": cached}

    return await run_tool("drive", "purge_trash", _purge_trash, allow_retry=False)


@mcp.tool()
async def drive_about_get(fields: str = "user,storageQuota,importFormats,exportFormats") -> str:
    """Get Drive about/user/storage metadata."""

    def _about_get():
        service, cached = client.get_service("drive", "v3")
        return service.about().get(fields=fields).execute(), {"cached_service": cached}

    return await run_tool("drive", "about_get", _about_get, allow_retry=True)


@mcp.tool()
async def drive_list_permissions(
    file_id: str, fields: str = "permissions(id,type,role,emailAddress,domain),nextPageToken"
) -> str:
    """List Drive file permissions."""

    def _list_permissions():
        if not file_id:
            raise ValueError("file_id cannot be empty")
        service, cached = client.get_service("drive", "v3")
        request = service.permissions().list(fileId=file_id, fields=fields)
        data = request.execute()
        return _attach_page_meta(data, cached)

    return await run_tool("drive", "list_permissions", _list_permissions, allow_retry=True)


@mcp.tool()
async def drive_get_permission(file_id: str, permission_id: str, fields: str = "") -> str:
    """Get one Drive permission."""

    def _get_permission():
        if not file_id or not permission_id:
            raise ValueError("file_id and permission_id are required")
        service, cached = client.get_service("drive", "v3")
        request = service.permissions().get(
            fileId=file_id,
            permissionId=permission_id,
            fields=fields or None,
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool("drive", "get_permission", _get_permission, allow_retry=True)


@mcp.tool()
async def drive_create_permission(
    file_id: str,
    permission_body: dict[str, Any],
    send_notification_email: bool = False,
    confirm: bool = False,
) -> str:
    """Create a Drive sharing permission."""

    def _create_permission():
        if not file_id:
            raise ValueError("file_id cannot be empty")
        if not permission_body:
            raise ValueError("permission_body cannot be empty")
        _require_confirm("create a Drive sharing permission", confirm)
        service, cached = client.get_service("drive", "v3")
        request = service.permissions().create(
            fileId=file_id,
            body=permission_body,
            sendNotificationEmail=send_notification_email,
            fields="id,type,role,emailAddress,domain",
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool("drive", "create_permission", _create_permission, allow_retry=False)


@mcp.tool()
async def drive_update_permission(
    file_id: str,
    permission_id: str,
    permission_body: dict[str, Any],
    confirm: bool = False,
) -> str:
    """Patch a Drive sharing permission."""

    def _update_permission():
        if not file_id or not permission_id:
            raise ValueError("file_id and permission_id are required")
        if not permission_body:
            raise ValueError("permission_body cannot be empty")
        _require_confirm("update a Drive sharing permission", confirm)
        service, cached = client.get_service("drive", "v3")
        request = service.permissions().update(
            fileId=file_id,
            permissionId=permission_id,
            body=permission_body,
            fields="id,type,role,emailAddress,domain",
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool("drive", "update_permission", _update_permission, allow_retry=False)


@mcp.tool()
async def drive_delete_permission(file_id: str, permission_id: str, confirm: bool = False) -> str:
    """Delete a Drive sharing permission."""

    def _delete_permission():
        if not file_id or not permission_id:
            raise ValueError("file_id and permission_id are required")
        _require_confirm("delete a Drive sharing permission", confirm)
        service, cached = client.get_service("drive", "v3")
        service.permissions().delete(fileId=file_id, permissionId=permission_id).execute()
        return {"file_id": file_id, "permission_id": permission_id, "deleted": True}, {
            "cached_service": cached
        }

    return await run_tool("drive", "delete_permission", _delete_permission, allow_retry=False)


@mcp.tool()
async def drive_list_comments(
    file_id: str,
    fields: str = "comments(id,content,author,createdTime,modifiedTime,resolved),nextPageToken",
) -> str:
    """List Drive file comments."""

    def _list_comments():
        if not file_id:
            raise ValueError("file_id cannot be empty")
        service, cached = client.get_service("drive", "v3")
        data = service.comments().list(fileId=file_id, fields=fields).execute()
        return _attach_page_meta(data, cached)

    return await run_tool("drive", "list_comments", _list_comments, allow_retry=True)


@mcp.tool()
async def drive_create_comment(file_id: str, content: str, confirm: bool = False) -> str:
    """Create a Drive file comment."""

    def _create_comment():
        if not file_id:
            raise ValueError("file_id cannot be empty")
        if not content:
            raise ValueError("content cannot be empty")
        _ensure_confirmed("create a Drive comment", confirm)
        service, cached = client.get_service("drive", "v3")
        request = service.comments().create(
            fileId=file_id, body={"content": content}, fields="id,content"
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool("drive", "create_comment", _create_comment, allow_retry=False)


@mcp.tool()
async def drive_update_comment(
    file_id: str, comment_id: str, content: str, confirm: bool = False
) -> str:
    """Update a Drive file comment."""

    def _update_comment():
        if not file_id or not comment_id:
            raise ValueError("file_id and comment_id are required")
        if not content:
            raise ValueError("content cannot be empty")
        _ensure_confirmed("update a Drive comment", confirm)
        service, cached = client.get_service("drive", "v3")
        request = service.comments().update(
            fileId=file_id,
            commentId=comment_id,
            body={"content": content},
            fields="id,content",
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool("drive", "update_comment", _update_comment, allow_retry=False)


@mcp.tool()
async def drive_delete_comment(file_id: str, comment_id: str, confirm: bool = False) -> str:
    """Delete a Drive file comment."""

    def _delete_comment():
        if not file_id or not comment_id:
            raise ValueError("file_id and comment_id are required")
        _require_confirm("delete a Drive comment", confirm)
        service, cached = client.get_service("drive", "v3")
        service.comments().delete(fileId=file_id, commentId=comment_id).execute()
        return {"file_id": file_id, "comment_id": comment_id, "deleted": True}, {
            "cached_service": cached
        }

    return await run_tool("drive", "delete_comment", _delete_comment, allow_retry=False)


@mcp.tool()
async def drive_list_revisions(
    file_id: str, fields: str = "revisions(id,mimeType,modifiedTime,keepForever),nextPageToken"
) -> str:
    """List Drive file revisions."""

    def _list_revisions():
        if not file_id:
            raise ValueError("file_id cannot be empty")
        service, cached = client.get_service("drive", "v3")
        data = service.revisions().list(fileId=file_id, fields=fields).execute()
        return _attach_page_meta(data, cached)

    return await run_tool("drive", "list_revisions", _list_revisions, allow_retry=True)


@mcp.tool()
async def drive_list_shared_drives(page_size: int = 100, page_token: str = "") -> str:
    """List shared drives."""

    def _list_shared_drives():
        service, cached = client.get_service("drive", "v3")
        data = (
            service.drives()
            .list(
                pageSize=_clamp_int(page_size, minimum=1, maximum=100),
                pageToken=page_token or None,
            )
            .execute()
        )
        return _attach_page_meta(data, cached)

    return await run_tool("drive", "list_shared_drives", _list_shared_drives, allow_retry=True)


@mcp.tool()
async def drive_copy_file(
    file_id: str,
    name: str = "",
    parent_id: str = "",
    allow_any_parent: bool = False,
) -> str:
    """Copy a Drive file."""

    def _copy_file():
        if not file_id:
            raise ValueError("file_id cannot be empty")
        service, cached = client.get_service("drive", "v3")
        body: dict[str, Any] = {}
        if name:
            body["name"] = name
        effective_parent_id = _enforce_drive_allowlist(parent_id, allow_any_parent)
        if effective_parent_id:
            body["parents"] = [effective_parent_id]
        request = service.files().copy(fileId=file_id, body=body, fields=DEFAULT_DRIVE_GET_FIELDS)
        return request.execute(), {"cached_service": cached}

    return await run_tool("drive", "copy_file", _copy_file, allow_retry=False)


@mcp.tool()
async def drive_update_file_metadata(
    file_id: str, metadata: dict[str, Any], confirm: bool = False
) -> str:
    """Patch Drive file metadata."""

    def _update_file_metadata():
        if not file_id:
            raise ValueError("file_id cannot be empty")
        if not metadata:
            raise ValueError("metadata cannot be empty")
        _ensure_confirmed("update Drive file metadata", confirm)
        service, cached = client.get_service("drive", "v3")
        request = service.files().update(
            fileId=file_id, body=metadata, fields=DEFAULT_DRIVE_GET_FIELDS
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool("drive", "update_file_metadata", _update_file_metadata, allow_retry=False)


@mcp.tool()
async def docs_create_document(title: str) -> str:
    """Create a Google Doc."""

    def _create_doc():
        if not title:
            raise ValueError("title cannot be empty")
        service, cached = client.get_service("docs", "v1")
        request = service.documents().create(
            body={"title": title},
            fields="documentId,title",
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool("docs", "create_document", _create_doc, allow_retry=False)


@mcp.tool()
async def docs_get_document(document_id: str, fields: str = "") -> str:
    """Fetch a Google Doc document."""

    def _get_doc():
        if not document_id:
            raise ValueError("document_id cannot be empty")
        service, cached = client.get_service("docs", "v1")
        effective_fields = fields or DEFAULT_DOCS_FIELDS
        request = service.documents().get(documentId=document_id, fields=effective_fields)
        return request.execute(), {"cached_service": cached}

    return await run_tool(
        "docs",
        "get_document",
        _get_doc,
        allow_retry=True,
        suggested_fields=DEFAULT_DOCS_FIELDS,
    )


@mcp.tool()
async def docs_insert_text(document_id: str, text: str, index: int = 1) -> str:
    """Insert text into a Google Doc at the given index."""

    def _insert():
        if not document_id:
            raise ValueError("document_id cannot be empty")
        if text is None:
            raise ValueError("text cannot be empty")
        service, cached = client.get_service("docs", "v1")
        body = {"requests": [{"insertText": {"location": {"index": index}, "text": text}}]}
        request = service.documents().batchUpdate(documentId=document_id, body=body)
        return request.execute(), {"cached_service": cached}

    return await run_tool("docs", "insert_text", _insert, allow_retry=False)


@mcp.tool()
async def docs_replace_text(
    document_id: str,
    contains_text: str,
    replace_text: str,
    match_case: bool = False,
    confirm: bool = False,
) -> str:
    """Replace text in a Google Doc."""

    def _replace():
        _require_confirm("replace text in a Google Doc", confirm)
        if not document_id:
            raise ValueError("document_id cannot be empty")
        if not contains_text:
            raise ValueError("contains_text cannot be empty")
        service, cached = client.get_service("docs", "v1")
        body = {
            "requests": [
                {
                    "replaceAllText": {
                        "containsText": {
                            "text": contains_text,
                            "matchCase": match_case,
                        },
                        "replaceText": replace_text,
                    }
                }
            ]
        }
        request = service.documents().batchUpdate(documentId=document_id, body=body)
        return request.execute(), {"cached_service": cached}

    return await run_tool("docs", "replace_text", _replace, allow_retry=False)


@mcp.tool()
async def docs_batch_update(
    document_id: str,
    requests: list[dict[str, Any]],
    confirm: bool = False,
) -> str:
    """Run a controlled Google Docs batchUpdate request."""

    def _batch_update():
        if not document_id:
            raise ValueError("document_id cannot be empty")
        if not requests:
            raise ValueError("requests cannot be empty")
        _ensure_confirmed("run Docs batchUpdate", confirm)
        service, cached = client.get_service("docs", "v1")
        request = service.documents().batchUpdate(
            documentId=document_id,
            body={"requests": requests},
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool("docs", "batch_update", _batch_update, allow_retry=False)


@mcp.tool()
async def sheets_create_spreadsheet(title: str) -> str:
    """Create a Google Sheet."""

    def _create_sheet():
        if not title:
            raise ValueError("title cannot be empty")
        service, cached = client.get_service("sheets", "v4")
        request = service.spreadsheets().create(
            body={"properties": {"title": title}},
            fields=(
                "spreadsheetId,spreadsheetUrl,properties/title,"
                "sheets/properties(sheetId,title,index,sheetType)"
            ),
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool("sheets", "create_spreadsheet", _create_sheet, allow_retry=False)


@mcp.tool()
async def sheets_get_spreadsheet(spreadsheet_id: str, fields: str = "") -> str:
    """Fetch a Google Sheet spreadsheet."""

    def _get_sheet():
        if not spreadsheet_id:
            raise ValueError("spreadsheet_id cannot be empty")
        service, cached = client.get_service("sheets", "v4")
        effective_fields = fields or DEFAULT_SHEETS_FIELDS
        request = service.spreadsheets().get(spreadsheetId=spreadsheet_id, fields=effective_fields)
        return request.execute(), {"cached_service": cached}

    return await run_tool(
        "sheets",
        "get_spreadsheet",
        _get_sheet,
        allow_retry=True,
        suggested_fields=DEFAULT_SHEETS_FIELDS,
    )


@mcp.tool()
async def sheets_get_values(spreadsheet_id: str, range_a1: str) -> str:
    """Read values from a Google Sheet range."""

    def _get_values():
        if not spreadsheet_id:
            raise ValueError("spreadsheet_id cannot be empty")
        if not range_a1:
            raise ValueError("range_a1 cannot be empty")
        service, cached = client.get_service("sheets", "v4")
        request = (
            service.spreadsheets()
            .values()
            .get(
                spreadsheetId=spreadsheet_id,
                range=range_a1,
            )
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool(
        "sheets",
        "get_values",
        _get_values,
        allow_retry=True,
        suggested_fields="sheets.values.get(range=Sheet1!A1:C20)",
    )


@mcp.tool()
async def sheets_batch_get_values(
    spreadsheet_id: str,
    ranges: list[str],
    value_render_option: str = "",
    date_time_render_option: str = "",
    major_dimension: str = "",
) -> str:
    """Read values from multiple ranges in a Google Sheet."""

    def _batch_get_values():
        if not spreadsheet_id:
            raise ValueError("spreadsheet_id cannot be empty")
        if not ranges:
            raise ValueError("ranges cannot be empty")
        service, cached = client.get_service("sheets", "v4")
        request = (
            service.spreadsheets()
            .values()
            .batchGet(
                spreadsheetId=spreadsheet_id,
                ranges=ranges,
                valueRenderOption=value_render_option or None,
                dateTimeRenderOption=date_time_render_option or None,
                majorDimension=major_dimension or None,
            )
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool(
        "sheets",
        "batch_get_values",
        _batch_get_values,
        allow_retry=True,
        suggested_fields="sheets.values.batchGet(ranges=[Sheet1!A1:C20])",
    )


@mcp.tool()
async def sheets_update_values(
    spreadsheet_id: str,
    range_a1: str,
    values: Values,
    value_input_option: str = "RAW",
    confirm: bool = False,
) -> str:
    """Write values to a Google Sheet range."""

    def _update_values():
        _require_confirm("update Google Sheet values", confirm)
        if not spreadsheet_id:
            raise ValueError("spreadsheet_id cannot be empty")
        if not range_a1:
            raise ValueError("range_a1 cannot be empty")
        if values is None:
            raise ValueError("values cannot be empty")
        service, cached = client.get_service("sheets", "v4")
        body = {"values": values}
        request = (
            service.spreadsheets()
            .values()
            .update(
                spreadsheetId=spreadsheet_id,
                range=range_a1,
                valueInputOption=value_input_option,
                body=body,
            )
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool("sheets", "update_values", _update_values, allow_retry=False)


@mcp.tool()
async def sheets_append_values(
    spreadsheet_id: str,
    range_a1: str,
    values: Values,
    value_input_option: str = "RAW",
    insert_data_option: str = "INSERT_ROWS",
    confirm: bool = False,
) -> str:
    """Append rows to a Google Sheet range."""

    def _append_values():
        _require_confirm("append Google Sheet values", confirm)
        if not spreadsheet_id or not range_a1:
            raise ValueError("spreadsheet_id and range_a1 are required")
        if values is None:
            raise ValueError("values cannot be empty")
        service, cached = client.get_service("sheets", "v4")
        request = (
            service.spreadsheets()
            .values()
            .append(
                spreadsheetId=spreadsheet_id,
                range=range_a1,
                valueInputOption=value_input_option,
                insertDataOption=insert_data_option,
                body={"values": values},
            )
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool("sheets", "append_values", _append_values, allow_retry=False)


@mcp.tool()
async def sheets_clear_values(
    spreadsheet_id: str,
    range_a1: str,
    confirm: bool = False,
) -> str:
    """Clear values from a Google Sheet range."""

    def _clear_values():
        if not spreadsheet_id or not range_a1:
            raise ValueError("spreadsheet_id and range_a1 are required")
        _require_confirm("clear Google Sheets values", confirm)
        service, cached = client.get_service("sheets", "v4")
        request = (
            service.spreadsheets()
            .values()
            .clear(
                spreadsheetId=spreadsheet_id,
                range=range_a1,
                body={},
            )
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool("sheets", "clear_values", _clear_values, allow_retry=False)


@mcp.tool()
async def sheets_batch_update_values(
    spreadsheet_id: str,
    data: list[dict[str, Any]],
    value_input_option: str = "RAW",
    confirm: bool = False,
) -> str:
    """Write multiple Google Sheets ranges in one values batchUpdate."""

    def _batch_update_values():
        if not spreadsheet_id:
            raise ValueError("spreadsheet_id cannot be empty")
        if not data:
            raise ValueError("data cannot be empty")
        _ensure_confirmed("batch update Google Sheets values", confirm)
        service, cached = client.get_service("sheets", "v4")
        request = (
            service.spreadsheets()
            .values()
            .batchUpdate(
                spreadsheetId=spreadsheet_id,
                body={"valueInputOption": value_input_option, "data": data},
            )
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool("sheets", "batch_update_values", _batch_update_values, allow_retry=False)


@mcp.tool()
async def sheets_batch_clear_values(
    spreadsheet_id: str,
    ranges: list[str],
    confirm: bool = False,
) -> str:
    """Clear multiple Google Sheets ranges."""

    def _batch_clear_values():
        if not spreadsheet_id:
            raise ValueError("spreadsheet_id cannot be empty")
        if not ranges:
            raise ValueError("ranges cannot be empty")
        _require_confirm("batch clear Google Sheets values", confirm)
        service, cached = client.get_service("sheets", "v4")
        request = (
            service.spreadsheets()
            .values()
            .batchClear(
                spreadsheetId=spreadsheet_id,
                body={"ranges": ranges},
            )
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool("sheets", "batch_clear_values", _batch_clear_values, allow_retry=False)


@mcp.tool()
async def sheets_batch_update(
    spreadsheet_id: str,
    requests: list[dict[str, Any]],
    confirm: bool = False,
) -> str:
    """Run a controlled Google Sheets spreadsheet batchUpdate."""

    def _batch_update():
        if not spreadsheet_id:
            raise ValueError("spreadsheet_id cannot be empty")
        if not requests:
            raise ValueError("requests cannot be empty")
        _ensure_confirmed("run Sheets batchUpdate", confirm)
        service, cached = client.get_service("sheets", "v4")
        request = service.spreadsheets().batchUpdate(
            spreadsheetId=spreadsheet_id,
            body={"requests": requests},
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool("sheets", "batch_update", _batch_update, allow_retry=False)


@mcp.tool()
async def sheets_get_by_data_filter(spreadsheet_id: str, data_filters: list[dict[str, Any]]) -> str:
    """Fetch spreadsheet data by Google Sheets data filters."""

    def _get_by_data_filter():
        if not spreadsheet_id:
            raise ValueError("spreadsheet_id cannot be empty")
        if not data_filters:
            raise ValueError("data_filters cannot be empty")
        service, cached = client.get_service("sheets", "v4")
        request = service.spreadsheets().getByDataFilter(
            spreadsheetId=spreadsheet_id,
            body={"dataFilters": data_filters},
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool("sheets", "get_by_data_filter", _get_by_data_filter, allow_retry=True)


@mcp.tool()
async def slides_create_presentation(title: str) -> str:
    """Create a Google Slides presentation."""

    def _create_presentation():
        if not title:
            raise ValueError("title cannot be empty")
        service, cached = client.get_service("slides", "v1")
        request = service.presentations().create(
            body={"title": title},
            fields="presentationId,title,slides/objectId,pageSize",
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool("slides", "create_presentation", _create_presentation, allow_retry=False)


@mcp.tool()
async def slides_get_presentation(presentation_id: str, fields: str = "") -> str:
    """Fetch a Google Slides presentation."""

    def _get_presentation():
        if not presentation_id:
            raise ValueError("presentation_id cannot be empty")
        service, cached = client.get_service("slides", "v1")
        effective_fields = fields or DEFAULT_SLIDES_FIELDS
        request = service.presentations().get(
            presentationId=presentation_id, fields=effective_fields
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool(
        "slides",
        "get_presentation",
        _get_presentation,
        allow_retry=True,
        suggested_fields=DEFAULT_SLIDES_FIELDS,
    )


@mcp.tool()
async def slides_replace_text(
    presentation_id: str,
    contains_text: str,
    replace_text: str,
    match_case: bool = False,
    confirm: bool = False,
) -> str:
    """Replace text across a Slides presentation."""

    def _replace():
        _require_confirm("replace text in a Google Slides presentation", confirm)
        if not presentation_id:
            raise ValueError("presentation_id cannot be empty")
        if not contains_text:
            raise ValueError("contains_text cannot be empty")
        service, cached = client.get_service("slides", "v1")
        body = {
            "requests": [
                {
                    "replaceAllText": {
                        "containsText": {
                            "text": contains_text,
                            "matchCase": match_case,
                        },
                        "replaceText": replace_text,
                    }
                }
            ]
        }
        request = service.presentations().batchUpdate(
            presentationId=presentation_id,
            body=body,
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool("slides", "replace_text", _replace, allow_retry=False)


@mcp.tool()
async def slides_batch_update(
    presentation_id: str,
    requests: list[dict[str, Any]],
    confirm: bool = False,
) -> str:
    """Run a controlled Google Slides batchUpdate request."""

    def _batch_update():
        if not presentation_id:
            raise ValueError("presentation_id cannot be empty")
        if not requests:
            raise ValueError("requests cannot be empty")
        _ensure_confirmed("run Slides batchUpdate", confirm)
        service, cached = client.get_service("slides", "v1")
        request = service.presentations().batchUpdate(
            presentationId=presentation_id,
            body={"requests": requests},
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool("slides", "batch_update", _batch_update, allow_retry=False)


@mcp.tool()
async def slides_get_page(presentation_id: str, page_object_id: str) -> str:
    """Get one Google Slides page."""

    def _get_page():
        if not presentation_id or not page_object_id:
            raise ValueError("presentation_id and page_object_id are required")
        service, cached = client.get_service("slides", "v1")
        request = (
            service.presentations()
            .pages()
            .get(
                presentationId=presentation_id,
                pageObjectId=page_object_id,
            )
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool("slides", "get_page", _get_page, allow_retry=True)


@mcp.tool()
async def slides_get_page_thumbnail(
    presentation_id: str,
    page_object_id: str,
    thumbnail_size: str = "MEDIUM",
    mime_type: str = "PNG",
) -> str:
    """Get a thumbnail URL for a Google Slides page."""

    def _get_page_thumbnail():
        if not presentation_id or not page_object_id:
            raise ValueError("presentation_id and page_object_id are required")
        service, cached = client.get_service("slides", "v1")
        request = (
            service.presentations()
            .pages()
            .getThumbnail(
                presentationId=presentation_id,
                pageObjectId=page_object_id,
                thumbnailProperties_thumbnailSize=thumbnail_size,
                thumbnailProperties_mimeType=mime_type,
            )
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool("slides", "get_page_thumbnail", _get_page_thumbnail, allow_retry=True)


@mcp.tool()
async def gmail_list_labels(
    fields: str | dict | None = "",
    minimal: bool = True,
    include_visibility: bool = False,
) -> str:
    """List Gmail labels for the authenticated user."""

    def _list_labels():
        service, cached = client.get_service("gmail", "v1")
        warnings: list[str] = []
        if fields is not None and not isinstance(fields, str):
            if MCP_STRICT_PARAMS:
                raise ValueError("fields must be a string.")
            warnings.append("fields must be a string; ignored")
            field_text = ""
        else:
            field_text = fields.strip() if isinstance(fields, str) else ""
        if field_text:
            effective_fields = field_text
        elif minimal:
            if include_visibility:
                effective_fields = "labels(id,name,labelListVisibility,messageListVisibility)"
            else:
                effective_fields = "labels(id,name)"
        else:
            effective_fields = ""
        request = (
            service.users()
            .labels()
            .list(
                userId="me",
                fields=effective_fields or None,
            )
        )
        data = request.execute()
        if minimal and not field_text:
            labels = [
                {
                    "id": label.get("id"),
                    "name": label.get("name"),
                    **(
                        {
                            "labelListVisibility": label.get("labelListVisibility"),
                            "messageListVisibility": label.get("messageListVisibility"),
                        }
                        if include_visibility
                        else {}
                    ),
                }
                for label in data.get("labels", []) or []
            ]
            meta = {"cached_service": cached}
            if warnings:
                meta["warnings"] = warnings
            return {"labels": labels}, meta
        meta = {"cached_service": cached}
        if warnings:
            meta["warnings"] = warnings
        return data, meta

    return await run_tool("gmail", "list_labels", _list_labels, allow_retry=True)


@mcp.tool()
async def gmail_create_label(
    name: str,
    label_list_visibility: str = "labelShow",
    message_list_visibility: str = "show",
) -> str:
    """Create a Gmail label."""

    def _create_label():
        if not name:
            raise ValueError("name cannot be empty")
        service, cached = client.get_service("gmail", "v1")
        body = {
            "name": name,
            "labelListVisibility": label_list_visibility,
            "messageListVisibility": message_list_visibility,
        }
        request = service.users().labels().create(userId="me", body=body)
        return request.execute(), {"cached_service": cached}

    return await run_tool("gmail", "create_label", _create_label, allow_retry=False)


@mcp.tool()
async def gmail_delete_label(label_id: str, confirm: bool = False) -> str:
    """Delete a Gmail label."""

    def _delete_label():
        if not label_id:
            raise ValueError("label_id cannot be empty")
        _ensure_confirmed("delete a Gmail label", confirm)
        service, cached = client.get_service("gmail", "v1")
        request = service.users().labels().delete(userId="me", id=label_id)
        return request.execute(), {"cached_service": cached}

    return await run_tool("gmail", "delete_label", _delete_label, allow_retry=False)


@mcp.tool()
async def gmail_list_messages(
    query: str = "",
    label_ids: list[str] | None = None,
    max_results: int = 100,
    include_spam_trash: bool = False,
    page_token: str = "",
) -> str:
    """List Gmail messages matching a query or labels."""

    def _list_messages():
        service, cached = client.get_service("gmail", "v1")
        request = (
            service.users()
            .messages()
            .list(
                userId="me",
                q=query or None,
                labelIds=label_ids or None,
                maxResults=max_results,
                includeSpamTrash=include_spam_trash,
                pageToken=page_token or None,
            )
        )
        data = request.execute()
        return _attach_page_meta(data, cached)

    return await run_tool("gmail", "list_messages", _list_messages, allow_retry=True)


@mcp.tool()
async def gmail_search_messages(
    query: str,
    label_ids: list[str] | None = None,
    max_results: int = 100,
    include_spam_trash: bool = False,
    page_token: str = "",
) -> str:
    """Search Gmail messages with a query string."""

    def _search_messages():
        if not query:
            raise ValueError("query cannot be empty")
        service, cached = client.get_service("gmail", "v1")
        request = (
            service.users()
            .messages()
            .list(
                userId="me",
                q=query,
                labelIds=label_ids or None,
                maxResults=max_results,
                includeSpamTrash=include_spam_trash,
                pageToken=page_token or None,
            )
        )
        data = request.execute()
        return _attach_page_meta(data, cached)

    return await run_tool("gmail", "search_messages", _search_messages, allow_retry=True)


@mcp.tool()
async def gmail_get_message(
    message_id: str,
    format: str = "metadata",
    metadata_headers: list[str] | None = None,
    max_body_chars: int = DEFAULT_GMAIL_BODY_MAX_CHARS,
) -> str:
    """Get a Gmail message by ID."""

    def _get_message():
        if not message_id:
            raise ValueError("message_id cannot be empty")
        service, cached = client.get_service("gmail", "v1")
        body_limit = _gmail_body_limit(max_body_chars)
        effective_headers = metadata_headers or list(DEFAULT_GMAIL_METADATA_HEADERS)
        request = (
            service.users()
            .messages()
            .get(
                userId="me",
                id=message_id,
                format=format,
                metadataHeaders=effective_headers if format == "metadata" else None,
            )
        )
        data = request.execute()
        if format == "full":
            data = _project_gmail_full_message(data, body_limit)
        return data, {"cached_service": cached}

    return await run_tool(
        "gmail",
        "get_message",
        _get_message,
        allow_retry=True,
        suggested_fields="format=metadata, metadata_headers=From,To,Subject,Date",
    )


@mcp.tool()
async def gmail_get_message_headers(message_id: str, headers: list[str] | None = None) -> str:
    """Fetch Gmail message headers only."""

    def _get_headers():
        if not message_id:
            raise ValueError("message_id cannot be empty")
        service, cached = client.get_service("gmail", "v1")
        effective_headers = headers or list(DEFAULT_GMAIL_METADATA_HEADERS)
        request = (
            service.users()
            .messages()
            .get(
                userId="me",
                id=message_id,
                format="metadata",
                metadataHeaders=effective_headers,
            )
        )
        data = request.execute()
        header_list = data.get("payload", {}).get("headers", []) or []
        header_map = {
            entry.get("name"): entry.get("value") for entry in header_list if entry.get("name")
        }
        return (
            {
                "id": data.get("id"),
                "threadId": data.get("threadId"),
                "labelIds": data.get("labelIds", []),
                "snippet": data.get("snippet", ""),
                "headers": header_map,
            },
            {"cached_service": cached},
        )

    return await run_tool("gmail", "get_message_headers", _get_headers, allow_retry=True)


@mcp.tool()
async def gmail_get_message_body(
    message_id: str,
    prefer_html: bool = False,
    max_body_chars: int = DEFAULT_GMAIL_BODY_MAX_CHARS,
) -> str:
    """Extract text/plain or text/html content from a Gmail message."""

    def _get_body():
        if not message_id:
            raise ValueError("message_id cannot be empty")
        body_limit = _gmail_body_limit(max_body_chars)
        service, cached = client.get_service("gmail", "v1")
        request = (
            service.users()
            .messages()
            .get(
                userId="me",
                id=message_id,
                format="full",
            )
        )
        data = request.execute()
        projected = _project_gmail_full_message(data, body_limit)
        text_plain = projected["text_plain"]
        text_html = projected["text_html"]
        selected = text_html if prefer_html and text_html else text_plain
        if not selected:
            selected = text_html
        return (
            {
                "id": data.get("id"),
                "threadId": data.get("threadId"),
                "snippet": data.get("snippet", ""),
                "text_plain": text_plain,
                "text_html": text_html,
                "body": selected,
                "body_truncated": projected["body_truncated"],
                "body_original_chars": projected["body_original_chars"],
                "max_body_chars": body_limit,
                "attachments": projected["attachments"],
                "attachments_truncated": projected["attachments_truncated"],
            },
            {"cached_service": cached},
        )

    return await run_tool("gmail", "get_message_body", _get_body, allow_retry=True)


def _gmail_one_click_unsubscribe_operation(
    message_id: str,
    expected_mailbox: str,
    *,
    execute: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not message_id:
        raise ValueError("message_id cannot be empty")
    selected_mailbox = expected_mailbox.strip().lower()
    if (
        not selected_mailbox
        or parseaddr(selected_mailbox)[1].lower() != selected_mailbox
        or selected_mailbox.count("@") != 1
        or any(not part for part in selected_mailbox.split("@"))
    ):
        raise ValueError("expected_mailbox must be one valid email address")
    service, cached = client.get_service("gmail", "v1")
    profile = service.users().getProfile(userId="me").execute()
    mailbox = str(profile.get("emailAddress", "")).strip().lower()
    if not mailbox or not hmac.compare_digest(mailbox, selected_mailbox):
        raise ValueError("Selected mailbox does not match the authenticated Gmail profile.")
    data = (
        service.users()
        .messages()
        .get(
            userId="me",
            id=message_id,
            format="raw",
            fields="id,threadId,sizeEstimate,raw",
        )
        .execute()
    )
    encoded = data.get("raw", "")
    if (
        not isinstance(encoded, str)
        or len(encoded) > (4 * MAX_GMAIL_UNSUBSCRIBE_RAW_BYTES // 3) + 16
        or int(data.get("sizeEstimate") or 0) > MAX_GMAIL_UNSUBSCRIBE_RAW_BYTES
    ):
        raise ValueError("Message is too large for safe one-click unsubscribe verification.")
    try:
        raw_message = base64.b64decode(
            encoded.replace("-", "+").replace("_", "/") + "=" * (-len(encoded) % 4),
            validate=True,
        )
    except (ValueError, binascii.Error) as exc:
        raise ValueError("Gmail returned invalid raw message data.") from exc
    if not raw_message or len(raw_message) > MAX_GMAIL_UNSUBSCRIBE_RAW_BYTES:
        raise ValueError("Message is too large for safe one-click unsubscribe verification.")
    headers = _gmail_verified_one_click_headers(raw_message)
    unsubscribe_url, address = _gmail_one_click_unsubscribe_url(headers, resolve_host=True)
    sender = _gmail_sender_key(headers)
    if not sender["sender_email"] or sender["sender_email"].count("@") != 1:
        raise ValueError("Message From header does not identify a valid sender.")
    preview = {
        "mailbox": mailbox,
        "message_id": data.get("id") or message_id,
        "thread_id": data.get("threadId"),
        "sender_name": sender["sender_name"],
        "sender_email": sender["sender_email"],
        "list_id": sender["list_id"] or sender["domain"],
        "one_click_eligible": True,
        "unsubscribe_url_redacted": True,
    }
    if not execute:
        return {
            **preview,
            "executed": False,
            "confirmation_required": True,
            "message": "Preview only. Explicit confirmation is required to send the unsubscribe request.",
        }, {"cached_service": cached}
    if address is None:
        raise ValueError("One-click unsubscribe destination was not verified.")
    try:
        status = _gmail_unsubscribe_http_post(unsubscribe_url, address)
    except Exception as exc:
        raise GoogleProviderError(
            "One-click unsubscribe provider request failed without exposing its URL.",
            error_type="upstream_error",
            action="Retry later from the same selected mailbox message.",
        ) from exc
    if status < 200 or status >= 300:
        raise GoogleProviderError(
            "One-click unsubscribe provider rejected the request.",
            error_type="api_error",
            status=status,
            action="Review the selected message or unsubscribe through the sender's trusted site.",
        )
    return {
        **preview,
        "executed": True,
        "request_accepted": True,
        "provider_status": status,
        "mail_stopped_guaranteed": False,
        "message": "The provider accepted the one-click request; this does not guarantee future mail has stopped.",
    }, {"cached_service": cached}


@mcp.tool()
async def gmail_preview_one_click_unsubscribe(
    message_id: str,
    expected_mailbox: str,
) -> str:
    """Preview safe RFC 8058 Gmail one-click unsubscribe eligibility."""

    return await run_tool(
        "gmail",
        "preview_one_click_unsubscribe",
        lambda: _gmail_one_click_unsubscribe_operation(message_id, expected_mailbox, execute=False),
        allow_retry=False,
    )


@mcp.tool()
async def gmail_one_click_unsubscribe(
    message_id: str,
    expected_mailbox: str,
    confirm: bool = False,
) -> str:
    """Execute a safe RFC 8058 Gmail one-click unsubscribe request."""

    def _unsubscribe():
        _ensure_confirmed("send a Gmail one-click unsubscribe request", confirm)
        return _gmail_one_click_unsubscribe_operation(message_id, expected_mailbox, execute=True)

    return await run_tool("gmail", "one_click_unsubscribe", _unsubscribe, allow_retry=False)


@mcp.tool()
async def gmail_batch_get_metadata(
    message_ids: list[str],
    metadata_headers: list[str] | None = None,
) -> str:
    """Fetch Gmail message metadata for multiple message IDs."""

    def _batch_get():
        if not message_ids:
            raise ValueError("message_ids cannot be empty")
        _validate_fanout_items(
            message_ids,
            "message_ids",
            items_per_provider_call=GMAIL_METADATA_BATCH_SIZE,
        )
        service, cached = client.get_service("gmail", "v1")
        effective_headers = metadata_headers or list(DEFAULT_GMAIL_METADATA_HEADERS)
        results = _gmail_get_metadata_batch(
            service,
            message_ids,
            effective_headers,
            max_messages=len(message_ids),
            preserve_raw_response=True,
        )
        return {"messages": results}, {"cached_service": cached}

    return await run_tool("gmail", "batch_get_metadata", _batch_get, allow_retry=True)


@mcp.tool()
async def gmail_list_threads(
    query: str = "",
    label_ids: list[str] | None = None,
    max_results: int = 50,
    page_token: str = "",
) -> str:
    """List Gmail threads."""

    def _list_threads():
        service, cached = client.get_service("gmail", "v1")
        request = (
            service.users()
            .threads()
            .list(
                userId="me",
                q=query or None,
                labelIds=label_ids or None,
                maxResults=max_results,
                pageToken=page_token or None,
            )
        )
        data = request.execute()
        return _attach_page_meta(data, cached)

    return await run_tool("gmail", "list_threads", _list_threads, allow_retry=True)


@mcp.tool()
async def gmail_get_thread(
    thread_id: str,
    format: str = "metadata",
    metadata_headers: list[str] | None = None,
) -> str:
    """Get a Gmail thread by ID."""

    def _get_thread():
        if not thread_id:
            raise ValueError("thread_id cannot be empty")
        service, cached = client.get_service("gmail", "v1")
        effective_headers = metadata_headers or list(DEFAULT_GMAIL_METADATA_HEADERS)
        request = (
            service.users()
            .threads()
            .get(
                userId="me",
                id=thread_id,
                format=format,
                metadataHeaders=effective_headers if format == "metadata" else None,
            )
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool(
        "gmail",
        "get_thread",
        _get_thread,
        allow_retry=True,
        suggested_fields="format=metadata, metadata_headers=From,To,Subject,Date",
    )


@mcp.tool()
async def gmail_signature_preflight(
    from_alias: str = "",
    raw_base64: str = "",
    draft_id: str = "",
) -> str:
    """Return safe fingerprints that bind Gmail signature state to Portal preview."""

    def _preflight():
        if raw_base64 and draft_id:
            raise ValueError("Provide raw_base64 or draft_id, not both.")
        service, cached = client.get_service("gmail", "v1")
        effective_raw = raw_base64
        if draft_id:
            draft = service.users().drafts().get(userId="me", id=draft_id, format="raw").execute()
            effective_raw = str(draft.get("message", {}).get("raw", ""))
            if not effective_raw:
                raise ValueError("Gmail draft did not include a raw MIME message.")

        effective_alias = from_alias
        parsed_message: EmailMessage | None = None
        if effective_raw:
            parsed_message = _decode_email_message(effective_raw)
            effective_alias = str(parsed_message.get("From", ""))

        signature = _resolve_gmail_send_as_signature(service, effective_alias)
        if parsed_message is not None and not _gmail_message_contains_signature(
            parsed_message,
            signature,
        ):
            raise ValueError("The Gmail message is missing the configured send-as signature.")
        return {
            "signature_alias": signature.alias,
            "signature_fingerprint": signature.fingerprint,
            "message_fingerprint": (
                _gmail_raw_message_fingerprint(effective_raw) if effective_raw else ""
            ),
        }, {
            "cached_service": cached,
            "signature_present": True,
        }

    return await run_tool(
        "gmail",
        "signature_preflight",
        _preflight,
        allow_retry=True,
    )


@mcp.tool()
async def gmail_send_message(
    to: str,
    subject: str,
    body: str,
    cc: str = "",
    bcc: str = "",
    reply_to: str = "",
    from_alias: str = "",
    thread_id: str = "",
    is_html: bool = False,
    confirm: bool = False,
    expected_signature_fingerprint: str = "",
) -> str:
    """Send a Gmail message with basic headers."""

    def _send():
        _require_confirm("send a Gmail message", confirm)
        if not to:
            raise ValueError("to cannot be empty")
        if not subject:
            raise ValueError("subject cannot be empty")
        if body is None:
            raise ValueError("body cannot be empty")
        service, cached = client.get_service("gmail", "v1")
        signature = _resolve_gmail_send_as_signature(service, from_alias)
        _verify_gmail_signature_fingerprint(
            signature,
            expected_signature_fingerprint,
        )
        message = build_email_message(
            to=to,
            subject=subject,
            body=body,
            cc=cc,
            bcc=bcc,
            reply_to=reply_to,
            from_alias=from_alias,
            is_html=is_html,
            signature=signature,
        )
        raw = encode_email_message(message)
        payload: dict[str, Any] = {"raw": raw}
        if thread_id:
            payload["threadId"] = thread_id
        request = service.users().messages().send(userId="me", body=payload)
        return request.execute(), {
            "cached_service": cached,
            "signature_present": bool(signature.html),
            "signature_alias": signature.alias,
            "signature_fingerprint": signature.fingerprint,
        }

    return await run_tool("gmail", "send_message", _send, allow_retry=False)


@mcp.tool()
async def gmail_send_raw_message(
    raw_base64: str,
    thread_id: str = "",
    confirm: bool = False,
    expected_signature_fingerprint: str = "",
) -> str:
    """Send a Gmail message using a base64url-encoded raw MIME message."""

    def _send_raw():
        _require_confirm("send a raw Gmail message", confirm)
        if not raw_base64:
            raise ValueError("raw_base64 cannot be empty")
        service, cached = client.get_service("gmail", "v1")
        parsed_message = _decode_email_message(raw_base64)
        signature = _resolve_gmail_send_as_signature(
            service,
            str(parsed_message.get("From", "")),
        )
        _verify_gmail_signature_fingerprint(
            signature,
            expected_signature_fingerprint,
        )
        if not _gmail_message_contains_signature(parsed_message, signature):
            raise ValueError(
                "Raw Gmail message is missing the configured send-as signature. "
                "Use gmail_send_message or include the current signature before sending."
            )
        payload: dict[str, Any] = {"raw": raw_base64}
        if thread_id:
            payload["threadId"] = thread_id
        request = service.users().messages().send(userId="me", body=payload)
        return request.execute(), {
            "cached_service": cached,
            "signature_verified": bool(signature.html),
            "signature_alias": signature.alias,
            "signature_fingerprint": signature.fingerprint,
        }

    return await run_tool("gmail", "send_raw_message", _send_raw, allow_retry=False)


@mcp.tool()
async def gmail_create_draft(
    to: str,
    subject: str,
    body: str,
    cc: str = "",
    bcc: str = "",
    reply_to: str = "",
    from_alias: str = "",
    is_html: bool = False,
    expected_signature_fingerprint: str = "",
) -> str:
    """Create a Gmail draft."""

    def _create_draft():
        if not to:
            raise ValueError("to cannot be empty")
        if not subject:
            raise ValueError("subject cannot be empty")
        if body is None:
            raise ValueError("body cannot be empty")
        service, cached = client.get_service("gmail", "v1")
        signature = _resolve_gmail_send_as_signature(service, from_alias)
        _verify_gmail_signature_fingerprint(
            signature,
            expected_signature_fingerprint,
        )
        message = build_email_message(
            to=to,
            subject=subject,
            body=body,
            cc=cc,
            bcc=bcc,
            reply_to=reply_to,
            from_alias=from_alias,
            is_html=is_html,
            signature=signature,
        )
        raw = encode_email_message(message)
        request = (
            service.users()
            .drafts()
            .create(
                userId="me",
                body={"message": {"raw": raw}},
            )
        )
        return request.execute(), {
            "cached_service": cached,
            "signature_present": bool(signature.html),
            "signature_alias": signature.alias,
            "signature_fingerprint": signature.fingerprint,
        }

    return await run_tool("gmail", "create_draft", _create_draft, allow_retry=False)


@mcp.tool()
async def gmail_send_draft(
    draft_id: str,
    confirm: bool = False,
    expected_signature_fingerprint: str = "",
    expected_message_fingerprint: str = "",
) -> str:
    """Send an existing Gmail draft."""

    def _send_draft():
        _require_confirm("send a Gmail draft", confirm)
        if not draft_id:
            raise ValueError("draft_id cannot be empty")
        service, cached = client.get_service("gmail", "v1")
        draft = service.users().drafts().get(userId="me", id=draft_id, format="raw").execute()
        raw_message = str(draft.get("message", {}).get("raw", ""))
        if not raw_message:
            raise ValueError("Gmail draft did not include a raw MIME message.")
        _verify_gmail_message_fingerprint(
            raw_message,
            expected_message_fingerprint,
        )
        parsed_message = _decode_email_message(raw_message)
        signature = _resolve_gmail_send_as_signature(
            service,
            str(parsed_message.get("From", "")),
        )
        _verify_gmail_signature_fingerprint(
            signature,
            expected_signature_fingerprint,
        )
        if not _gmail_message_contains_signature(parsed_message, signature):
            raise ValueError(
                "Gmail draft is missing the configured send-as signature. "
                "Update the draft with gmail_update_draft before sending."
            )
        request = (
            service.users()
            .drafts()
            .send(
                userId="me",
                body={"id": draft_id, "message": {"raw": raw_message}},
            )
        )
        return request.execute(), {
            "cached_service": cached,
            "signature_verified": bool(signature.html),
            "signature_alias": signature.alias,
            "signature_fingerprint": signature.fingerprint,
        }

    return await run_tool("gmail", "send_draft", _send_draft, allow_retry=False)


@mcp.tool()
async def gmail_modify_message_labels(
    message_id: str,
    add_label_ids: list[str] | None = None,
    remove_label_ids: list[str] | None = None,
    confirm: bool = False,
) -> str:
    """Add or remove labels on a Gmail message."""

    def _modify():
        _require_confirm("modify Gmail message labels", confirm)
        if not message_id:
            raise ValueError("message_id cannot be empty")
        service, cached = client.get_service("gmail", "v1")
        body = {
            "addLabelIds": add_label_ids or [],
            "removeLabelIds": remove_label_ids or [],
        }
        request = (
            service.users()
            .messages()
            .modify(
                userId="me",
                id=message_id,
                body=body,
            )
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool("gmail", "modify_message_labels", _modify, allow_retry=False)


@mcp.tool()
async def gmail_trash_message(message_id: str, confirm: bool = False) -> str:
    """Move a Gmail message to trash."""

    def _trash():
        if not message_id:
            raise ValueError("message_id cannot be empty")
        _ensure_confirmed("trash a Gmail message", confirm)
        service, cached = client.get_service("gmail", "v1")
        request = service.users().messages().trash(userId="me", id=message_id)
        return request.execute(), {"cached_service": cached}

    return await run_tool("gmail", "trash_message", _trash, allow_retry=False)


@mcp.tool()
async def gmail_untrash_message(message_id: str, confirm: bool = False) -> str:
    """Restore a Gmail message from trash."""

    def _untrash():
        if not message_id:
            raise ValueError("message_id cannot be empty")
        _ensure_confirmed("untrash a Gmail message", confirm)
        service, cached = client.get_service("gmail", "v1")
        request = service.users().messages().untrash(userId="me", id=message_id)
        return request.execute(), {"cached_service": cached}

    return await run_tool("gmail", "untrash_message", _untrash, allow_retry=False)


@mcp.tool()
async def gmail_delete_message(message_id: str, confirm: bool = False) -> str:
    """Permanently delete a Gmail message."""

    def _delete():
        if not message_id:
            raise ValueError("message_id cannot be empty")
        _ensure_confirmed("delete a Gmail message", confirm)
        service, cached = client.get_service("gmail", "v1")
        request = service.users().messages().delete(userId="me", id=message_id)
        return request.execute(), {"cached_service": cached}

    return await run_tool("gmail", "delete_message", _delete, allow_retry=False)


@mcp.tool()
async def gmail_get_label(label_id: str) -> str:
    """Get one Gmail label."""

    def _get_label():
        if not label_id:
            raise ValueError("label_id cannot be empty")
        service, cached = client.get_service("gmail", "v1")
        labels = service.users().labels()
        request = labels.get(userId="me", id=label_id)
        try:
            return request.execute(), {"cached_service": cached}
        except HttpError as exc:
            status = getattr(exc, "status_code", None)
            if status is None and getattr(exc, "resp", None) is not None:
                status = getattr(exc.resp, "status", None)
            if status != 404:
                raise

            # Gmail can expose virtual system labels (notably UNREAD) from
            # labels.list while rejecting the same ID at labels.get. Verify
            # that the ID really was advertised before deriving useful,
            # read-only count estimates; unknown IDs must retain the 404.
            listed = labels.list(
                userId="me",
                fields="labels(id,name,type,labelListVisibility,messageListVisibility)",
            ).execute()
            label = next(
                (item for item in listed.get("labels", []) or [] if item.get("id") == label_id),
                None,
            )
            if label is None:
                raise

            message_counts = (
                service.users()
                .messages()
                .list(
                    userId="me",
                    labelIds=[label_id],
                    includeSpamTrash=True,
                    maxResults=1,
                    fields="resultSizeEstimate",
                )
                .execute()
            )
            thread_counts = (
                service.users()
                .threads()
                .list(
                    userId="me",
                    labelIds=[label_id],
                    includeSpamTrash=True,
                    maxResults=1,
                    fields="resultSizeEstimate",
                )
                .execute()
            )
            messages_total = int(message_counts.get("resultSizeEstimate", 0) or 0)
            threads_total = int(thread_counts.get("resultSizeEstimate", 0) or 0)
            label = {
                **label,
                "messagesTotal": messages_total,
                "threadsTotal": threads_total,
                "countSource": "list_result_size_estimate",
            }
            if label_id == "UNREAD":
                label["messagesUnread"] = messages_total
                label["threadsUnread"] = threads_total
            return label, {
                "cached_service": cached,
                "warnings": [
                    "Gmail rejected labels.get for an advertised label; counts are list estimates.",
                ],
            }

    return await run_tool("gmail", "get_label", _get_label, allow_retry=True)


@mcp.tool()
async def gmail_update_label(
    label_id: str,
    name: str = "",
    label_list_visibility: str = "",
    message_list_visibility: str = "",
) -> str:
    """Update a Gmail label."""

    def _update_label():
        if not label_id:
            raise ValueError("label_id cannot be empty")
        body: dict[str, Any] = {}
        if name:
            body["name"] = name
        if label_list_visibility:
            body["labelListVisibility"] = label_list_visibility
        if message_list_visibility:
            body["messageListVisibility"] = message_list_visibility
        if not body:
            raise ValueError("Provide at least one label field to update.")
        service, cached = client.get_service("gmail", "v1")
        request = service.users().labels().patch(userId="me", id=label_id, body=body)
        return request.execute(), {"cached_service": cached}

    return await run_tool("gmail", "update_label", _update_label, allow_retry=False)


@mcp.tool()
async def gmail_list_drafts(max_results: int = 100, page_token: str = "") -> str:
    """List Gmail drafts."""

    def _list_drafts():
        service, cached = client.get_service("gmail", "v1")
        request = (
            service.users()
            .drafts()
            .list(
                userId="me",
                maxResults=_clamp_int(max_results, minimum=1, maximum=500),
                pageToken=page_token or None,
            )
        )
        data = request.execute()
        return _attach_page_meta(data, cached)

    return await run_tool("gmail", "list_drafts", _list_drafts, allow_retry=True)


@mcp.tool()
async def gmail_get_draft(
    draft_id: str,
    format: str = "metadata",
    metadata_headers: list[str] | None = None,
) -> str:
    """Get one Gmail draft."""

    def _get_draft():
        if not draft_id:
            raise ValueError("draft_id cannot be empty")
        service, cached = client.get_service("gmail", "v1")
        effective_headers = metadata_headers or list(DEFAULT_GMAIL_METADATA_HEADERS)
        request = (
            service.users()
            .drafts()
            .get(
                userId="me",
                id=draft_id,
                format=format,
            )
        )
        data = request.execute()
        if format == "metadata":
            requested_headers = {header.casefold() for header in effective_headers}
            message = data.get("message", {})
            payload = message.get("payload", {})
            headers = payload.get("headers", []) or []
            payload["headers"] = [
                header
                for header in headers
                if str(header.get("name", "")).casefold() in requested_headers
            ]
        return data, {"cached_service": cached}

    return await run_tool("gmail", "get_draft", _get_draft, allow_retry=True)


@mcp.tool()
async def gmail_update_draft(
    draft_id: str,
    to: str,
    subject: str,
    body: str,
    cc: str = "",
    bcc: str = "",
    reply_to: str = "",
    from_alias: str = "",
    is_html: bool = False,
    expected_signature_fingerprint: str = "",
    confirm: bool = False,
) -> str:
    """Replace a Gmail draft and include its configured send-as signature."""

    def _update_draft():
        if not draft_id:
            raise ValueError("draft_id cannot be empty")
        if not to:
            raise ValueError("to cannot be empty")
        if not subject:
            raise ValueError("subject cannot be empty")
        _require_confirm("replace a Gmail draft", confirm)
        service, cached = client.get_service("gmail", "v1")
        signature = _resolve_gmail_send_as_signature(service, from_alias)
        _verify_gmail_signature_fingerprint(
            signature,
            expected_signature_fingerprint,
        )
        message = build_email_message(
            to=to,
            subject=subject,
            body=body,
            cc=cc,
            bcc=bcc,
            reply_to=reply_to,
            from_alias=from_alias,
            is_html=is_html,
            signature=signature,
        )
        request = (
            service.users()
            .drafts()
            .update(
                userId="me",
                id=draft_id,
                body={"id": draft_id, "message": {"raw": encode_email_message(message)}},
            )
        )
        return request.execute(), {
            "cached_service": cached,
            "signature_present": bool(signature.html),
            "signature_alias": signature.alias,
            "signature_fingerprint": signature.fingerprint,
        }

    return await run_tool("gmail", "update_draft", _update_draft, allow_retry=False)


@mcp.tool()
async def gmail_delete_draft(draft_id: str, confirm: bool = False) -> str:
    """Delete a Gmail draft."""

    def _delete_draft():
        if not draft_id:
            raise ValueError("draft_id cannot be empty")
        _ensure_confirmed("delete a Gmail draft", confirm)
        service, cached = client.get_service("gmail", "v1")
        service.users().drafts().delete(userId="me", id=draft_id).execute()
        return {"id": draft_id, "deleted": True}, {"cached_service": cached}

    return await run_tool("gmail", "delete_draft", _delete_draft, allow_retry=False)


@mcp.tool()
async def gmail_get_attachment(
    message_id: str,
    attachment_id: str,
    max_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES,
    include_content: bool = False,
    offset: int = 0,
    chunk_bytes: int = DEFAULT_ATTACHMENT_CHUNK_BYTES,
) -> str:
    """Fetch Gmail attachment metadata or a bounded base64url content page."""

    def _get_attachment():
        if not message_id:
            raise ValueError("message_id cannot be empty")
        if not attachment_id:
            raise ValueError("attachment_id cannot be empty")
        try:
            content_offset = int(offset)
            requested_chunk_bytes = int(chunk_bytes)
        except (TypeError, ValueError) as exc:
            raise ValueError("offset and chunk_bytes must be integers.") from exc
        if content_offset < 0:
            raise ValueError("offset must be zero or greater.")
        if requested_chunk_bytes <= 0:
            raise ValueError("chunk_bytes must be a positive integer.")
        requested_limit = _effective_download_limit(max_bytes)
        encoded_provider_capacity = max(
            1,
            ((MCP_PROVIDER_RESPONSE_MAX_BYTES - 4096) * 3) // 4,
        )
        effective_max_bytes = min(requested_limit, encoded_provider_capacity)
        encoded_tool_capacity = max(
            1,
            ((MCP_TOOL_OUTPUT_MAX_BYTES - 16 * 1024) * 3) // 4,
        )
        mode_chunk_capacity = (
            min(encoded_tool_capacity, PORTAL_MAX_ATTACHMENT_CHUNK_BYTES)
            if MCP_MODE == "portal"
            else encoded_tool_capacity
        )
        effective_chunk_bytes = min(
            requested_chunk_bytes,
            effective_max_bytes,
            mode_chunk_capacity,
        )
        session, cached = client.get_session()
        message_path = urllib.parse.quote(message_id, safe="")
        attachment_path = urllib.parse.quote(attachment_id, safe="")
        url = (
            "https://gmail.googleapis.com/gmail/v1/users/me/messages/"
            f"{message_path}/attachments/{attachment_path}"
        )

        metadata_response = session.request(
            "GET",
            url,
            params={"fields": "size"},
            stream=True,
            allow_redirects=False,
        )
        metadata_payload = _bounded_provider_payload(
            metadata_response,
            "Gmail attachment metadata",
            max_bytes=4096,
        )
        if not metadata_response.ok:
            raise _provider_error(
                "Gmail",
                metadata_payload,
                status=metadata_response.status_code,
                retry_after=_retry_after_seconds(dict(metadata_response.headers or {})),
            )
        metadata = metadata_payload.get("json")
        if not isinstance(metadata, dict):
            raise GoogleProviderError(
                "Gmail returned invalid attachment metadata.",
                error_type="invalid_provider_response",
                status=metadata_response.status_code,
                action="Retry the attachment request.",
            )
        try:
            size = int(metadata.get("size") or 0)
        except (TypeError, ValueError) as exc:
            raise GoogleProviderError(
                "Gmail returned an invalid attachment size.",
                error_type="invalid_provider_response",
                status=metadata_response.status_code,
                action="Retry the attachment request.",
            ) from exc
        if size < 0:
            raise GoogleProviderError(
                "Gmail returned an invalid attachment size.",
                error_type="invalid_provider_response",
                status=metadata_response.status_code,
                action="Retry the attachment request.",
            )

        payload: dict[str, Any] = {"attachment_id": attachment_id, "size": size}
        if not include_content:
            return payload, {"cached_session": cached, "provider_calls": 1}
        if content_offset > size:
            raise ValueError("offset cannot exceed the attachment size.")
        if size > effective_max_bytes:
            payload.update(
                {
                    "too_large": True,
                    "max_bytes": effective_max_bytes,
                    "recommended_tool": "gmail_save_attachment_to_drive",
                    "recommended_action": (
                        "Transfer the attachment directly to Drive without returning its bytes."
                    ),
                }
            )
            return payload, {"cached_session": cached, "provider_calls": 1}

        encoded_limit = ((effective_max_bytes + 2) // 3) * 4
        content_response_limit = min(
            MCP_PROVIDER_RESPONSE_MAX_BYTES,
            encoded_limit + 4096,
        )
        content_response = session.request(
            "GET",
            url,
            params={"fields": "data,size"},
            stream=True,
            allow_redirects=False,
        )
        content_payload = _bounded_provider_payload(
            content_response,
            "Gmail attachment content",
            max_bytes=content_response_limit,
        )
        if not content_response.ok:
            raise _provider_error(
                "Gmail",
                content_payload,
                status=content_response.status_code,
                retry_after=_retry_after_seconds(dict(content_response.headers or {})),
            )
        content = content_payload.get("json")
        if not isinstance(content, dict):
            raise GoogleProviderError(
                "Gmail returned invalid attachment content.",
                error_type="invalid_provider_response",
                status=content_response.status_code,
                action="Retry the attachment request.",
            )
        encoded_data = str(content.get("data") or "")
        try:
            padded_data = encoded_data + "=" * (-len(encoded_data) % 4)
            decoded_data = base64.b64decode(
                padded_data.encode("ascii"),
                altchars=b"-_",
                validate=True,
            )
        except (UnicodeEncodeError, ValueError) as exc:
            raise GoogleProviderError(
                "Gmail returned invalid base64url attachment content.",
                error_type="invalid_provider_response",
                status=content_response.status_code,
                action="Retry the attachment request.",
            ) from exc
        reported_size = content.get("size")
        try:
            content_size = int(reported_size) if reported_size is not None else size
        except (TypeError, ValueError) as exc:
            raise GoogleProviderError(
                "Gmail returned an invalid attachment size.",
                error_type="invalid_provider_response",
                status=content_response.status_code,
                action="Retry the attachment request.",
            ) from exc
        content_size = max(content_size, len(decoded_data))
        if content_size > effective_max_bytes:
            raise GoogleProviderError(
                "Gmail attachment content exceeded the configured download limit.",
                error_type="bounded_response",
                status=content_response.status_code,
                action="Request attachment metadata or increase the operator-controlled limit.",
            )
        if len(decoded_data) != content_size:
            raise GoogleProviderError(
                "Gmail returned incomplete attachment content.",
                error_type="invalid_provider_response",
                status=content_response.status_code,
                action="Retry the attachment request.",
            )
        chunk_end = min(content_offset + effective_chunk_bytes, content_size)
        decoded_chunk = decoded_data[content_offset:chunk_end]
        encoded_chunk = base64.urlsafe_b64encode(decoded_chunk).decode("ascii").rstrip("=")
        payload.update(
            {
                "size": content_size,
                "data": encoded_chunk,
                "encoding": "base64url",
                "offset": content_offset,
                "returned_bytes": len(decoded_chunk),
                "chunk_bytes": effective_chunk_bytes,
                "next_offset": chunk_end if chunk_end < content_size else None,
                "complete": chunk_end >= content_size,
            }
        )
        return payload, {"cached_session": cached, "provider_calls": 2}

    return await run_tool("gmail", "get_attachment", _get_attachment, allow_retry=True)


@mcp.tool()
async def gmail_save_attachment_to_drive(
    message_id: str,
    attachment_id: str,
    drive_file_name: str,
    mime_type: str = "application/octet-stream",
    drive_parent_id: str = "",
    max_bytes: int = MCP_GMAIL_ATTACHMENT_TRANSFER_MAX_BYTES,
    allow_any_parent: bool = False,
) -> str:
    """Transfer a bounded Gmail attachment directly into Google Drive."""

    def _save_attachment():
        if not message_id:
            raise ValueError("message_id cannot be empty")
        if not attachment_id:
            raise ValueError("attachment_id cannot be empty")
        if not drive_file_name or not drive_file_name.strip():
            raise ValueError("drive_file_name cannot be empty")
        try:
            requested_limit = int(max_bytes)
        except (TypeError, ValueError) as exc:
            raise ValueError("max_bytes must be a positive integer.") from exc
        if requested_limit <= 0:
            raise ValueError("max_bytes must be a positive integer.")
        effective_limit = min(requested_limit, MCP_GMAIL_ATTACHMENT_TRANSFER_MAX_BYTES)
        effective_parent_id = _enforce_drive_allowlist(drive_parent_id, allow_any_parent)

        session, cached_session = client.get_session()
        message_path = urllib.parse.quote(message_id, safe="")
        attachment_path = urllib.parse.quote(attachment_id, safe="")
        url = (
            "https://gmail.googleapis.com/gmail/v1/users/me/messages/"
            f"{message_path}/attachments/{attachment_path}"
        )
        metadata_response = session.request(
            "GET",
            url,
            params={"fields": "size"},
            stream=True,
            allow_redirects=False,
        )
        metadata_payload = _bounded_provider_payload(
            metadata_response,
            "Gmail attachment metadata",
            max_bytes=4096,
        )
        if not metadata_response.ok:
            raise _provider_error(
                "Gmail",
                metadata_payload,
                status=metadata_response.status_code,
                retry_after=_retry_after_seconds(dict(metadata_response.headers or {})),
            )
        metadata = metadata_payload.get("json")
        if not isinstance(metadata, dict):
            raise GoogleProviderError(
                "Gmail returned invalid attachment metadata.",
                error_type="invalid_provider_response",
                status=metadata_response.status_code,
                action="Retry the attachment transfer.",
            )
        try:
            size = int(metadata.get("size") or 0)
        except (TypeError, ValueError) as exc:
            raise GoogleProviderError(
                "Gmail returned an invalid attachment size.",
                error_type="invalid_provider_response",
                status=metadata_response.status_code,
                action="Retry the attachment transfer.",
            ) from exc
        if size < 0:
            raise GoogleProviderError(
                "Gmail returned an invalid attachment size.",
                error_type="invalid_provider_response",
                status=metadata_response.status_code,
                action="Retry the attachment transfer.",
            )
        if size > effective_limit:
            raise GoogleProviderError(
                "Gmail attachment exceeds the configured Drive transfer limit.",
                error_type="bounded_response",
                status=metadata_response.status_code,
                details={"size": size, "max_bytes": effective_limit},
                action="Increase max_bytes within the operator-controlled transfer limit.",
            )

        encoded_limit = ((effective_limit + 2) // 3) * 4
        content_response = session.request(
            "GET",
            url,
            params={"fields": "data,size"},
            stream=True,
            allow_redirects=False,
        )
        content_payload = _bounded_provider_payload(
            content_response,
            "Gmail attachment transfer",
            absolute_max_bytes=encoded_limit + 4096,
        )
        if not content_response.ok:
            raise _provider_error(
                "Gmail",
                content_payload,
                status=content_response.status_code,
                retry_after=_retry_after_seconds(dict(content_response.headers or {})),
            )
        content = content_payload.get("json")
        if not isinstance(content, dict):
            raise GoogleProviderError(
                "Gmail returned invalid attachment content.",
                error_type="invalid_provider_response",
                status=content_response.status_code,
                action="Retry the attachment transfer.",
            )
        encoded_data = str(content.get("data") or "")
        try:
            padded_data = encoded_data + "=" * (-len(encoded_data) % 4)
            attachment_data = base64.b64decode(
                padded_data.encode("ascii"),
                altchars=b"-_",
                validate=True,
            )
        except (UnicodeEncodeError, ValueError) as exc:
            raise GoogleProviderError(
                "Gmail returned invalid base64url attachment content.",
                error_type="invalid_provider_response",
                status=content_response.status_code,
                action="Retry the attachment transfer.",
            ) from exc
        if len(attachment_data) != size:
            raise GoogleProviderError(
                "Gmail returned incomplete attachment content.",
                error_type="invalid_provider_response",
                status=content_response.status_code,
                action="Retry the attachment transfer.",
            )

        drive_service, cached_drive_service = client.get_service("drive", "v3")
        drive_body: dict[str, Any] = {"name": drive_file_name.strip()}
        if effective_parent_id:
            drive_body["parents"] = [effective_parent_id]
        media = MediaInMemoryUpload(
            attachment_data,
            mimetype=mime_type or "application/octet-stream",
            chunksize=DRIVE_RESUMABLE_CHUNK_MULTIPLE,
            resumable=True,
        )
        drive_file = (
            drive_service.files()
            .create(body=drive_body, media_body=media, fields=DEFAULT_DRIVE_UPLOAD_FIELDS)
            .execute()
        )
        return (
            {
                "file": drive_file,
                "source": {
                    "message_id": message_id,
                    "attachment_id": attachment_id,
                    "size": size,
                },
                "permissions_created": False,
            },
            {
                "cached_session": cached_session,
                "cached_drive_service": cached_drive_service,
                "provider_calls": 3,
            },
        )

    return await run_tool(
        "gmail",
        "save_attachment_to_drive",
        _save_attachment,
        allow_retry=False,
    )


@mcp.tool()
async def gmail_batch_modify_messages(
    message_ids: list[str],
    add_label_ids: list[str] | None = None,
    remove_label_ids: list[str] | None = None,
    dry_run: bool = True,
    confirm: bool = False,
) -> str:
    """Batch-add or remove Gmail labels for up to 1000 messages per provider call."""

    def _batch_modify():
        ids = [message_id for message_id in (message_ids or []) if message_id]
        if not ids:
            raise ValueError("message_ids cannot be empty")
        _validate_fanout_items(ids, "message_ids", items_per_provider_call=1000)
        if not add_label_ids and not remove_label_ids:
            raise ValueError("Provide add_label_ids or remove_label_ids.")
        chunks = _chunked(ids, 1000)
        plan = {
            "dry_run": dry_run,
            "message_count": len(ids),
            "chunk_count": len(chunks),
            "add_label_ids": add_label_ids or [],
            "remove_label_ids": remove_label_ids or [],
        }
        if dry_run:
            return plan
        _require_confirm("batch modify Gmail messages", confirm)
        service, cached = client.get_service("gmail", "v1")
        for chunk in chunks:
            service.users().messages().batchModify(
                userId="me",
                body={
                    "ids": chunk,
                    "addLabelIds": add_label_ids or [],
                    "removeLabelIds": remove_label_ids or [],
                },
            ).execute()
        return {**plan, "applied": True}, {"cached_service": cached}

    return await run_tool("gmail", "batch_modify_messages", _batch_modify, allow_retry=False)


@mcp.tool()
async def gmail_batch_delete_messages(
    message_ids: list[str],
    dry_run: bool = True,
    confirm: bool = False,
) -> str:
    """Permanently delete Gmail messages in provider-supported batches."""

    def _batch_delete():
        ids = [message_id for message_id in (message_ids or []) if message_id]
        if not ids:
            raise ValueError("message_ids cannot be empty")
        _validate_fanout_items(ids, "message_ids", items_per_provider_call=1000)
        chunks = _chunked(ids, 1000)
        plan = {"dry_run": dry_run, "message_count": len(ids), "chunk_count": len(chunks)}
        if dry_run:
            return plan
        _require_confirm("permanently batch delete Gmail messages", confirm)
        service, cached = client.get_service("gmail", "v1")
        for chunk in chunks:
            service.users().messages().batchDelete(
                userId="me",
                body={"ids": chunk},
            ).execute()
        return {**plan, "deleted": True}, {"cached_service": cached}

    return await run_tool("gmail", "batch_delete_messages", _batch_delete, allow_retry=False)


@mcp.tool()
async def gmail_modify_thread_labels(
    thread_id: str,
    add_label_ids: list[str] | None = None,
    remove_label_ids: list[str] | None = None,
    dry_run: bool = True,
    confirm: bool = False,
) -> str:
    """Add or remove labels on a Gmail thread."""

    def _modify_thread():
        if not thread_id:
            raise ValueError("thread_id cannot be empty")
        if not add_label_ids and not remove_label_ids:
            raise ValueError("Provide add_label_ids or remove_label_ids.")
        plan = {
            "thread_id": thread_id,
            "dry_run": dry_run,
            "add_label_ids": add_label_ids or [],
            "remove_label_ids": remove_label_ids or [],
        }
        if dry_run:
            return plan
        _require_confirm("modify Gmail thread labels", confirm)
        service, cached = client.get_service("gmail", "v1")
        request = (
            service.users()
            .threads()
            .modify(
                userId="me",
                id=thread_id,
                body={"addLabelIds": add_label_ids or [], "removeLabelIds": remove_label_ids or []},
            )
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool("gmail", "modify_thread_labels", _modify_thread, allow_retry=False)


@mcp.tool()
async def gmail_trash_thread(thread_id: str, confirm: bool = False) -> str:
    """Move a Gmail thread to trash."""

    def _trash_thread():
        if not thread_id:
            raise ValueError("thread_id cannot be empty")
        _ensure_confirmed("trash a Gmail thread", confirm)
        service, cached = client.get_service("gmail", "v1")
        request = service.users().threads().trash(userId="me", id=thread_id)
        return request.execute(), {"cached_service": cached}

    return await run_tool("gmail", "trash_thread", _trash_thread, allow_retry=False)


@mcp.tool()
async def gmail_untrash_thread(thread_id: str, confirm: bool = False) -> str:
    """Restore a Gmail thread from trash."""

    def _untrash_thread():
        if not thread_id:
            raise ValueError("thread_id cannot be empty")
        _ensure_confirmed("untrash a Gmail thread", confirm)
        service, cached = client.get_service("gmail", "v1")
        request = service.users().threads().untrash(userId="me", id=thread_id)
        return request.execute(), {"cached_service": cached}

    return await run_tool("gmail", "untrash_thread", _untrash_thread, allow_retry=False)


@mcp.tool()
async def gmail_delete_thread(thread_id: str, confirm: bool = False) -> str:
    """Permanently delete a Gmail thread."""

    def _delete_thread():
        if not thread_id:
            raise ValueError("thread_id cannot be empty")
        _require_confirm("permanently delete a Gmail thread", confirm)
        service, cached = client.get_service("gmail", "v1")
        service.users().threads().delete(userId="me", id=thread_id).execute()
        return {"id": thread_id, "deleted": True}, {"cached_service": cached}

    return await run_tool("gmail", "delete_thread", _delete_thread, allow_retry=False)


@mcp.tool()
async def gmail_list_history(
    start_history_id: str,
    history_types: list[str] | None = None,
    label_id: str = "",
    max_results: int = 100,
    page_token: str = "",
) -> str:
    """List Gmail mailbox history changes from a start history ID."""

    def _list_history():
        if not start_history_id:
            raise ValueError("start_history_id cannot be empty")
        service, cached = client.get_service("gmail", "v1")
        request = (
            service.users()
            .history()
            .list(
                userId="me",
                startHistoryId=start_history_id,
                historyTypes=history_types or None,
                labelId=label_id or None,
                maxResults=_clamp_int(max_results, minimum=1, maximum=500),
                pageToken=page_token or None,
            )
        )
        data = request.execute()
        return _attach_page_meta(data, cached)

    return await run_tool("gmail", "list_history", _list_history, allow_retry=True)


@mcp.tool()
async def gmail_mailbox_overview(
    queries: list[str] | None = None,
    include_labels: bool = True,
    max_labels: int = 25,
) -> str:
    """Return compact Gmail mailbox counts for inbox-cleanup planning."""

    def _overview():
        service, cached = client.get_service("gmail", "v1")
        query_list = queries or [
            "is:unread",
            "in:inbox is:unread",
            "category:promotions is:unread",
            "category:social is:unread",
            "older_than:90d is:unread",
            "has:unsubscribe is:unread",
        ]
        counts = []
        for query in query_list[:20]:
            data = (
                service.users()
                .messages()
                .list(
                    userId="me",
                    q=query,
                    maxResults=1,
                    fields="resultSizeEstimate,messages/id,nextPageToken",
                )
                .execute()
            )
            counts.append(
                {
                    "query": query,
                    "result_size_estimate": data.get("resultSizeEstimate", 0),
                    "has_results": bool(data.get("messages")),
                    "has_more": bool(data.get("nextPageToken")),
                }
            )
        labels = []
        labels_total = 0
        if include_labels:
            label_data = (
                service.users()
                .labels()
                .list(
                    userId="me",
                    fields="labels(id,name,type)",
                )
                .execute()
            )
            all_labels = label_data.get("labels", []) or []
            labels_total = len(all_labels)
            label_limit = _clamp_int(max_labels, minimum=0, maximum=100)
            labels = all_labels[:label_limit]
        return {
            "counts": counts,
            "labels": labels,
            "labels_total": labels_total,
            "labels_returned": len(labels),
        }, {"cached_service": cached}

    return await run_tool("gmail", "mailbox_overview", _overview, allow_retry=True)


@mcp.tool()
async def gmail_sender_clusters(
    query: str = "is:unread",
    max_messages: int = 500,
    page_size: int = 100,
    top_n: int = 25,
    sample_per_cluster: int = 5,
) -> str:
    """Cluster Gmail messages by sender/domain/List-ID without fetching bodies."""

    def _sender_clusters():
        effective_max_messages, effective_page_size = _validate_gmail_scan_fanout(
            max_messages,
            page_size,
        )
        service, cached = client.get_service("gmail", "v1")
        sample_limit = _clamp_int(sample_per_cluster, minimum=0, maximum=10)
        stubs, next_token, estimate, pages = _gmail_list_message_ids(
            service,
            query=query,
            max_messages=effective_max_messages,
            page_size=effective_page_size,
        )
        metadata = _gmail_get_metadata_batch(
            service,
            [stub.get("id", "") for stub in stubs],
            max_messages=effective_max_messages,
        )
        clusters: dict[str, dict[str, Any]] = {}
        for message in metadata:
            headers = message.get("headers", {})
            sender = _gmail_sender_key(headers)
            cluster = clusters.setdefault(
                sender["key"],
                {
                    **sender,
                    "count": 0,
                    "message_ids_sample": [],
                    "subjects_sample": [],
                    "label_counts": Counter(),
                },
            )
            cluster["count"] += 1
            if len(cluster["message_ids_sample"]) < sample_limit:
                cluster["message_ids_sample"].append(message.get("id"))
            subject = headers.get("subject", "")
            if subject and len(cluster["subjects_sample"]) < sample_limit:
                cluster["subjects_sample"].append(subject[:160])
            cluster["label_counts"].update(message.get("labelIds", []))
        rows = sorted(clusters.values(), key=lambda item: item["count"], reverse=True)
        for row in rows:
            row["label_counts"] = dict(row["label_counts"].most_common(10))
        return {
            "query": query,
            "sampled_messages": len(metadata),
            "result_size_estimate": estimate,
            "pages_scanned": pages,
            "sample_per_cluster": sample_limit,
            "next_page_token": next_token or None,
            "clusters": rows[: _clamp_int(top_n, minimum=1, maximum=100)],
        }, {"cached_service": cached}

    return await run_tool("gmail", "sender_clusters", _sender_clusters, allow_retry=True)


@mcp.tool()
async def gmail_cleanup_plan(
    query: str = "is:unread",
    max_messages: int = 500,
    page_size: int = 100,
    top_n: int = 25,
    proposed_action: str = "label",
    target_label_id: str = "",
) -> str:
    """Build a dry-run Gmail cleanup plan grouped by sender/domain/List-ID."""

    def _cleanup_plan():
        effective_max_messages, effective_page_size = _validate_gmail_scan_fanout(
            max_messages,
            page_size,
        )
        service, cached = client.get_service("gmail", "v1")
        stubs, next_token, estimate, pages = _gmail_list_message_ids(
            service,
            query=query,
            max_messages=effective_max_messages,
            page_size=effective_page_size,
        )
        metadata = _gmail_get_metadata_batch(
            service,
            [stub.get("id", "") for stub in stubs],
            max_messages=effective_max_messages,
        )
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        senders: dict[str, dict[str, str]] = {}
        for message in metadata:
            sender = _gmail_sender_key(message.get("headers", {}))
            grouped[sender["key"]].append(message)
            senders[sender["key"]] = sender
        batches = []
        for index, (key, messages) in enumerate(
            sorted(grouped.items(), key=lambda item: len(item[1]), reverse=True), start=1
        ):
            if len(batches) >= _clamp_int(top_n, minimum=1, maximum=100):
                break
            sender = senders[key]
            message_ids = [message.get("id") for message in messages if message.get("id")]
            sample_subjects = [
                message.get("headers", {}).get("subject", "")[:160]
                for message in messages[:5]
                if message.get("headers", {}).get("subject")
            ]
            batches.append(
                {
                    "batch_id": f"gmail-cleanup-{index:03d}",
                    "query": query,
                    "sender_key": key,
                    "sender": sender,
                    "message_count": len(message_ids),
                    "message_ids_sample": message_ids[:25],
                    "sample_subjects": sample_subjects,
                    "proposed_action": proposed_action,
                    "target_label_id": target_label_id or None,
                    "apply_requires": "Call gmail_apply_cleanup_plan with dry_run=false and confirm=true.",
                }
            )
        return {
            "dry_run": True,
            "query": query,
            "sampled_messages": len(metadata),
            "result_size_estimate": estimate,
            "pages_scanned": pages,
            "next_page_token": next_token or None,
            "batches": batches,
        }, {"cached_service": cached}

    return await run_tool("gmail", "cleanup_plan", _cleanup_plan, allow_retry=True)


@mcp.tool()
async def gmail_apply_cleanup_plan(
    message_ids: list[str],
    action: str,
    label_id: str = "",
    dry_run: bool = True,
    confirm: bool = False,
) -> str:
    """Apply an approved Gmail cleanup batch to explicit message IDs."""

    def _apply_plan():
        ids = [message_id for message_id in (message_ids or []) if message_id]
        if not ids:
            raise ValueError("message_ids cannot be empty")
        normalized_action = (action or "").strip().lower()
        allowed = {"label", "archive", "mark_read", "trash"}
        if normalized_action not in allowed:
            raise ValueError(f"action must be one of: {', '.join(sorted(allowed))}.")
        _validate_fanout_items(
            ids,
            "message_ids",
            items_per_provider_call=1 if normalized_action == "trash" else 1000,
        )
        if normalized_action == "label" and not label_id:
            raise ValueError("label_id is required for action=label.")
        add_labels: list[str] = []
        remove_labels: list[str] = []
        if normalized_action == "label":
            add_labels = [label_id]
        elif normalized_action == "archive":
            remove_labels = ["INBOX"]
        elif normalized_action == "mark_read":
            remove_labels = ["UNREAD"]
        plan = {
            "dry_run": dry_run,
            "action": normalized_action,
            "message_count": len(ids),
            "chunk_count": len(_chunked(ids, 1000)),
            "add_label_ids": add_labels,
            "remove_label_ids": remove_labels,
        }
        if dry_run:
            return plan
        _require_confirm("apply Gmail cleanup plan", confirm)
        service, cached = client.get_service("gmail", "v1")
        if normalized_action == "trash":
            for message_id in ids:
                service.users().messages().trash(userId="me", id=message_id).execute()
        else:
            for chunk in _chunked(ids, 1000):
                service.users().messages().batchModify(
                    userId="me",
                    body={
                        "ids": chunk,
                        "addLabelIds": add_labels,
                        "removeLabelIds": remove_labels,
                    },
                ).execute()
        return {**plan, "applied": True}, {"cached_service": cached}

    return await run_tool("gmail", "apply_cleanup_plan", _apply_plan, allow_retry=False)


@mcp.tool()
async def calendar_list_calendars(fields: str = "", page_token: str = "") -> str:
    """List calendars visible to the authenticated user."""

    def _list_calendars():
        service, cached = client.get_service("calendar", "v3")
        effective_fields = fields or DEFAULT_CALENDAR_LIST_FIELDS
        request = service.calendarList().list(
            fields=effective_fields,
            pageToken=page_token or None,
        )
        data = request.execute()
        return _attach_page_meta(data, cached)

    return await run_tool(
        "calendar",
        "list_calendars",
        _list_calendars,
        allow_retry=True,
        suggested_fields=DEFAULT_CALENDAR_LIST_FIELDS,
    )


@mcp.tool()
async def calendar_get_calendar(calendar_id: str, fields: str = "") -> str:
    """Get calendar metadata by ID."""

    def _get_calendar():
        if not calendar_id:
            raise ValueError("calendar_id cannot be empty")
        service, cached = client.get_service("calendar", "v3")
        effective_fields = fields or DEFAULT_CALENDAR_FIELDS
        request = service.calendars().get(calendarId=calendar_id, fields=effective_fields)
        return request.execute(), {"cached_service": cached}

    return await run_tool(
        "calendar",
        "get_calendar",
        _get_calendar,
        allow_retry=True,
        suggested_fields=DEFAULT_CALENDAR_FIELDS,
    )


@mcp.tool()
async def calendar_create_calendar(summary: str, description: str = "", time_zone: str = "") -> str:
    """Create a new calendar."""

    def _create_calendar():
        if not summary:
            raise ValueError("summary cannot be empty")
        service, cached = client.get_service("calendar", "v3")
        body: dict[str, Any] = {"summary": summary}
        if description:
            body["description"] = description
        if time_zone:
            body["timeZone"] = time_zone
        request = service.calendars().insert(body=body)
        return request.execute(), {"cached_service": cached}

    return await run_tool("calendar", "create_calendar", _create_calendar, allow_retry=False)


@mcp.tool()
async def calendar_delete_calendar(calendar_id: str, confirm: bool = False) -> str:
    """Delete a calendar."""

    def _delete_calendar():
        if not calendar_id:
            raise ValueError("calendar_id cannot be empty")
        _ensure_confirmed("delete a calendar", confirm)
        service, cached = client.get_service("calendar", "v3")
        request = service.calendars().delete(calendarId=calendar_id)
        return request.execute(), {"cached_service": cached}

    return await run_tool("calendar", "delete_calendar", _delete_calendar, allow_retry=False)


@mcp.tool()
async def calendar_list_events(
    calendar_id: str = "primary",
    time_min: str = "",
    time_max: str = "",
    query: str = "",
    max_results: int = 100,
    single_events: bool = True,
    order_by: str = "startTime",
    fields: str = "",
    page_token: str = "",
) -> str:
    """List events in a calendar."""

    def _list_events():
        service, cached = client.get_service("calendar", "v3")
        effective_fields = fields or DEFAULT_EVENT_LIST_FIELDS
        request = service.events().list(
            calendarId=calendar_id,
            timeMin=time_min or None,
            timeMax=time_max or None,
            q=query or None,
            maxResults=max_results,
            singleEvents=single_events,
            orderBy=order_by or None,
            fields=effective_fields,
            pageToken=page_token or None,
        )
        data = request.execute()
        return _attach_page_meta(data, cached)

    return await run_tool(
        "calendar",
        "list_events",
        _list_events,
        allow_retry=True,
        suggested_fields=DEFAULT_EVENT_LIST_FIELDS,
    )


@mcp.tool()
async def calendar_search_events(
    query: str,
    calendar_id: str = "primary",
    time_min: str = "",
    time_max: str = "",
    max_results: int = 100,
    single_events: bool = True,
    order_by: str = "startTime",
    fields: str = "",
    page_token: str = "",
) -> str:
    """Search events in a calendar with a query string."""

    def _search_events():
        if not query:
            raise ValueError("query cannot be empty")
        service, cached = client.get_service("calendar", "v3")
        effective_fields = fields or DEFAULT_EVENT_LIST_FIELDS
        request = service.events().list(
            calendarId=calendar_id,
            timeMin=time_min or None,
            timeMax=time_max or None,
            q=query,
            maxResults=max_results,
            singleEvents=single_events,
            orderBy=order_by or None,
            fields=effective_fields,
            pageToken=page_token or None,
        )
        data = request.execute()
        return _attach_page_meta(data, cached)

    return await run_tool(
        "calendar",
        "search_events",
        _search_events,
        allow_retry=True,
        suggested_fields=DEFAULT_EVENT_LIST_FIELDS,
    )


@mcp.tool()
async def calendar_batch_get_events(
    calendar_id: str,
    event_ids: list[str],
    fields: str = "",
) -> str:
    """Fetch multiple calendar events by ID in a single tool call."""

    def _batch_get():
        if not calendar_id:
            raise ValueError("calendar_id cannot be empty")
        if not event_ids:
            raise ValueError("event_ids cannot be empty")
        _validate_fanout_items(event_ids, "event_ids")
        service, cached = client.get_service("calendar", "v3")
        effective_fields = fields or DEFAULT_EVENT_FIELDS
        events = []
        for event_id in event_ids:
            if not event_id:
                continue
            request = service.events().get(
                calendarId=calendar_id,
                eventId=event_id,
                fields=effective_fields,
            )
            events.append(request.execute())
        return {"events": events}, {"cached_service": cached}

    return await run_tool(
        "calendar",
        "batch_get_events",
        _batch_get,
        allow_retry=True,
        suggested_fields=DEFAULT_EVENT_FIELDS,
    )


@mcp.tool()
async def calendar_get_event(calendar_id: str, event_id: str, fields: str = "") -> str:
    """Get a calendar event by ID."""

    def _get_event():
        if not calendar_id:
            raise ValueError("calendar_id cannot be empty")
        if not event_id:
            raise ValueError("event_id cannot be empty")
        service, cached = client.get_service("calendar", "v3")
        effective_fields = fields or DEFAULT_EVENT_FIELDS
        request = service.events().get(
            calendarId=calendar_id,
            eventId=event_id,
            fields=effective_fields,
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool(
        "calendar",
        "get_event",
        _get_event,
        allow_retry=True,
        suggested_fields=DEFAULT_EVENT_FIELDS,
    )


@mcp.tool()
async def calendar_create_event(
    calendar_id: str,
    summary: str,
    start_iso: str,
    end_iso: str,
    time_zone: str = "UTC",
    description: str = "",
    location: str = "",
    attendees: list[str] | None = None,
    all_day: bool = False,
    conference_data: dict[str, Any] | None = None,
    conference_data_version: int = 0,
    send_updates: str = "",
) -> str:
    """Create a calendar event, optionally with conference data and attendee updates."""

    def _create_event():
        if not calendar_id:
            raise ValueError("calendar_id cannot be empty")
        if not summary:
            raise ValueError("summary cannot be empty")
        if not start_iso or not end_iso:
            raise ValueError("start_iso and end_iso are required")
        service, cached = client.get_service("calendar", "v3")
        event: dict[str, Any] = {"summary": summary}
        if description:
            event["description"] = description
        if location:
            event["location"] = location
        if all_day:
            event["start"] = {"date": start_iso}
            event["end"] = {"date": end_iso}
        else:
            event["start"] = {"dateTime": start_iso, "timeZone": time_zone}
            event["end"] = {"dateTime": end_iso, "timeZone": time_zone}
        if attendees:
            event["attendees"] = [{"email": email} for email in attendees]
        if conference_data:
            event["conferenceData"] = conference_data
        insert_kwargs: dict[str, Any] = {
            "calendarId": calendar_id,
            "body": event,
        }
        if conference_data or conference_data_version:
            insert_kwargs["conferenceDataVersion"] = conference_data_version or 1
        if send_updates:
            insert_kwargs["sendUpdates"] = send_updates
        request = service.events().insert(**insert_kwargs)
        return request.execute(), {"cached_service": cached}

    return await run_tool("calendar", "create_event", _create_event, allow_retry=False)


@mcp.tool()
async def calendar_update_event(
    calendar_id: str,
    event_id: str,
    event_patch: dict[str, Any],
    send_updates: str = "all",
    confirm: bool = False,
) -> str:
    """Patch a calendar event with a partial update."""

    def _update_event():
        _require_confirm("update a Google Calendar event", confirm)
        if not calendar_id:
            raise ValueError("calendar_id cannot be empty")
        if not event_id:
            raise ValueError("event_id cannot be empty")
        if event_patch is None:
            raise ValueError("event_patch cannot be empty")
        service, cached = client.get_service("calendar", "v3")
        request = service.events().patch(
            calendarId=calendar_id,
            eventId=event_id,
            body=event_patch,
            sendUpdates=send_updates or None,
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool("calendar", "update_event", _update_event, allow_retry=False)


@mcp.tool()
async def calendar_delete_event(
    calendar_id: str,
    event_id: str,
    send_updates: str = "all",
    confirm: bool = False,
) -> str:
    """Delete a calendar event."""

    def _delete_event():
        if not calendar_id:
            raise ValueError("calendar_id cannot be empty")
        if not event_id:
            raise ValueError("event_id cannot be empty")
        _ensure_confirmed("delete a calendar event", confirm)
        service, cached = client.get_service("calendar", "v3")
        request = service.events().delete(
            calendarId=calendar_id,
            eventId=event_id,
            sendUpdates=send_updates or None,
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool("calendar", "delete_event", _delete_event, allow_retry=False)


@mcp.tool()
async def calendar_quick_add(calendar_id: str, text: str) -> str:
    """Create an event from a natural language text string."""

    def _quick_add():
        if not calendar_id:
            raise ValueError("calendar_id cannot be empty")
        if not text:
            raise ValueError("text cannot be empty")
        service, cached = client.get_service("calendar", "v3")
        request = service.events().quickAdd(calendarId=calendar_id, text=text)
        return request.execute(), {"cached_service": cached}

    return await run_tool("calendar", "quick_add", _quick_add, allow_retry=False)


@mcp.tool()
async def calendar_freebusy_query(
    items: list[dict[str, str]],
    time_min: str,
    time_max: str,
    time_zone: str = "UTC",
) -> str:
    """Query free/busy blocks for calendars."""

    def _freebusy():
        if not items:
            raise ValueError("items cannot be empty")
        if not time_min or not time_max:
            raise ValueError("time_min and time_max are required")
        service, cached = client.get_service("calendar", "v3")
        body = {
            "timeMin": time_min,
            "timeMax": time_max,
            "timeZone": time_zone,
            "items": items,
        }
        request = service.freebusy().query(body=body)
        return request.execute(), {"cached_service": cached}

    return await run_tool("calendar", "freebusy_query", _freebusy, allow_retry=True)


@mcp.tool()
async def calendar_get_colors() -> str:
    """Get Google Calendar color definitions."""

    def _get_colors():
        service, cached = client.get_service("calendar", "v3")
        return service.colors().get().execute(), {"cached_service": cached}

    return await run_tool("calendar", "get_colors", _get_colors, allow_retry=True)


@mcp.tool()
async def calendar_list_settings(page_token: str = "") -> str:
    """List Google Calendar user settings."""

    def _list_settings():
        service, cached = client.get_service("calendar", "v3")
        data = service.settings().list(pageToken=page_token or None).execute()
        return _attach_page_meta(data, cached)

    return await run_tool("calendar", "list_settings", _list_settings, allow_retry=True)


@mcp.tool()
async def calendar_get_setting(setting_id: str) -> str:
    """Get one Google Calendar user setting."""

    def _get_setting():
        if not setting_id:
            raise ValueError("setting_id cannot be empty")
        service, cached = client.get_service("calendar", "v3")
        return service.settings().get(setting=setting_id).execute(), {"cached_service": cached}

    return await run_tool("calendar", "get_setting", _get_setting, allow_retry=True)


@mcp.tool()
async def calendar_get_calendar_list_entry(calendar_id: str) -> str:
    """Get one CalendarList entry."""

    def _get_entry():
        if not calendar_id:
            raise ValueError("calendar_id cannot be empty")
        service, cached = client.get_service("calendar", "v3")
        return service.calendarList().get(calendarId=calendar_id).execute(), {
            "cached_service": cached
        }

    return await run_tool("calendar", "get_calendar_list_entry", _get_entry, allow_retry=True)


@mcp.tool()
async def calendar_update_calendar_list_entry(
    calendar_id: str,
    entry_patch: dict[str, Any],
    confirm: bool = False,
) -> str:
    """Patch a CalendarList entry such as color or hidden/selected state."""

    def _update_entry():
        if not calendar_id:
            raise ValueError("calendar_id cannot be empty")
        if not entry_patch:
            raise ValueError("entry_patch cannot be empty")
        _ensure_confirmed("update a CalendarList entry", confirm)
        service, cached = client.get_service("calendar", "v3")
        request = service.calendarList().patch(calendarId=calendar_id, body=entry_patch)
        return request.execute(), {"cached_service": cached}

    return await run_tool(
        "calendar", "update_calendar_list_entry", _update_entry, allow_retry=False
    )


@mcp.tool()
async def calendar_delete_calendar_list_entry(calendar_id: str, confirm: bool = False) -> str:
    """Remove a calendar from the authenticated user's CalendarList."""

    def _delete_entry():
        if not calendar_id:
            raise ValueError("calendar_id cannot be empty")
        _require_confirm("remove a calendar from CalendarList", confirm)
        service, cached = client.get_service("calendar", "v3")
        service.calendarList().delete(calendarId=calendar_id).execute()
        return {"calendar_id": calendar_id, "removed": True}, {"cached_service": cached}

    return await run_tool(
        "calendar", "delete_calendar_list_entry", _delete_entry, allow_retry=False
    )


@mcp.tool()
async def calendar_update_calendar(
    calendar_id: str,
    calendar_patch: dict[str, Any],
    confirm: bool = False,
) -> str:
    """Patch calendar metadata."""

    def _update_calendar():
        if not calendar_id:
            raise ValueError("calendar_id cannot be empty")
        if not calendar_patch:
            raise ValueError("calendar_patch cannot be empty")
        _ensure_confirmed("update calendar metadata", confirm)
        service, cached = client.get_service("calendar", "v3")
        request = service.calendars().patch(calendarId=calendar_id, body=calendar_patch)
        return request.execute(), {"cached_service": cached}

    return await run_tool("calendar", "update_calendar", _update_calendar, allow_retry=False)


@mcp.tool()
async def calendar_clear_calendar(calendar_id: str, confirm: bool = False) -> str:
    """Clear all events from a primary calendar."""

    def _clear_calendar():
        if not calendar_id:
            raise ValueError("calendar_id cannot be empty")
        _require_confirm("clear all events from a calendar", confirm)
        service, cached = client.get_service("calendar", "v3")
        service.calendars().clear(calendarId=calendar_id).execute()
        return {"calendar_id": calendar_id, "cleared": True}, {"cached_service": cached}

    return await run_tool("calendar", "clear_calendar", _clear_calendar, allow_retry=False)


@mcp.tool()
async def calendar_list_event_instances(
    calendar_id: str,
    event_id: str,
    time_min: str = "",
    time_max: str = "",
    max_results: int = 100,
    page_token: str = "",
) -> str:
    """List instances of a recurring calendar event."""

    def _list_instances():
        if not calendar_id or not event_id:
            raise ValueError("calendar_id and event_id are required")
        service, cached = client.get_service("calendar", "v3")
        data = (
            service.events()
            .instances(
                calendarId=calendar_id,
                eventId=event_id,
                timeMin=time_min or None,
                timeMax=time_max or None,
                maxResults=_clamp_int(max_results, minimum=1, maximum=2500),
                pageToken=page_token or None,
            )
            .execute()
        )
        return _attach_page_meta(data, cached)

    return await run_tool("calendar", "list_event_instances", _list_instances, allow_retry=True)


@mcp.tool()
async def calendar_move_event(
    source_calendar_id: str,
    destination_calendar_id: str,
    event_id: str,
    send_updates: str = "all",
    confirm: bool = False,
) -> str:
    """Move an event to another calendar."""

    def _move_event():
        if not source_calendar_id or not destination_calendar_id or not event_id:
            raise ValueError(
                "source_calendar_id, destination_calendar_id, and event_id are required"
            )
        _require_confirm("move a calendar event", confirm)
        service, cached = client.get_service("calendar", "v3")
        request = service.events().move(
            calendarId=source_calendar_id,
            eventId=event_id,
            destination=destination_calendar_id,
            sendUpdates=send_updates or None,
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool("calendar", "move_event", _move_event, allow_retry=False)


@mcp.tool()
async def calendar_import_event(
    calendar_id: str, event_body: dict[str, Any], confirm: bool = False
) -> str:
    """Import an event without sending notifications."""

    def _import_event():
        if not calendar_id:
            raise ValueError("calendar_id cannot be empty")
        if not event_body:
            raise ValueError("event_body cannot be empty")
        _require_confirm("import a calendar event", confirm)
        service, cached = client.get_service("calendar", "v3")
        request = service.events().import_(calendarId=calendar_id, body=event_body)
        return request.execute(), {"cached_service": cached}

    return await run_tool("calendar", "import_event", _import_event, allow_retry=False)


@mcp.tool()
async def calendar_replace_event(
    calendar_id: str,
    event_id: str,
    event_body: dict[str, Any],
    send_updates: str = "all",
    confirm: bool = False,
) -> str:
    """Replace a calendar event with a full event body."""

    def _replace_event():
        if not calendar_id or not event_id:
            raise ValueError("calendar_id and event_id are required")
        if not event_body:
            raise ValueError("event_body cannot be empty")
        _require_confirm("replace a calendar event", confirm)
        service, cached = client.get_service("calendar", "v3")
        request = service.events().update(
            calendarId=calendar_id,
            eventId=event_id,
            body=event_body,
            sendUpdates=send_updates or None,
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool("calendar", "replace_event", _replace_event, allow_retry=False)


@mcp.tool()
async def calendar_list_acl(calendar_id: str, page_token: str = "") -> str:
    """List Calendar ACL rules."""

    def _list_acl():
        if not calendar_id:
            raise ValueError("calendar_id cannot be empty")
        service, cached = client.get_service("calendar", "v3")
        data = service.acl().list(calendarId=calendar_id, pageToken=page_token or None).execute()
        return _attach_page_meta(data, cached)

    return await run_tool("calendar", "list_acl", _list_acl, allow_retry=True)


@mcp.tool()
async def calendar_get_acl(calendar_id: str, rule_id: str) -> str:
    """Get one Calendar ACL rule."""

    def _get_acl():
        if not calendar_id or not rule_id:
            raise ValueError("calendar_id and rule_id are required")
        service, cached = client.get_service("calendar", "v3")
        return service.acl().get(calendarId=calendar_id, ruleId=rule_id).execute(), {
            "cached_service": cached
        }

    return await run_tool("calendar", "get_acl", _get_acl, allow_retry=True)


@mcp.tool()
async def calendar_upsert_acl(
    calendar_id: str,
    rule_body: dict[str, Any],
    rule_id: str = "",
    confirm: bool = False,
) -> str:
    """Create or patch a Calendar ACL rule."""

    def _upsert_acl():
        if not calendar_id:
            raise ValueError("calendar_id cannot be empty")
        if not rule_body:
            raise ValueError("rule_body cannot be empty")
        _require_confirm("change Calendar sharing ACL", confirm)
        service, cached = client.get_service("calendar", "v3")
        if rule_id:
            request = service.acl().patch(calendarId=calendar_id, ruleId=rule_id, body=rule_body)
        else:
            request = service.acl().insert(calendarId=calendar_id, body=rule_body)
        return request.execute(), {"cached_service": cached}

    return await run_tool("calendar", "upsert_acl", _upsert_acl, allow_retry=False)


@mcp.tool()
async def calendar_delete_acl(calendar_id: str, rule_id: str, confirm: bool = False) -> str:
    """Delete a Calendar ACL rule."""

    def _delete_acl():
        if not calendar_id or not rule_id:
            raise ValueError("calendar_id and rule_id are required")
        _require_confirm("delete Calendar sharing ACL", confirm)
        service, cached = client.get_service("calendar", "v3")
        service.acl().delete(calendarId=calendar_id, ruleId=rule_id).execute()
        return {"calendar_id": calendar_id, "rule_id": rule_id, "deleted": True}, {
            "cached_service": cached
        }

    return await run_tool("calendar", "delete_acl", _delete_acl, allow_retry=False)


@mcp.tool()
async def youtube_search(
    query: str,
    part: str = "snippet",
    max_results: int = 10,
    order: str = "relevance",
    type: str = "",
    page_token: str = "",
) -> str:
    """Search YouTube videos, channels, or playlists."""

    def _search():
        if not query:
            raise ValueError("query cannot be empty")
        service, cached = client.get_service("youtube", "v3")
        data = (
            service.search()
            .list(
                q=query,
                part=part,
                maxResults=_clamp_int(max_results, minimum=1, maximum=50),
                order=order or None,
                type=type or None,
                pageToken=page_token or None,
            )
            .execute()
        )
        return _attach_page_meta(data, cached)

    return await run_tool("youtube", "search", _search, allow_retry=True)


@mcp.tool()
async def youtube_list_channels(
    part: str = "snippet,statistics,contentDetails",
    mine: bool = True,
    channel_ids: list[str] | None = None,
    for_username: str = "",
    max_results: int = 10,
    page_token: str = "",
) -> str:
    """List YouTube channels by authenticated user, ID, or username."""

    def _list_channels():
        service, cached = client.get_service("youtube", "v3")
        data = (
            service.channels()
            .list(
                part=part,
                mine=mine if not channel_ids and not for_username else None,
                id=",".join(channel_ids or []) or None,
                forUsername=for_username or None,
                maxResults=_clamp_int(max_results, minimum=1, maximum=50),
                pageToken=page_token or None,
            )
            .execute()
        )
        return _attach_page_meta(data, cached)

    return await run_tool("youtube", "list_channels", _list_channels, allow_retry=True)


@mcp.tool()
async def youtube_list_videos(
    video_ids: list[str],
    part: str = "snippet,statistics,contentDetails,status",
    max_results: int = 50,
) -> str:
    """List YouTube video metadata by video IDs."""

    def _list_videos():
        ids = [video_id for video_id in (video_ids or []) if video_id]
        if not ids:
            raise ValueError("video_ids cannot be empty")
        service, cached = client.get_service("youtube", "v3")
        data = (
            service.videos()
            .list(
                part=part,
                id=",".join(ids[:50]),
                maxResults=_clamp_int(max_results, minimum=1, maximum=50),
            )
            .execute()
        )
        return data, {"cached_service": cached}

    return await run_tool("youtube", "list_videos", _list_videos, allow_retry=True)


@mcp.tool()
async def youtube_list_playlists(
    part: str = "snippet,contentDetails,status",
    mine: bool = True,
    channel_id: str = "",
    max_results: int = 25,
    page_token: str = "",
) -> str:
    """List YouTube playlists."""

    def _list_playlists():
        service, cached = client.get_service("youtube", "v3")
        data = (
            service.playlists()
            .list(
                part=part,
                mine=mine if not channel_id else None,
                channelId=channel_id or None,
                maxResults=_clamp_int(max_results, minimum=1, maximum=50),
                pageToken=page_token or None,
            )
            .execute()
        )
        return _attach_page_meta(data, cached)

    return await run_tool("youtube", "list_playlists", _list_playlists, allow_retry=True)


@mcp.tool()
async def youtube_list_playlist_items(
    playlist_id: str,
    part: str = "snippet,contentDetails,status",
    max_results: int = 25,
    page_token: str = "",
) -> str:
    """List items in a YouTube playlist."""

    def _list_playlist_items():
        if not playlist_id:
            raise ValueError("playlist_id cannot be empty")
        service, cached = client.get_service("youtube", "v3")
        data = (
            service.playlistItems()
            .list(
                playlistId=playlist_id,
                part=part,
                maxResults=_clamp_int(max_results, minimum=1, maximum=50),
                pageToken=page_token or None,
            )
            .execute()
        )
        return _attach_page_meta(data, cached)

    return await run_tool("youtube", "list_playlist_items", _list_playlist_items, allow_retry=True)


@mcp.tool()
async def youtube_list_comment_threads(
    part: str = "snippet,replies",
    video_id: str = "",
    channel_id: str = "",
    max_results: int = 20,
    page_token: str = "",
) -> str:
    """List YouTube comment threads for a video or channel."""

    def _list_comment_threads():
        if not video_id and not channel_id:
            raise ValueError("video_id or channel_id is required")
        service, cached = client.get_service("youtube", "v3")
        data = (
            service.commentThreads()
            .list(
                part=part,
                videoId=video_id or None,
                channelId=channel_id or None,
                maxResults=_clamp_int(max_results, minimum=1, maximum=100),
                pageToken=page_token or None,
            )
            .execute()
        )
        return _attach_page_meta(data, cached)

    return await run_tool(
        "youtube", "list_comment_threads", _list_comment_threads, allow_retry=True
    )


@mcp.tool()
async def analytics_run_report(property_id: str, report_request: dict[str, Any]) -> str:
    """Run a Google Analytics Data API report."""

    def _run_report():
        if not property_id:
            raise ValueError("property_id cannot be empty")
        if not report_request:
            raise ValueError("report_request cannot be empty")
        url = f"https://analyticsdata.googleapis.com/v1beta/properties/{property_id}:runReport"
        return _google_json_request("POST", url, json_body=report_request)

    return await run_tool("analytics", "run_report", _run_report, allow_retry=True)


@mcp.tool()
async def analytics_batch_run_reports(property_id: str, requests: list[dict[str, Any]]) -> str:
    """Run multiple Google Analytics Data API reports."""

    def _batch_run_reports():
        if not property_id:
            raise ValueError("property_id cannot be empty")
        if not requests:
            raise ValueError("requests cannot be empty")
        url = (
            f"https://analyticsdata.googleapis.com/v1beta/properties/{property_id}:batchRunReports"
        )
        return _google_json_request("POST", url, json_body={"requests": requests})

    return await run_tool("analytics", "batch_run_reports", _batch_run_reports, allow_retry=True)


@mcp.tool()
async def analytics_run_realtime_report(property_id: str, report_request: dict[str, Any]) -> str:
    """Run a Google Analytics realtime report."""

    def _run_realtime_report():
        if not property_id:
            raise ValueError("property_id cannot be empty")
        if not report_request:
            raise ValueError("report_request cannot be empty")
        url = f"https://analyticsdata.googleapis.com/v1beta/properties/{property_id}:runRealtimeReport"
        return _google_json_request("POST", url, json_body=report_request)

    return await run_tool(
        "analytics", "run_realtime_report", _run_realtime_report, allow_retry=True
    )


def _compact_analytics_metadata(
    metadata: dict[str, Any],
    *,
    max_items_per_kind: int,
    query: str = "",
    category: str = "",
) -> dict[str, Any]:
    limit = _clamp_int(max_items_per_kind, minimum=1, maximum=200)
    query_text = query.strip().lower()
    category_text = category.strip().lower()

    def _matches(item: dict[str, Any]) -> bool:
        if category_text and category_text not in str(item.get("category", "")).lower():
            return False
        if not query_text:
            return True
        haystack = " ".join(
            str(item.get(key, ""))
            for key in ("apiName", "uiName", "description", "category", "type")
        ).lower()
        return query_text in haystack

    def _summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
        filtered = [item for item in items if _matches(item)]
        compact_items = [
            {
                "apiName": item.get("apiName"),
                "uiName": item.get("uiName"),
                "category": item.get("category"),
                "type": item.get("type"),
                "description": _clip_string(item.get("description"), 220),
                **(
                    {"deprecatedApiNames": item.get("deprecatedApiNames")}
                    if item.get("deprecatedApiNames")
                    else {}
                ),
            }
            for item in filtered[:limit]
        ]
        return {
            "total": len(items),
            "matched": len(filtered),
            "returned": len(compact_items),
            "items": compact_items,
        }

    dimensions = metadata.get("dimensions", []) or []
    metrics = metadata.get("metrics", []) or []
    return {
        "name": metadata.get("name"),
        "filters": {
            "query": query,
            "category": category,
            "max_items_per_kind": limit,
        },
        "dimensions": _summarize(dimensions),
        "metrics": _summarize(metrics),
    }


@mcp.tool()
async def analytics_get_metadata(
    property_id: str,
    max_items_per_kind: int = 25,
    query: str = "",
    category: str = "",
    include_full: bool = False,
) -> str:
    """Get compact Google Analytics Data API metadata for a property."""

    def _get_metadata():
        if not property_id:
            raise ValueError("property_id cannot be empty")
        url = f"https://analyticsdata.googleapis.com/v1beta/properties/{property_id}/metadata"
        payload = _google_json_request("GET", url)
        if include_full:
            return payload
        metadata = payload.get("json", {}) if isinstance(payload, dict) else {}
        return {
            "status": payload.get("status"),
            "json": _compact_analytics_metadata(
                metadata,
                max_items_per_kind=max_items_per_kind,
                query=query,
                category=category,
            ),
        }

    return await run_tool("analytics", "get_metadata", _get_metadata, allow_retry=True)


@mcp.tool()
async def searchconsole_list_sites() -> str:
    """List Search Console sites available to the authenticated user."""

    def _list_sites():
        service, cached = client.get_service("searchconsole", "v1")
        return service.sites().list().execute(), {"cached_service": cached}

    return await run_tool("searchconsole", "list_sites", _list_sites, allow_retry=True)


@mcp.tool()
async def searchconsole_query_search_analytics(site_url: str, request_body: dict[str, Any]) -> str:
    """Query Search Console search analytics."""

    def _query_search_analytics():
        if not site_url:
            raise ValueError("site_url cannot be empty")
        if not request_body:
            raise ValueError("request_body cannot be empty")
        service, cached = client.get_service("searchconsole", "v1")
        request = service.searchanalytics().query(siteUrl=site_url, body=request_body)
        return request.execute(), {"cached_service": cached}

    return await run_tool(
        "searchconsole", "query_search_analytics", _query_search_analytics, allow_retry=True
    )


@mcp.tool()
async def searchconsole_inspect_url(
    site_url: str, inspection_url: str, language_code: str = "en-US"
) -> str:
    """Inspect one URL with Search Console URL Inspection API."""

    def _inspect_url():
        if not site_url or not inspection_url:
            raise ValueError("site_url and inspection_url are required")
        service, cached = client.get_service("searchconsole", "v1")
        request = (
            service.urlInspection()
            .index()
            .inspect(
                body={
                    "siteUrl": site_url,
                    "inspectionUrl": inspection_url,
                    "languageCode": language_code,
                }
            )
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool("searchconsole", "inspect_url", _inspect_url, allow_retry=True)


@mcp.tool()
async def searchconsole_list_sitemaps(site_url: str) -> str:
    """List Search Console sitemaps for a site."""

    def _list_sitemaps():
        if not site_url:
            raise ValueError("site_url cannot be empty")
        service, cached = client.get_service("searchconsole", "v1")
        return service.sitemaps().list(siteUrl=site_url).execute(), {"cached_service": cached}

    return await run_tool("searchconsole", "list_sitemaps", _list_sitemaps, allow_retry=True)


@mcp.tool()
async def business_profile_list_accounts() -> str:
    """List Google Business Profile accounts."""

    def _list_accounts():
        service, cached = client.get_service("mybusinessaccountmanagement", "v1")
        return service.accounts().list().execute(), {"cached_service": cached}

    return await run_tool("business_profile", "list_accounts", _list_accounts, allow_retry=True)


@mcp.tool()
async def business_profile_list_locations(
    account_name: str,
    read_mask: str = "name,title,storefrontAddress,phoneNumbers,websiteUri,metadata,categories",
    page_size: int = 50,
    page_token: str = "",
) -> str:
    """List Google Business Profile locations for an account."""

    def _list_locations():
        if not account_name:
            raise ValueError("account_name cannot be empty, for example accounts/123")
        service, cached = client.get_service("mybusinessbusinessinformation", "v1")
        data = (
            service.accounts()
            .locations()
            .list(
                parent=account_name,
                readMask=read_mask,
                pageSize=_clamp_int(page_size, minimum=1, maximum=100),
                pageToken=page_token or None,
            )
            .execute()
        )
        return _attach_page_meta(data, cached)

    return await run_tool("business_profile", "list_locations", _list_locations, allow_retry=True)


@mcp.tool()
async def business_profile_get_location(
    location_name: str,
    read_mask: str = "name,title,storefrontAddress,phoneNumbers,websiteUri,metadata,categories",
) -> str:
    """Get one Google Business Profile location."""

    def _get_location():
        if not location_name:
            raise ValueError("location_name cannot be empty, for example locations/123")
        service, cached = client.get_service("mybusinessbusinessinformation", "v1")
        data = service.locations().get(name=location_name, readMask=read_mask).execute()
        return data, {"cached_service": cached}

    return await run_tool("business_profile", "get_location", _get_location, allow_retry=True)


@mcp.tool()
async def business_profile_fetch_performance(
    location_name: str,
    daily_metrics: list[str],
    start_date: dict[str, int],
    end_date: dict[str, int],
) -> str:
    """Fetch Google Business Profile daily performance metrics."""

    def _fetch_performance():
        if not location_name:
            raise ValueError("location_name cannot be empty, for example locations/123")
        if not daily_metrics:
            raise ValueError("daily_metrics cannot be empty")
        service, cached = client.get_service("businessprofileperformance", "v1")
        request = service.locations().fetchMultiDailyMetricsTimeSeries(
            location=location_name,
            dailyMetrics=daily_metrics,
            dailyRange_startDate_year=start_date.get("year"),
            dailyRange_startDate_month=start_date.get("month"),
            dailyRange_startDate_day=start_date.get("day"),
            dailyRange_endDate_year=end_date.get("year"),
            dailyRange_endDate_month=end_date.get("month"),
            dailyRange_endDate_day=end_date.get("day"),
        )
        return request.execute(), {"cached_service": cached}

    return await run_tool(
        "business_profile", "fetch_performance", _fetch_performance, allow_retry=True
    )


@mcp.tool()
async def maps_geocode(
    address: str,
    language: str = "en",
    region: str = "",
    confirm: bool = False,
) -> str:
    """Geocode an address with Google Maps Geocoding API."""

    def _geocode():
        _require_confirm("run a billable Google Maps geocoding request", confirm)
        if not address:
            raise ValueError("address cannot be empty")
        return _maps_request(
            "GET",
            "https://maps.googleapis.com/maps/api/geocode/json",
            params={"address": address, "language": language, "region": region or None},
            api_key_location="query",
        )

    return await run_tool("maps", "geocode", _geocode, allow_retry=False)


@mcp.tool()
async def maps_reverse_geocode(
    lat: float,
    lng: float,
    language: str = "en",
    confirm: bool = False,
) -> str:
    """Reverse geocode latitude/longitude with Google Maps."""

    def _reverse_geocode():
        _require_confirm("run a billable Google Maps reverse-geocoding request", confirm)
        return _maps_request(
            "GET",
            "https://maps.googleapis.com/maps/api/geocode/json",
            params={"latlng": f"{lat},{lng}", "language": language},
            api_key_location="query",
        )

    return await run_tool("maps", "reverse_geocode", _reverse_geocode, allow_retry=False)


@mcp.tool()
async def maps_place_text_search(
    query: str,
    included_type: str = "",
    max_result_count: int = 10,
    confirm: bool = False,
) -> str:
    """Search Google Places with text search."""

    def _place_text_search():
        _require_confirm("run a billable Google Maps place search", confirm)
        if not query:
            raise ValueError("query cannot be empty")
        body: dict[str, Any] = {
            "textQuery": query,
            "maxResultCount": _clamp_int(max_result_count, minimum=1, maximum=20),
        }
        if included_type:
            body["includedType"] = included_type
        return _maps_request(
            "POST",
            "https://places.googleapis.com/v1/places:searchText",
            json_body=body,
            headers={
                "X-Goog-FieldMask": "places.id,places.displayName,places.formattedAddress,places.location,places.rating,places.userRatingCount"
            },
        )

    return await run_tool("maps", "place_text_search", _place_text_search, allow_retry=False)


@mcp.tool()
async def maps_place_details(
    place_id: str,
    field_mask: str = "id,displayName,formattedAddress,location,rating,userRatingCount,websiteUri,nationalPhoneNumber",
    confirm: bool = False,
) -> str:
    """Get Google Places details."""

    def _place_details():
        _require_confirm("run a billable Google Maps place-details request", confirm)
        if not place_id:
            raise ValueError("place_id cannot be empty")
        return _maps_request(
            "GET",
            f"https://places.googleapis.com/v1/places/{place_id}",
            headers={"X-Goog-FieldMask": field_mask},
        )

    return await run_tool("maps", "place_details", _place_details, allow_retry=False)


@mcp.tool()
async def maps_compute_routes(
    route_request: dict[str, Any],
    confirm: bool = False,
) -> str:
    """Compute routes with Google Maps Routes API."""

    def _compute_routes():
        _require_confirm("run a billable Google Maps routing request", confirm)
        if not route_request:
            raise ValueError("route_request cannot be empty")
        return _maps_request(
            "POST",
            "https://routes.googleapis.com/directions/v2:computeRoutes",
            json_body=route_request,
            headers={
                "X-Goog-FieldMask": "routes.duration,routes.distanceMeters,routes.polyline.encodedPolyline,routes.legs"
            },
        )

    return await run_tool("maps", "compute_routes", _compute_routes, allow_retry=False)


@mcp.tool()
async def merchant_list_products(
    merchant_id: str, max_results: int = 50, page_token: str = ""
) -> str:
    """List Merchant Center products with Content API for Shopping."""

    def _list_products():
        if not merchant_id:
            raise ValueError("merchant_id cannot be empty")
        service, cached = client.get_service("content", "v2.1")
        data = (
            service.products()
            .list(
                merchantId=merchant_id,
                maxResults=_clamp_int(max_results, minimum=1, maximum=250),
                pageToken=page_token or None,
            )
            .execute()
        )
        return _attach_page_meta(data, cached)

    return await run_tool("merchant", "list_products", _list_products, allow_retry=True)


@mcp.tool()
async def merchant_get_product(merchant_id: str, product_id: str) -> str:
    """Get one Merchant Center product."""

    def _get_product():
        if not merchant_id or not product_id:
            raise ValueError("merchant_id and product_id are required")
        service, cached = client.get_service("content", "v2.1")
        data = service.products().get(merchantId=merchant_id, productId=product_id).execute()
        return data, {"cached_service": cached}

    return await run_tool("merchant", "get_product", _get_product, allow_retry=True)


@mcp.tool()
async def adsense_list_accounts(page_size: int = 50, page_token: str = "") -> str:
    """List Google AdSense accounts."""

    def _list_accounts():
        service, cached = client.get_service("adsense", "v2")
        data = (
            service.accounts()
            .list(
                pageSize=_clamp_int(page_size, minimum=1, maximum=100),
                pageToken=page_token or None,
            )
            .execute()
        )
        return _attach_page_meta(data, cached)

    return await run_tool("adsense", "list_accounts", _list_accounts, allow_retry=True)


@mcp.tool()
async def adsense_generate_report(account_name: str, report_request: dict[str, Any]) -> str:
    """Generate an AdSense report."""

    def _generate_report():
        if not account_name:
            raise ValueError("account_name cannot be empty, for example accounts/pub-123")
        if not report_request:
            raise ValueError("report_request cannot be empty")
        service, cached = client.get_service("adsense", "v2")
        data = (
            service.accounts().reports().generate(parent=account_name, **report_request).execute()
        )
        return data, {"cached_service": cached}

    return await run_tool("adsense", "generate_report", _generate_report, allow_retry=True)


@lru_cache(maxsize=1)
def _current_tool_manifest() -> dict[str, Any]:
    return build_tool_manifest(_tool_registry())


@mcp.tool()
async def check_configuration() -> str:
    """Check safe Google MCP and current-request configuration readiness."""

    def _check_configuration():
        headers = ACTIVE_REQUEST_HEADERS.get() or {}
        provider_headers = (
            MCP_GOOGLE_CLIENT_ID_HEADER,
            MCP_GOOGLE_CLIENT_SECRET_HEADER,
            MCP_GOOGLE_REFRESH_TOKEN_HEADER,
        )
        missing = [name for name in provider_headers if not headers.get(name)]
        service_auth_configured = (MCP_MODE == "portal" and len(MCP_PORTAL_GRANT_TOKEN) >= 32) or (
            MCP_MODE == "standalone" and len(MCP_ACCESS_TOKEN) >= 32
        )
        return {
            "configured": service_auth_configured,
            "mode": MCP_MODE,
            "portalGrantRequired": MCP_MODE == "portal",
            "portalGateConfigured": len(MCP_PORTAL_GRANT_TOKEN) >= 32,
            "standaloneAccessTokenConfigured": len(MCP_ACCESS_TOKEN) >= 32,
            "providerCredentialsRequiredForProviderTools": True,
            "providerReadyForCurrentRequest": not missing,
            "missingProviderHeaders": missing,
            "mapsKeyReadyForCurrentRequest": bool(
                headers.get(MCP_GOOGLE_MAPS_API_KEY_HEADER)
                or (not MCP_DISABLE_DEFAULT_GOOGLE_FALLBACK and GOOGLE_MAPS_API_KEY)
            ),
            "catalogVersion": CATALOG_VERSION,
            "buildSha": _current_tool_manifest()["buildSha"],
        }

    return await run_tool("mcp", "check_configuration", _check_configuration, allow_retry=False)


@mcp.tool()
async def list_capabilities(include_descriptors: bool = False) -> str:
    """Return Google ToolManifest counts or every complete descriptor."""

    manifest = copy.deepcopy(_current_tool_manifest())
    if not include_descriptors:
        manifest["tools"] = []
    return _bounded_json_dumps(manifest)


@mcp.tool()
async def get_endpoint_coverage(
    category: str = "",
    status: str = "",
    limit: int = 100,
) -> str:
    """Return bounded Google endpoint coverage without contacting Google."""

    def _coverage():
        category_filter = category.strip().lower()
        status_filter = status.strip().lower()
        row_limit = _clamp_int(limit, minimum=1, maximum=500)
        rows = []
        for row in ENDPOINT_COVERAGE:
            api = str(row.get("api", "")).lower()
            resource = str(row.get("resource", "")).lower()
            row_status = str(row.get("status", "")).lower()
            normalized_status = "missing" if row_status == "partially_implemented" else row_status
            if category_filter and category_filter not in {api, resource}:
                if category_filter not in api and category_filter not in resource:
                    continue
            if status_filter and status_filter not in {
                row_status,
                normalized_status,
            }:
                continue
            rows.append(copy.deepcopy(row))
            if len(rows) >= row_limit:
                break
        return {
            "source": "Official Google REST discovery documents; see docs/endpoint-coverage.md.",
            "retrieved": "2026-04-29",
            "filters": {
                "category": category or None,
                "status": status or None,
            },
            "returned": len(rows),
            "rows": rows,
        }

    return await run_tool("mcp", "get_endpoint_coverage", _coverage, allow_retry=False)


@mcp.tool()
async def get_tool_usage(tool_name: str = "") -> str:
    """Return one complete lossless Google ToolManifest descriptor."""

    def _usage():
        if not tool_name.strip():
            raise ValueError("tool_name is required")
        descriptor = resolve_descriptor(_current_tool_manifest(), tool_name)
        if descriptor is None:
            raise ValueError("Unknown Google tool identity.")
        return {"descriptor": copy.deepcopy(descriptor)}

    return await run_tool("mcp", "get_tool_usage", _usage, allow_retry=False)


@mcp.tool()
async def find_tools(
    query: str,
    category: str = "",
    risk: str = "",
    include_legacy: bool = False,
    limit: int = 8,
) -> str:
    """Rank Google tools with deterministic punctuation-normalized search."""

    def _find_tools():
        matches = search_manifest(
            _current_tool_manifest(),
            query=query,
            category=category,
            risk=risk,
            include_legacy=include_legacy,
            limit=limit,
        )
        return {
            "query": query,
            "filters": {
                "category": category or None,
                "risk": risk or None,
                "includeLegacy": include_legacy,
            },
            "matches": matches,
            "returned": len(matches),
        }

    return await run_tool("mcp", "find_tools", _find_tools, allow_retry=False)


@mcp.tool()
async def google_mcp_welcome() -> str:
    """Show Google MCP navigation, setup requirements, and safe starting points."""

    def _welcome():
        return {
            "service": "google-mcp",
            "classification": "live_mcp",
            "framework": "FastMCP",
            "transport": "streamable_http",
            "tool_count": registered_tool_count(),
            "access": {
                "mode": MCP_MODE,
                "service_auth_headers": _service_auth_required_headers(),
                "service_auth_configured": (
                    len(MCP_PORTAL_GRANT_TOKEN) >= 32
                    if MCP_MODE == "portal"
                    else len(MCP_ACCESS_TOKEN) >= 32
                ),
            },
            "required_headers": [
                *_service_auth_required_headers(),
                MCP_GOOGLE_CLIENT_ID_HEADER,
                MCP_GOOGLE_CLIENT_SECRET_HEADER,
                MCP_GOOGLE_REFRESH_TOKEN_HEADER,
            ],
            "optional_headers": [
                MCP_GOOGLE_MAPS_API_KEY_HEADER,
            ],
            "recommended_start": [
                "google_mcp_list_capabilities",
                "google_mcp_get_endpoint_coverage",
                "mcp_health_check",
            ],
            "safety": {
                "read_tools": sorted(READ_ONLY_TOOLS | NAVIGATION_TOOLS),
                "write_tools": sorted(WRITE_TOOLS),
                "destructive_tools": sorted(DESTRUCTIVE_TOOLS),
                "send_tools_need_explicit_user_approval": [
                    "gmail_send_message",
                    "gmail_send_raw_message",
                    "gmail_send_draft",
                ],
            },
        }

    return await run_tool("mcp", "welcome", _welcome, allow_retry=False)


@mcp.tool()
async def google_mcp_list_capabilities(category: str = "") -> str:
    """List provider-native Google MCP categories and tool risk groups."""

    def _list_capabilities():
        category_filter = category.strip().lower()
        groups = []
        for group in CAPABILITY_GROUPS:
            if category_filter and category_filter not in group["category"].lower():
                continue
            groups.append(
                {
                    "category": group["category"],
                    "read": group["read"],
                    "write": group["write"],
                    "destructive": group["destructive"],
                }
            )
        return {
            "groups": groups,
            "tool_count": registered_tool_count(),
            "category_filter": category or None,
            "raw_catalog_escape_hatch": "tools/list through MCP, or google_mcp_get_tool_usage for one tool.",
        }

    return await run_tool("mcp", "list_capabilities", _list_capabilities, allow_retry=False)


@mcp.tool()
async def google_mcp_get_endpoint_coverage(
    api: str = "",
    resource: str = "",
    status: str = "",
) -> str:
    """Return the compact Google REST endpoint coverage matrix."""

    def _coverage():
        api_filter = api.strip().lower()
        resource_filter = resource.strip().lower()
        status_filter = status.strip().lower()
        rows = []
        for row in ENDPOINT_COVERAGE:
            row_status = row["status"]
            normalized_status = "missing" if row_status == "partially_implemented" else row_status
            if api_filter and api_filter != row["api"]:
                continue
            if resource_filter and resource_filter not in row["resource"].lower():
                continue
            if status_filter and status_filter not in {row_status, normalized_status}:
                continue
            rows.append(row)
        return {
            "source": "Official Google REST discovery documents; see docs/endpoint-coverage.md.",
            "retrieved": "2026-04-29",
            "filters": {
                "api": api or None,
                "resource": resource or None,
                "status": status or None,
            },
            "rows": rows,
        }

    return await run_tool("mcp", "get_endpoint_coverage", _coverage, allow_retry=False)


@mcp.tool()
async def google_mcp_get_tool_usage(tool_name: str = "") -> str:
    """Describe usage, side effects, and related tools for one Google MCP tool."""

    def _usage():
        name = tool_name.strip()
        if not name:
            return {
                "message": "Provide tool_name for detailed usage.",
                "available_tools": sorted(_tool_registry().keys()),
            }
        if name not in _tool_registry():
            raise ValueError(f"Unknown tool_name: {name}")

        group_matches = [
            group["category"]
            for group in CAPABILITY_GROUPS
            if name in group["read"] or name in group["write"] or name in group["destructive"]
        ]
        if name in READ_ONLY_TOOLS or name in NAVIGATION_TOOLS:
            risk = "read"
        elif name in DESTRUCTIVE_TOOLS:
            risk = "destructive"
        else:
            risk = "write"

        return {
            "tool_name": name,
            "description": TOOL_DESCRIPTIONS.get(name, ""),
            "risk": risk,
            "annotations": _annotation_for_tool(name).model_dump(exclude_none=True),
            "categories": group_matches,
            "parameters": _tool_registry()[name].parameters.get("properties", {}),
            "related_tools": [
                tool
                for group in CAPABILITY_GROUPS
                if group["category"] in group_matches
                for tool in group["read"] + group["write"] + group["destructive"]
                if tool != name
            ],
        }

    return await run_tool("mcp", "get_tool_usage", _usage, allow_retry=False)


@mcp.tool()
async def mcp_health_check(
    run_checks: bool = False,
    warm_all: bool = False,
    doc_id: str = "",
    sheet_id: str = "",
    slide_id: str = "",
) -> str:
    """Report privacy-safe local health plus explicitly requested provider checks."""

    def _health_check():
        services = (
            ("drive", "v3"),
            ("docs", "v1"),
            ("sheets", "v4"),
            ("slides", "v1"),
            ("gmail", "v1"),
            ("calendar", "v3"),
        )

        def cache_snapshot() -> dict[str, bool]:
            snapshot = {name: client.is_service_cached(name, version) for name, version in services}
            snapshot["session"] = client.is_session_cached()
            return snapshot

        cache_before = cache_snapshot()
        health: dict[str, Any] = {
            "server_instance_id": SERVER_INSTANCE_ID,
            "server_uptime_ms": round((time.monotonic() - SERVER_START_MONO) * 1000, 2),
            "server_version": MCP_SERVER_VERSION,
            "build_sha": MCP_BUILD_SHA,
            "source_fingerprint": MCP_SOURCE_FINGERPRINT,
            "image_reference": MCP_IMAGE_REFERENCE,
            "mode": MCP_MODE,
            "provider_checks_requested": bool(run_checks),
            "provider_warmup_requested": bool(warm_all),
            "provider_credentials_loaded": False,
            "configured_scope_count": len(SCOPES),
            "cache_before": cache_before,
            "cache_after": cache_before,
            "warmup": {},
            "checks": {},
        }
        if not run_checks and not warm_all:
            return health

        creds = client._load_credentials()
        health["provider_credentials_loaded"] = True
        health["credential_valid"] = bool(getattr(creds, "valid", False))
        health["credential_scope_count"] = len(_scope_list(getattr(creds, "scopes", None)))
        health["granted_scope_count"] = len(_scope_list(getattr(creds, "granted_scopes", None)))
        checks: dict[str, Any] = health["checks"]

        def has_scope(fragment: str) -> bool:
            return any(fragment in scope for scope in SCOPES)

        def record_check(name: str, func, skip_reason: str | None = None) -> None:
            if skip_reason:
                checks[name] = {"ok": None, "skipped": True, "reason": skip_reason}
                return
            try:
                cached = bool(func())
                checks[name] = {"ok": True, "cached_service": cached}
            except Exception as exc:
                checks[name] = {"ok": False, "error": _classify_error(exc)}

        warmup: dict[str, Any] = health["warmup"]
        if run_checks or warm_all:
            _, cached_session = client.get_session()
            warmup["session"] = {
                "was_cached": cached_session,
                "cached_session": True,
                "warmed_now": not cached_session,
            }
        if warm_all:
            for api_name, api_version in services:
                _, cached = client.get_service(api_name, api_version)
                warmup[api_name] = {
                    "was_cached": cached,
                    "cached_service": True,
                    "warmed_now": not cached,
                }

        if run_checks and not has_scope("drive"):
            record_check("drive", lambda: {}, "missing_scope")
        elif run_checks:

            def _drive_check():
                service, cached = client.get_service("drive", "v3")
                service.about().get(fields="kind").execute()
                return cached

            record_check("drive", _drive_check)

        if run_checks and not has_scope("gmail"):
            record_check("gmail", lambda: {}, "missing_scope")
        elif run_checks:

            def _gmail_check():
                service, cached = client.get_service("gmail", "v1")
                service.users().getProfile(userId="me").execute()
                return cached

            record_check("gmail", _gmail_check)

        if run_checks and not has_scope("calendar"):
            record_check("calendar", lambda: {}, "missing_scope")
        elif run_checks:

            def _calendar_check():
                service, cached = client.get_service("calendar", "v3")
                service.calendarList().list(
                    maxResults=1,
                    fields="nextPageToken",
                ).execute()
                return cached

            record_check("calendar", _calendar_check)

        if run_checks and not has_scope("documents"):
            record_check("docs", lambda: {}, "missing_scope")
        elif run_checks and not doc_id:
            if warm_all:
                record_check("docs", lambda: {}, "warmed_without_id")
            else:
                record_check("docs", lambda: {}, "missing_doc_id")
        elif run_checks:

            def _docs_check():
                service, cached = client.get_service("docs", "v1")
                service.documents().get(
                    documentId=doc_id,
                    fields="documentId",
                ).execute()
                return cached

            record_check("docs", _docs_check)

        if run_checks and not has_scope("spreadsheets"):
            record_check("sheets", lambda: {}, "missing_scope")
        elif run_checks and not sheet_id:
            if warm_all:
                record_check("sheets", lambda: {}, "warmed_without_id")
            else:
                record_check("sheets", lambda: {}, "missing_sheet_id")
        elif run_checks:

            def _sheets_check():
                service, cached = client.get_service("sheets", "v4")
                service.spreadsheets().get(
                    spreadsheetId=sheet_id,
                    fields="spreadsheetId",
                ).execute()
                return cached

            record_check("sheets", _sheets_check)

        if run_checks and not has_scope("presentations"):
            record_check("slides", lambda: {}, "missing_scope")
        elif run_checks and not slide_id:
            if warm_all:
                record_check("slides", lambda: {}, "warmed_without_id")
            else:
                record_check("slides", lambda: {}, "missing_slide_id")
        elif run_checks:

            def _slides_check():
                service, cached = client.get_service("slides", "v1")
                service.presentations().get(
                    presentationId=slide_id,
                    fields="presentationId",
                ).execute()
                return cached

            record_check("slides", _slides_check)

        health["cache_after"] = cache_snapshot()
        return health

    return await run_tool("mcp", "health_check", _health_check, allow_retry=False)


EXPANDED_READ_TOOLS = {
    "drive_about_get",
    "drive_list_permissions",
    "drive_get_permission",
    "drive_list_comments",
    "drive_list_revisions",
    "drive_list_shared_drives",
    "sheets_get_by_data_filter",
    "slides_get_page",
    "slides_get_page_thumbnail",
    "gmail_get_label",
    "gmail_list_drafts",
    "gmail_get_draft",
    "gmail_get_attachment",
    "gmail_list_history",
    "gmail_mailbox_overview",
    "gmail_sender_clusters",
    "gmail_cleanup_plan",
    "calendar_freebusy_query",
    "calendar_get_colors",
    "calendar_list_settings",
    "calendar_get_setting",
    "calendar_get_calendar_list_entry",
    "calendar_list_event_instances",
    "calendar_list_acl",
    "calendar_get_acl",
    "youtube_search",
    "youtube_list_channels",
    "youtube_list_videos",
    "youtube_list_playlists",
    "youtube_list_playlist_items",
    "youtube_list_comment_threads",
    "analytics_run_report",
    "analytics_batch_run_reports",
    "analytics_run_realtime_report",
    "analytics_get_metadata",
    "searchconsole_list_sites",
    "searchconsole_query_search_analytics",
    "searchconsole_inspect_url",
    "searchconsole_list_sitemaps",
    "business_profile_list_accounts",
    "business_profile_list_locations",
    "business_profile_get_location",
    "business_profile_fetch_performance",
    "maps_geocode",
    "maps_reverse_geocode",
    "maps_place_text_search",
    "maps_place_details",
    "maps_compute_routes",
    "merchant_list_products",
    "merchant_get_product",
    "adsense_list_accounts",
    "adsense_generate_report",
}

EXPANDED_WRITE_TOOLS = {
    "drive_copy_file",
    "drive_create_comment",
    "gmail_save_attachment_to_drive",
    "gmail_update_label",
    "gmail_modify_thread_labels",
    "calendar_update_calendar_list_entry",
    "calendar_update_calendar",
}

EXPANDED_DESTRUCTIVE_TOOLS = {
    "drive_create_permission",
    "drive_update_permission",
    "drive_delete_permission",
    "drive_update_comment",
    "drive_delete_comment",
    "drive_update_file_metadata",
    "docs_batch_update",
    "sheets_append_values",
    "sheets_clear_values",
    "sheets_batch_update_values",
    "sheets_batch_clear_values",
    "sheets_batch_update",
    "slides_batch_update",
    "gmail_batch_modify_messages",
    "gmail_batch_delete_messages",
    "gmail_update_draft",
    "gmail_delete_draft",
    "gmail_trash_thread",
    "gmail_untrash_thread",
    "gmail_delete_thread",
    "gmail_apply_cleanup_plan",
    "calendar_delete_calendar_list_entry",
    "calendar_clear_calendar",
    "calendar_move_event",
    "calendar_import_event",
    "calendar_replace_event",
    "calendar_upsert_acl",
    "calendar_delete_acl",
}

EXPANDED_TOOL_DESCRIPTIONS = {
    "gmail_save_attachment_to_drive": "Use this write tool to transfer a bounded Gmail attachment directly into Google Drive without returning attachment bytes through the Portal result envelope. It creates no sharing permissions.",
    "gmail_mailbox_overview": "Use this read-only Gmail workflow tool to get compact counts for unread/inbox cleanup planning without fetching message bodies.",
    "gmail_sender_clusters": "Use this read-only Gmail workflow tool to group large unread/search result sets by sender, domain, and List-ID with capped samples.",
    "gmail_cleanup_plan": "Use this read-only Gmail workflow tool to propose cleanup batches that must be approved before mutation.",
    "gmail_apply_cleanup_plan": "Use this destructive Gmail workflow tool only after approving an explicit cleanup batch; dry_run defaults to true.",
    "gmail_batch_modify_messages": "Use this destructive Gmail tool to apply label changes to explicit message IDs in provider-sized chunks; dry_run defaults to true.",
    "gmail_batch_delete_messages": "Use this destructive Gmail tool only for approved permanent batch deletion of explicit message IDs; dry_run defaults to true.",
    "youtube_search": "Use this read-only YouTube Data API tool to search videos, channels, or playlists with compact pagination.",
    "analytics_run_report": "Use this read-only Google Analytics Data API tool to run GA4 reports for an accessible property.",
    "analytics_get_metadata": "Use this read-only Google Analytics Data API tool to inspect compact dimension/metric metadata. Use include_full only for audit/dev work.",
    "searchconsole_query_search_analytics": "Use this read-only Search Console tool to query website search performance data.",
    "business_profile_fetch_performance": "Use this read-only Google Business Profile tool to fetch daily location performance metrics.",
    "maps_geocode": "Use this billable Google Maps Geocoding read only after explicit confirmation. Automatic retry is disabled.",
    "maps_reverse_geocode": "Use this billable Google Maps reverse-geocoding read only after explicit confirmation. Automatic retry is disabled.",
    "maps_place_text_search": "Use this billable Google Maps Places search only after explicit confirmation. Requires a Maps API key and disables automatic retry.",
    "maps_place_details": "Use this billable Google Maps Places details read only after explicit confirmation. Automatic retry is disabled.",
    "maps_compute_routes": "Use this billable Google Maps Routes estimate only after explicit confirmation. Requires a Maps API key and disables automatic retry.",
}


def _extend_expanded_google_surface_metadata() -> None:
    READ_ONLY_TOOLS.update(EXPANDED_READ_TOOLS)
    WRITE_TOOLS.update(EXPANDED_WRITE_TOOLS)
    DESTRUCTIVE_TOOLS.update(EXPANDED_DESTRUCTIVE_TOOLS)
    TOOL_DESCRIPTIONS.update(EXPANDED_TOOL_DESCRIPTIONS)
    COMMON_PARAMETER_DESCRIPTIONS.update(
        {
            "dry_run": "When true, return the planned operation without mutating provider data.",
            "action": "Cleanup or mutation action to perform after approval.",
            "target_label_id": "Gmail label ID proposed for cleanup batches.",
            "start_history_id": "Gmail history ID to begin incremental history listing.",
            "history_types": "Gmail history event type filters.",
            "attachment_id": "Gmail attachment ID from a message payload part.",
            "permission_id": "Google Drive permission ID.",
            "permission_body": "Google Drive permission request body.",
            "comment_id": "Google Drive comment ID.",
            "metadata": "Provider metadata patch body.",
            "requests": "Provider batchUpdate request objects.",
            "data": "Google Sheets values batch update data entries.",
            "data_filters": "Google Sheets data filter objects.",
            "page_object_id": "Google Slides page object ID.",
            "thumbnail_size": "Google Slides thumbnail size.",
            "rule_id": "Google Calendar ACL rule ID.",
            "rule_body": "Google Calendar ACL rule request body.",
            "items": "Google Calendar freebusy items, each with an id field.",
            "source_calendar_id": "Source Google Calendar ID.",
            "destination_calendar_id": "Destination Google Calendar ID.",
            "event_body": "Google Calendar event request body.",
            "part": "Google API partial resource selector such as snippet or statistics.",
            "channel_ids": "YouTube channel IDs.",
            "for_username": "Legacy YouTube username lookup.",
            "video_ids": "YouTube video IDs.",
            "video_id": "YouTube video ID.",
            "playlist_id": "YouTube playlist ID.",
            "property_id": "Google Analytics property ID without the properties/ prefix.",
            "report_request": "Google Analytics report request body.",
            "max_items_per_kind": "Maximum Analytics dimensions and metrics to return in compact metadata.",
            "include_full": "Set true only for audit/dev use to return full Analytics metadata.",
            "site_url": "Search Console site URL or sc-domain property.",
            "inspection_url": "URL to inspect in Search Console.",
            "language_code": "BCP-47 language code for Search Console inspection output.",
            "account_name": "Google Business Profile or AdSense account resource name.",
            "location_name": "Google Business Profile location resource name.",
            "read_mask": "Google field mask selecting returned Business Profile fields.",
            "daily_metrics": "Business Profile performance daily metric names.",
            "start_date": "Date object with year, month, and day.",
            "end_date": "Date object with year, month, and day.",
            "lat": "Latitude.",
            "lng": "Longitude.",
            "included_type": "Optional Google Places included type filter.",
            "max_result_count": "Maximum number of Maps/Places results.",
            "place_id": "Google Maps Place ID.",
            "field_mask": "Google field mask selecting returned fields.",
            "route_request": "Google Routes API computeRoutes request body.",
            "merchant_id": "Google Merchant Center merchant ID.",
            "product_id": "Google Merchant Center product ID.",
        }
    )
    PARAMETER_ENUMS.update(
        {
            "action": ["label", "archive", "mark_read", "trash"],
            "proposed_action": ["label", "archive", "mark_read", "trash"],
            "thumbnail_size": ["THUMBNAIL_SIZE_UNSPECIFIED", "LARGE", "MEDIUM", "SMALL"],
            "insert_data_option": ["OVERWRITE", "INSERT_ROWS"],
            "type": ["", "video", "channel", "playlist"],
            "order": ["date", "rating", "relevance", "title", "videoCount", "viewCount"],
        }
    )
    CAPABILITY_GROUPS.extend(
        [
            {
                "category": "Gmail API v1 inbox scale workflows",
                "read": [
                    "gmail_mailbox_overview",
                    "gmail_sender_clusters",
                    "gmail_cleanup_plan",
                ],
                "write": [],
                "destructive": [
                    "gmail_apply_cleanup_plan",
                    "gmail_batch_modify_messages",
                    "gmail_batch_delete_messages",
                ],
            },
            {
                "category": "Gmail and Drive attachment transfer",
                "read": [],
                "write": ["gmail_save_attachment_to_drive"],
                "destructive": [],
            },
            {
                "category": "Workspace depth tools",
                "read": sorted(
                    {
                        "drive_about_get",
                        "drive_list_permissions",
                        "drive_get_permission",
                        "drive_list_comments",
                        "drive_list_revisions",
                        "drive_list_shared_drives",
                        "sheets_get_by_data_filter",
                        "slides_get_page",
                        "slides_get_page_thumbnail",
                        "calendar_freebusy_query",
                        "calendar_get_colors",
                        "calendar_list_settings",
                        "calendar_get_setting",
                        "calendar_get_calendar_list_entry",
                        "calendar_list_event_instances",
                        "calendar_list_acl",
                        "calendar_get_acl",
                    }
                ),
                "write": sorted(EXPANDED_WRITE_TOOLS),
                "destructive": sorted(
                    EXPANDED_DESTRUCTIVE_TOOLS
                    - {
                        "gmail_apply_cleanup_plan",
                        "gmail_batch_modify_messages",
                        "gmail_batch_delete_messages",
                    }
                ),
            },
            {
                "category": "YouTube Data API v3",
                "read": [
                    "youtube_search",
                    "youtube_list_channels",
                    "youtube_list_videos",
                    "youtube_list_playlists",
                    "youtube_list_playlist_items",
                    "youtube_list_comment_threads",
                ],
                "write": [],
                "destructive": [],
            },
            {
                "category": "Business analytics and web presence",
                "read": [
                    "analytics_run_report",
                    "analytics_batch_run_reports",
                    "analytics_run_realtime_report",
                    "analytics_get_metadata",
                    "searchconsole_list_sites",
                    "searchconsole_query_search_analytics",
                    "searchconsole_inspect_url",
                    "searchconsole_list_sitemaps",
                    "business_profile_list_accounts",
                    "business_profile_list_locations",
                    "business_profile_get_location",
                    "business_profile_fetch_performance",
                    "merchant_list_products",
                    "merchant_get_product",
                    "adsense_list_accounts",
                    "adsense_generate_report",
                ],
                "write": [],
                "destructive": [],
            },
            {
                "category": "Google Maps Platform",
                "read": [
                    "maps_geocode",
                    "maps_reverse_geocode",
                    "maps_place_text_search",
                    "maps_place_details",
                    "maps_compute_routes",
                ],
                "write": [],
                "destructive": [],
            },
        ]
    )
    ENDPOINT_COVERAGE.extend(
        [
            {
                "api": "gmail",
                "resource": "users.messages/users.threads/users.drafts/users.history",
                "status": "partially_implemented",
                "implemented": [
                    "messages.batchDelete",
                    "messages.batchModify",
                    "threads.modify",
                    "threads.trash",
                    "threads.untrash",
                    "threads.delete",
                    "drafts.delete",
                    "drafts.get",
                    "drafts.list",
                    "drafts.update",
                    "history.list",
                    "messages.attachments.get",
                ],
                "missing": ["messages.import", "messages.insert", "users.watch", "users.stop"],
                "tool_refs": sorted(
                    EXPANDED_READ_TOOLS
                    | EXPANDED_DESTRUCTIVE_TOOLS
                    | {"gmail_save_attachment_to_drive"}
                ),
            },
            {
                "api": "youtube",
                "resource": "channels/videos/playlists/playlistItems/search/commentThreads",
                "status": "partially_implemented",
                "implemented": [
                    "channels.list",
                    "videos.list",
                    "playlists.list",
                    "playlistItems.list",
                    "search.list",
                    "commentThreads.list",
                ],
                "missing": [
                    "captions.*",
                    "comments.*",
                    "subscriptions.*",
                    "members.*",
                    "uploads and mutations",
                ],
                "tool_refs": [
                    "youtube_search",
                    "youtube_list_channels",
                    "youtube_list_videos",
                    "youtube_list_playlists",
                    "youtube_list_playlist_items",
                    "youtube_list_comment_threads",
                ],
            },
            {
                "api": "analytics",
                "resource": "properties",
                "status": "partially_implemented",
                "implemented": ["runReport", "batchRunReports", "runRealtimeReport", "getMetadata"],
                "missing": [
                    "runPivotReport",
                    "batchRunPivotReports",
                    "checkCompatibility",
                    "audienceExports.*",
                ],
                "tool_refs": [
                    "analytics_run_report",
                    "analytics_batch_run_reports",
                    "analytics_run_realtime_report",
                    "analytics_get_metadata",
                ],
            },
            {
                "api": "searchconsole",
                "resource": "sites/sitemaps/searchanalytics/urlInspection",
                "status": "partially_implemented",
                "implemented": [
                    "sites.list",
                    "sitemaps.list",
                    "searchanalytics.query",
                    "urlInspection.index.inspect",
                ],
                "missing": ["sites.add", "sites.delete", "sitemaps.submit", "sitemaps.delete"],
                "tool_refs": [
                    "searchconsole_list_sites",
                    "searchconsole_query_search_analytics",
                    "searchconsole_inspect_url",
                    "searchconsole_list_sitemaps",
                ],
            },
            {
                "api": "business_profile",
                "resource": "accounts/locations/performance",
                "status": "partially_implemented",
                "implemented": [
                    "accounts.list",
                    "accounts.locations.list",
                    "locations.get",
                    "locations.fetchMultiDailyMetricsTimeSeries",
                ],
                "missing": [
                    "location mutation",
                    "verifications",
                    "notifications",
                    "qanda",
                    "place actions",
                ],
                "tool_refs": [
                    "business_profile_list_accounts",
                    "business_profile_list_locations",
                    "business_profile_get_location",
                    "business_profile_fetch_performance",
                ],
            },
            {
                "api": "maps",
                "resource": "geocoding/places/routes",
                "status": "partially_implemented",
                "implemented": [
                    "geocode",
                    "reverse_geocode",
                    "places.searchText",
                    "places.get",
                    "routes.computeRoutes",
                ],
                "missing": [
                    "route optimization",
                    "roads",
                    "static maps",
                    "distance matrix migration variants",
                ],
                "tool_refs": [
                    "maps_geocode",
                    "maps_reverse_geocode",
                    "maps_place_text_search",
                    "maps_place_details",
                    "maps_compute_routes",
                ],
            },
            {
                "api": "merchant_ads_adsense",
                "resource": "merchant/content/adsense/google-ads",
                "status": "blocked_scope",
                "implemented": [
                    "content.products.list",
                    "content.products.get",
                    "adsense.accounts.list",
                    "adsense.reports.generate",
                ],
                "missing": [
                    "Merchant mutations",
                    "Google Ads API",
                    "Merchant API v1 productInputs",
                ],
                "tool_refs": [
                    "merchant_list_products",
                    "merchant_get_product",
                    "adsense_list_accounts",
                    "adsense_generate_report",
                    "google_raw_request",
                ],
            },
        ]
    )


_extend_expanded_google_surface_metadata()
_apply_tool_metadata()


def _extract_header_from_scope(scope: dict[str, Any], name: str) -> str:
    target = name.lower().encode("utf-8")
    for key, value in scope.get("headers", []):
        if key.lower() == target:
            return value.decode("utf-8", errors="ignore")
    return ""


def _safe_parse_json(body: bytes) -> dict[str, Any] | None:
    if not body:
        return {}
    try:
        payload = json.loads(body)
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def _extract_jsonrpc_id(payload: dict[str, Any] | None) -> str | int:
    if not isinstance(payload, dict):
        return "server-error"
    candidate = payload.get("id", "server-error")
    if isinstance(candidate, (str, int)):
        return candidate
    return "server-error"


def _is_provider_free_request(payload: dict[str, Any] | None) -> bool:
    if not isinstance(payload, dict):
        return False
    if payload.get("method") in {
        "initialize",
        "notifications/initialized",
        "ping",
        "tools/list",
    }:
        return True
    if payload.get("method") != "tools/call":
        return False
    params = payload.get("params")
    if not isinstance(params, dict):
        return False
    tool_name = params.get("name")
    if isinstance(tool_name, str) and "." in tool_name:
        tool_name = tool_name.rsplit(".", 1)[-1]
    if tool_name in NAVIGATION_TOOLS:
        return True
    if tool_name != "mcp_health_check":
        return False
    arguments = params.get("arguments")
    if not isinstance(arguments, dict):
        arguments = {}
    return arguments.get("run_checks", False) is False and arguments.get("warm_all", False) is False


class RuntimeConfigurationError(RuntimeError):
    pass


class RequestBodyTooLarge(ValueError):
    pass


def _valid_build_sha(value: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9._-]{7,128}", value))


def _valid_source_fingerprint(value: str) -> bool:
    return value == "development" or bool(re.fullmatch(r"[0-9a-fA-F]{64}", value))


def _valid_image_reference(value: str) -> bool:
    return value == "development" or bool(re.fullmatch(r"[^\s@]+@sha256:[0-9a-fA-F]{64}", value))


def _validate_runtime_configuration() -> None:
    if MCP_MODE not in {"standalone", "portal"}:
        raise RuntimeConfigurationError("MCP_MODE must be either standalone or portal.")
    if not MCP_ALLOWED_HOSTS or any("*" in host for host in MCP_ALLOWED_HOSTS):
        raise RuntimeConfigurationError(
            "MCP_ALLOWED_HOSTS must contain an explicit host allowlist without wildcards."
        )
    if not _valid_build_sha(MCP_BUILD_SHA):
        raise RuntimeConfigurationError("MCP_BUILD_SHA has an invalid format.")
    if not _valid_source_fingerprint(MCP_SOURCE_FINGERPRINT):
        raise RuntimeConfigurationError(
            "MCP_SOURCE_FINGERPRINT must be development or a 64-character hexadecimal digest."
        )
    if not _valid_image_reference(MCP_IMAGE_REFERENCE):
        raise RuntimeConfigurationError(
            "MCP_IMAGE_REFERENCE must be development or an immutable sha256 image reference."
        )
    if MCP_MODE == "portal" and len(MCP_PORTAL_GRANT_TOKEN) < 32:
        raise RuntimeConfigurationError(
            "Portal mode requires MCP_PORTAL_GRANT_TOKEN with at least 32 characters."
        )
    if MCP_MODE == "standalone" and len(MCP_ACCESS_TOKEN) < 32:
        raise RuntimeConfigurationError(
            "Standalone mode requires MCP_ACCESS_TOKEN with at least 32 characters."
        )


def _service_auth_required_headers() -> list[str]:
    if MCP_MODE == "standalone":
        return ["authorization"]
    return [MCP_PORTAL_GRANT_HEADER]


def _validate_service_access(headers: dict[str, str]) -> None:
    if MCP_MODE == "portal":
        if len(MCP_PORTAL_GRANT_TOKEN) < 32:
            raise RuntimeConfigurationError(
                "Server requires a portal grant token with at least 32 characters."
            )
        _validate_portal_grant(headers)
        return
    if MCP_MODE != "standalone":
        raise RuntimeConfigurationError("Server has an invalid MCP_MODE configuration.")
    if len(MCP_ACCESS_TOKEN) < 32:
        raise RuntimeConfigurationError(
            "Server requires a standalone access token with at least 32 characters."
        )
    authorization = headers.get("authorization", "")
    scheme, separator, supplied = authorization.partition(" ")
    if not separator or scheme.lower() != "bearer" or not supplied.strip():
        raise ValueError("Missing required Authorization Bearer token.")
    if not hmac.compare_digest(supplied.strip(), MCP_ACCESS_TOKEN):
        raise ValueError("Invalid Authorization Bearer token.")


def _normalized_request_host(value: str) -> str:
    host = value.strip().lower()
    if host.startswith("["):
        closing = host.find("]")
        return host[: closing + 1] if closing >= 0 else host
    return host.split(":", 1)[0]


def _validate_request_host(headers: dict[str, str]) -> None:
    supplied = headers.get("host", "")
    if not supplied:
        raise ValueError("Missing required Host header.")
    normalized = _normalized_request_host(supplied)
    allowed = {_normalized_request_host(host) for host in MCP_ALLOWED_HOSTS}
    if normalized not in allowed and supplied.lower() not in MCP_ALLOWED_HOSTS:
        raise ValueError("Request Host is not trusted.")


def _validate_request_origin(headers: dict[str, str]) -> None:
    origin = headers.get("origin", "").strip()
    if not origin:
        return
    if not MCP_ALLOWED_ORIGINS or origin not in MCP_ALLOWED_ORIGINS:
        raise ValueError("Request Origin is not allowed.")


def _validate_tool_confirmation(payload: dict[str, Any] | None) -> None:
    if not isinstance(payload, dict) or payload.get("method") != "tools/call":
        return
    params = payload.get("params")
    if not isinstance(params, dict):
        return
    tool_name = params.get("name")
    if isinstance(tool_name, str) and "." in tool_name:
        tool_name = tool_name.rsplit(".", 1)[-1]
    if not isinstance(tool_name, str):
        return
    tool = _tool_registry().get(tool_name)
    properties = getattr(tool, "parameters", {}).get("properties", {}) if tool else {}
    if "confirm" not in properties:
        return
    arguments = params.get("arguments")
    if not isinstance(arguments, dict) or arguments.get("confirm") is not True:
        raise ValueError(f"confirm=true is required to call {tool_name}.")


FANOUT_ARGUMENT_BATCH_SIZES = {
    "drive_batch_get_metadata": ("file_ids", 1),
    "gmail_batch_get_metadata": ("message_ids", GMAIL_METADATA_BATCH_SIZE),
    "gmail_batch_modify_messages": ("message_ids", 1000),
    "gmail_batch_delete_messages": ("message_ids", 1000),
    "calendar_batch_get_events": ("event_ids", 1),
}


def _validate_tool_execution_limits(payload: dict[str, Any] | None) -> None:
    if not isinstance(payload, dict) or payload.get("method") != "tools/call":
        return
    params = payload.get("params")
    if not isinstance(params, dict):
        return
    tool_name = params.get("name")
    if isinstance(tool_name, str) and "." in tool_name:
        tool_name = tool_name.rsplit(".", 1)[-1]
    if not isinstance(tool_name, str):
        return
    arguments = params.get("arguments")
    if not isinstance(arguments, dict):
        return

    for argument_name, value in arguments.items():
        if isinstance(value, list) and len(value) > MCP_MAX_BATCH_ITEMS:
            raise ValueError(
                f"{argument_name} exceeds the {MCP_MAX_BATCH_ITEMS}-item batch limit. "
                "Split the work into smaller requests."
            )

    fanout = FANOUT_ARGUMENT_BATCH_SIZES.get(tool_name)
    if fanout:
        argument_name, items_per_provider_call = fanout
        value = arguments.get(argument_name)
        if isinstance(value, list):
            _validate_fanout_items(
                value,
                argument_name,
                items_per_provider_call=items_per_provider_call,
            )
    elif tool_name == "gmail_apply_cleanup_plan":
        value = arguments.get("message_ids")
        if isinstance(value, list):
            action = str(arguments.get("action") or "").strip().lower()
            _validate_fanout_items(
                value,
                "message_ids",
                items_per_provider_call=1 if action == "trash" else 1000,
            )
    elif tool_name in {"gmail_sender_clusters", "gmail_cleanup_plan"}:
        try:
            max_messages = int(arguments.get("max_messages", 500))
            page_size = int(arguments.get("page_size", 100))
        except (TypeError, ValueError) as exc:
            raise ValueError("max_messages and page_size must be integers.") from exc
        _validate_gmail_scan_fanout(
            max_messages,
            page_size,
        )


def _validate_portal_grant(headers: dict[str, str]) -> None:
    if len(MCP_PORTAL_GRANT_TOKEN) < 32:
        raise ValueError("Server requires a portal grant token with at least 32 characters.")
    supplied = headers.get(MCP_PORTAL_GRANT_HEADER, "")
    if not supplied:
        raise ValueError(f"Missing required header: {MCP_PORTAL_GRANT_HEADER}.")
    if not hmac.compare_digest(supplied, MCP_PORTAL_GRANT_TOKEN):
        raise ValueError("Invalid portal grant token.")


def _camel_to_snake(value: str) -> str:
    first_pass = re.sub("(.)([A-Z][a-z]+)", r"\1_\2", value)
    return re.sub("([a-z0-9])([A-Z])", r"\1_\2", first_pass).lower()


PARENT_ID_ARGUMENT_ALIASES = {
    "folder_id",
    "parent_folder_id",
    "parents",
}

LEGACY_IGNORED_ARGUMENTS = {
    "drive_copy_file": {"confirm"},
}


def _has_canonical_argument(arguments: dict[str, Any], canonical_key: str) -> bool:
    return canonical_key in arguments or any(
        isinstance(key, str) and _camel_to_snake(key) == canonical_key for key in arguments
    )


def _coerce_parent_id_alias_value(alias_key: str, value: Any) -> Any:
    if alias_key == "parents" and isinstance(value, list):
        return value[0] if value else ""
    return value


def _normalize_tool_arguments(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("method") != "tools/call":
        return payload
    params = payload.get("params")
    if not isinstance(params, dict):
        return payload
    tool_name = params.get("name")
    if not isinstance(tool_name, str):
        return payload
    if "." in tool_name:
        tool_name = tool_name.rsplit(".", 1)[-1]
    tool = _tool_registry().get(tool_name)
    if tool is None:
        return payload
    arguments = params.get("arguments")
    if not isinstance(arguments, dict):
        return payload
    allowed = set(tool.parameters.get("properties", {}).keys())
    normalized: dict[str, Any] = {}
    changed = False
    parent_id_supplied = _has_canonical_argument(arguments, "parent_id")
    for key, value in arguments.items():
        target_key = key
        target_value = value
        snake_key = _camel_to_snake(key) if isinstance(key, str) else key
        if snake_key in LEGACY_IGNORED_ARGUMENTS.get(tool_name, set()):
            changed = True
            continue
        if key not in allowed:
            if snake_key in allowed and snake_key not in arguments:
                target_key = snake_key
                changed = True
            elif (
                "parent_id" in allowed
                and isinstance(snake_key, str)
                and snake_key in PARENT_ID_ARGUMENT_ALIASES
            ):
                changed = True
                if parent_id_supplied or "parent_id" in normalized:
                    continue
                target_key = "parent_id"
                target_value = _coerce_parent_id_alias_value(snake_key, value)
        normalized[target_key] = target_value
    if changed:
        params["arguments"] = normalized
    return payload


async def _read_request_body(
    receive,
    max_bytes: int = MCP_REQUEST_BODY_MAX_BYTES,
) -> bytes:
    chunks: list[bytes] = []
    total_bytes = 0
    while True:
        message = await receive()
        if message.get("type") != "http.request":
            continue
        body = message.get("body") or b""
        if body:
            total_bytes += len(body)
            if total_bytes > max_bytes:
                raise RequestBodyTooLarge(f"Request body exceeds the {max_bytes}-byte limit.")
            chunks.append(body)
        if not message.get("more_body", False):
            break
    return b"".join(chunks)


def _replay_receive(body: bytes):
    emitted = False

    async def _inner():
        nonlocal emitted
        if not emitted:
            emitted = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.request", "body": b"", "more_body": False}

    return _inner


async def _send_json(
    send,
    status: int,
    payload: dict[str, Any],
    *,
    extra_headers: list[tuple[bytes, bytes]] | None = None,
) -> None:
    body = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    headers = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode("ascii")),
    ]
    if extra_headers:
        headers.extend(extra_headers)
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


async def _send_jsonrpc_error(
    send,
    *,
    status: int,
    code: int,
    message: str,
    request_id: str | int,
    data: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": code, "message": message},
    }
    if data is not None:
        payload["error"]["data"] = data
    await _send_json(send, status, payload)


def _accepts_media_type(accept_header: str, media_type: str) -> bool:
    if not accept_header:
        return False
    target = media_type.lower()
    for item in accept_header.lower().split(","):
        value = item.strip().split(";", 1)[0].strip()
        if not value:
            continue
        if value == "*/*" or value == target:
            return True
        if value.endswith("/*"):
            prefix = value[:-1]
            if target.startswith(prefix):
                return True
    return False


def build_hosted_mcp_http_wrapper(app):
    async def _wrapped(scope, receive, send):
        if scope.get("type") != "http":
            await app(scope, receive, send)
            return

        path = scope.get("path", "")
        method = str(scope.get("method", "")).upper()
        normalized_headers = _normalize_header_map(scope.get("headers", []) or [])

        try:
            _validate_request_host(normalized_headers)
        except ValueError as exc:
            await _send_json(
                send,
                400,
                {"ok": False, "error": "invalid_host", "message": str(exc)},
                extra_headers=[(b"cache-control", b"no-store")],
            )
            return
        try:
            _validate_request_origin(normalized_headers)
        except ValueError as exc:
            await _send_json(
                send,
                403,
                {"ok": False, "error": "origin_not_allowed", "message": str(exc)},
                extra_headers=[(b"cache-control", b"no-store")],
            )
            return

        if path == "/mcp/":
            await _send_json(
                send,
                410,
                {
                    "error": "deprecated_endpoint",
                    "message": "Deprecated MCP URL. Use /mcp (remove trailing slash).",
                },
                extra_headers=[(b"cache-control", b"no-store")],
            )
            return

        if path == "/health":
            tool_count = registered_tool_count()
            manifest = _current_tool_manifest()
            counts = manifest["counts"]
            service_auth_configured = (
                MCP_MODE == "portal" and len(MCP_PORTAL_GRANT_TOKEN) >= 32
            ) or (MCP_MODE == "standalone" and len(MCP_ACCESS_TOKEN) >= 32)
            trusted_hosts_configured = bool(MCP_ALLOWED_HOSTS) and not any(
                "*" in host for host in MCP_ALLOWED_HOSTS
            )
            provenance_valid = (
                _valid_build_sha(MCP_BUILD_SHA)
                and _valid_source_fingerprint(MCP_SOURCE_FINGERPRINT)
                and _valid_image_reference(MCP_IMAGE_REFERENCE)
            )
            configuration_ready = (
                service_auth_configured
                and trusted_hosts_configured
                and provenance_valid
                and MCP_ALLOW_REQUEST_OVERRIDES
            )
            await _send_json(
                send,
                200,
                {
                    "ok": True,
                    "status": "healthy" if configuration_ready else "degraded",
                    "service": "google-mcp",
                    "version": manifest["buildSha"],
                    "build_sha": manifest["buildSha"],
                    "source_fingerprint": MCP_SOURCE_FINGERPRINT,
                    "image_reference": MCP_IMAGE_REFERENCE,
                    "catalog_version": manifest["catalogVersion"],
                    "descriptor_hash": manifest["descriptorHash"],
                    "tool_count": tool_count,
                    "raw_tool_count": counts["raw"],
                    "exposed_tool_count": tool_count,
                    "agent_ready_tool_count": counts["agentReady"],
                    "documented_tool_count": counts["raw"],
                    "tools": {
                        "total": tool_count,
                        "raw": counts["raw"],
                        "exposed": tool_count,
                        "agent_ready": counts["agentReady"],
                        "legacy": counts["legacy"],
                        "hidden": counts["hidden"],
                        "documented": counts["raw"],
                    },
                    "configuration": {
                        "ready": configuration_ready,
                        "mode": MCP_MODE,
                        "service_auth_configured": service_auth_configured,
                        "provenance_valid": provenance_valid,
                        "portal_grant_configured": len(MCP_PORTAL_GRANT_TOKEN) >= 32,
                        "provider_credentials_mode": "per_request_byok",
                        "default_provider_file_fallback_enabled": not MCP_DISABLE_DEFAULT_GOOGLE_FALLBACK,
                        "byok_client_cache_enabled": bool(
                            MCP_BYOK_CLIENT_CACHE_SIZE and MCP_BYOK_CLIENT_CACHE_TTL_SECONDS
                        ),
                        "byok_headers_required": {
                            MCP_GOOGLE_CLIENT_ID_HEADER: MCP_REQUIRE_REQUEST_GOOGLE_CLIENT_ID,
                            MCP_GOOGLE_CLIENT_SECRET_HEADER: MCP_REQUIRE_REQUEST_GOOGLE_CLIENT_SECRET,
                            MCP_GOOGLE_REFRESH_TOKEN_HEADER: MCP_REQUIRE_REQUEST_GOOGLE_REFRESH_TOKEN,
                        },
                    },
                },
                extra_headers=[(b"cache-control", b"no-store")],
            )
            return

        if path != "/mcp":
            await app(scope, receive, send)
            return

        try:
            _validate_service_access(normalized_headers)
        except RuntimeConfigurationError as exc:
            await _send_jsonrpc_error(
                send,
                status=503,
                code=-32002,
                message=str(exc),
                request_id="server-error",
            )
            return
        except ValueError as exc:
            await _send_jsonrpc_error(
                send,
                status=401,
                code=-32001,
                message=str(exc),
                request_id="server-error",
                data={"required_headers": _service_auth_required_headers()},
            )
            return

        jsonrpc_id: str | int = "server-error"
        body = b""
        consumed_body = False
        provider_free_request = method in {"GET", "DELETE"}
        if method in {"POST", "PUT", "PATCH"}:
            content_length = normalized_headers.get("content-length", "")
            if content_length:
                try:
                    declared_length = int(content_length)
                except ValueError:
                    await _send_jsonrpc_error(
                        send,
                        status=400,
                        code=-32600,
                        message="Bad Request: Content-Length must be an integer",
                        request_id=jsonrpc_id,
                    )
                    return
                if declared_length > MCP_REQUEST_BODY_MAX_BYTES:
                    await _send_jsonrpc_error(
                        send,
                        status=413,
                        code=-32003,
                        message=("Request body exceeds the configured byte limit."),
                        request_id=jsonrpc_id,
                    )
                    return
            try:
                body = await _read_request_body(receive)
            except RequestBodyTooLarge as exc:
                await _send_jsonrpc_error(
                    send,
                    status=413,
                    code=-32003,
                    message=str(exc),
                    request_id=jsonrpc_id,
                )
                return
            consumed_body = True
            payload = _safe_parse_json(body)
            if payload is None:
                await _send_jsonrpc_error(
                    send,
                    status=400,
                    code=-32600,
                    message="Bad Request: body must be valid JSON-RPC object",
                    request_id=jsonrpc_id,
                )
                return
            jsonrpc_id = _extract_jsonrpc_id(payload)
            normalized_payload = _normalize_tool_arguments(payload)
            if normalized_payload is not payload or normalized_payload != payload:
                payload = normalized_payload
            try:
                _validate_tool_confirmation(payload)
                _validate_tool_execution_limits(payload)
            except ValueError as exc:
                await _send_jsonrpc_error(
                    send,
                    status=400,
                    code=-32602,
                    message=str(exc),
                    request_id=jsonrpc_id,
                )
                return
            provider_free_request = _is_provider_free_request(payload)
            body = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("utf-8")

        if method == "POST":
            content_type = _extract_header_from_scope(scope, "content-type").lower()
            if "application/json" not in content_type:
                await _send_jsonrpc_error(
                    send,
                    status=400,
                    code=-32600,
                    message="Bad Request: Content-Type must include application/json",
                    request_id=jsonrpc_id,
                )
                return
            accept = _extract_header_from_scope(scope, "accept")
            if not _accepts_media_type(accept, "application/json"):
                await _send_jsonrpc_error(
                    send,
                    status=406,
                    code=-32600,
                    message="Not Acceptable: Client must accept application/json",
                    request_id=jsonrpc_id,
                )
                return

        if method == "GET":
            accept = _extract_header_from_scope(scope, "accept")
            if not _accepts_media_type(accept, "text/event-stream"):
                await _send_jsonrpc_error(
                    send,
                    status=406,
                    code=-32600,
                    message="Not Acceptable: Client must accept text/event-stream",
                    request_id=jsonrpc_id,
                )
                return

        request_client = None
        if not provider_free_request:
            try:
                request_client, _ = _resolve_request_client(scope.get("headers", []) or [])
            except ValueError as exc:
                await _send_jsonrpc_error(
                    send,
                    status=401,
                    code=-32001,
                    message=str(exc),
                    request_id=jsonrpc_id,
                    data={
                        "required_headers": [
                            *_service_auth_required_headers(),
                            MCP_GOOGLE_CLIENT_ID_HEADER,
                            MCP_GOOGLE_CLIENT_SECRET_HEADER,
                            MCP_GOOGLE_REFRESH_TOKEN_HEADER,
                        ],
                    },
                )
                return

        token = ACTIVE_GOOGLE_CLIENT.set(request_client)
        headers_token = ACTIVE_REQUEST_HEADERS.set(normalized_headers)
        try:
            next_receive = _replay_receive(body) if consumed_body else receive
            await app(scope, next_receive, send)
        finally:
            ACTIVE_REQUEST_HEADERS.reset(headers_token)
            ACTIVE_GOOGLE_CLIENT.reset(token)

    return _wrapped


def build_app():
    """Build the hardened ASGI application for Uvicorn or embedding."""
    _validate_runtime_configuration()
    app_factory = mcp.streamable_http_app
    app = app_factory() if callable(app_factory) else app_factory
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=list(MCP_ALLOWED_HOSTS),
    )
    return build_hosted_mcp_http_wrapper(app)


def main() -> None:
    """Run the hosted Google MCP server."""
    os.environ.setdefault("HOST", MCP_BIND_ADDRESS)
    os.environ.setdefault("PORT", str(MCP_HTTP_PORT))
    _validate_runtime_configuration()
    uvicorn.run(
        build_app,
        host=MCP_BIND_ADDRESS,
        port=MCP_HTTP_PORT,
        factory=True,
        workers=MCP_WORKERS,
        access_log=False,
    )


if __name__ == "__main__":
    main()
