"""Hardened read-only Local MCP Server (STDIO + stateless Streamable HTTP with Bearer auth & schema pins)."""

from __future__ import annotations

import hashlib
import hmac
import json
import sys
from typing import Any, Callable

from fastapi import FastAPI, Header, HTTPException, Request

from rag_agent import __version__
from rag_agent.config import RagConfig
from rag_agent.duckdb_tool import execute_table_query
from rag_agent.store import HybridStore

MCP_PROTOCOL_VERSION = "2026-07-28"

MCP_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "search_documents",
        "description": "Read-only hybrid search (sqlite-vec + FTS5/BM25 + reranker) over indexed workspace documents.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query string."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 12, "default": 5},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
    },
    {
        "name": "exact_text_search",
        "description": "Read-only case-insensitive exact substring/regex match across indexed chunks.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Exact substring or regex pattern."},
                "max_results": {"type": "integer", "minimum": 1, "maximum": 12, "default": 5},
            },
            "required": ["pattern"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
    },
    {
        "name": "query_table",
        "description": "Read-only DuckDB SQL query against indexed workspace CSV/XLSX tables.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "sql": {"type": "string", "description": "Read-only SELECT/WITH/DESCRIBE SQL query."},
                "max_rows": {"type": "integer", "minimum": 1, "maximum": 500, "default": 100},
            },
            "required": ["sql"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
    },
    {
        "name": "list_documents",
        "description": "List active documents indexed in the scoped Nullis workspace (read-only).",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
    },
)

READ_ONLY_TOOL_NAMES: frozenset[str] = frozenset(t["name"] for t in MCP_TOOLS)


def compute_tool_schema_pins() -> dict[str, str]:
    """Compute canonical SHA-256 hashes of all MCP tool schemas (OWASP MCP03 defense)."""
    pins: dict[str, str] = {}
    for tool in MCP_TOOLS:
        canon = json.dumps(tool, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        pins[tool["name"]] = hashlib.sha256(canon).hexdigest()
    return pins


def verify_tool_schema_pins(expected_pins: dict[str, str]) -> bool:
    """Return True iff every pinned tool hash matches current immutable schema definitions."""
    current = compute_tool_schema_pins()
    if set(expected_pins.keys()) != set(current.keys()):
        return False
    return all(hmac.compare_digest(str(v), current[k]) for k, v in expected_pins.items())


class LocalMCPServer:
    """Strict read-only, single-workspace MCP JSON-RPC 2.0 server with OWASP audit logging."""

    def __init__(
        self,
        store: HybridStore,
        *,
        config: RagConfig | None = None,
        embedder_factory: Callable[[RagConfig], Any] | None = None,
        reranker_factory: Callable[[RagConfig], Any] | None = None,
        audit_log: Any | None = None,
        workspace: str = "default",
    ) -> None:
        self.store = store
        self.config = config or RagConfig()
        self.embedder_factory = embedder_factory
        self.reranker_factory = reranker_factory
        self.audit_log = audit_log
        self.workspace = str(workspace or "default")
        self._pins = compute_tool_schema_pins()
        self._embedder: Any | None = None
        self._reranker: Any | None = None

    def _get_embedder(self) -> Any:
        if self._embedder is None:
            if self.embedder_factory is not None:
                self._embedder = self.embedder_factory(self.config)
            else:
                from rag_agent.embeddings import create_embedder

                self._embedder = create_embedder(self.config)
        return self._embedder

    def _get_reranker(self) -> Any:
        if self._reranker is None:
            if self.reranker_factory is not None:
                self._reranker = self.reranker_factory(self.config)
            else:
                from rag_agent.reranker import HfReranker

                self._reranker = HfReranker(self.config)
        return self._reranker

    def _record_audit(self, tool_name: str, args: dict[str, Any], ok: bool, actor: str) -> None:
        if self.audit_log is None:
            return
        try:
            self.audit_log.record(
                "mcp_tool_call",
                workspace=self.workspace,
                actor=actor,
                details={"tool": tool_name, "ok": ok, "arg_keys": sorted(args.keys())},
            )
        except Exception:
            pass

    def _execute_readonly_tool(self, name: str, args: dict[str, Any]) -> str:
        if name == "list_documents":
            docs = [
                {
                    "doc_id": d["doc_id"],
                    "filename": d["filename"],
                    "page_count": d.get("page_count", 0),
                    "chunk_count": d.get("chunk_count", 0),
                    "version": d.get("version", 1),
                }
                for d in self.store.list_documents()
            ]
            return json.dumps({"workspace": self.workspace, "documents": docs}, indent=2)

        if name == "exact_text_search":
            pattern = str(args.get("pattern") or "").strip()
            if not pattern:
                raise ValueError("pattern must be non-empty.")
            max_res = max(1, min(int(args.get("max_results") or 5), 12))
            hits = self.store.exact_text_search(pattern, max_results=max_res)
            return json.dumps(
                [
                    {
                        "filename": h["filename"],
                        "page": int(h["page"]),
                        "section": h.get("section", ""),
                        "text": h["text"],
                    }
                    for h in hits
                ],
                indent=2,
            )

        if name == "query_table":
            sql = str(args.get("sql") or "").strip()
            if not sql:
                raise ValueError("sql must be non-empty.")
            max_rows = max(1, min(int(args.get("max_rows") or 100), 500))
            return execute_table_query(self.store, sql, max_rows=max_rows)

        if name == "search_documents":
            query = str(args.get("query") or "").strip()
            if not query:
                raise ValueError("query must be non-empty.")
            top_k = max(1, min(int(args.get("top_k") or 5), 12))
            self.store.validate_embed_compatibility(self.config.embed_model)
            emb = self._get_embedder()
            rr = self._get_reranker()
            q_vec = emb.embed_query(query)
            cands = self.store.hybrid_search(
                query=query,
                query_vec=q_vec,
                dense_top_k=self.config.dense_top_k,
                bm25_top_k=self.config.bm25_top_k,
                rrf_top_k=self.config.rerank_candidates,
            )
            ranked = rr.rerank(query=query, candidates=cands, top_k=top_k)
            return json.dumps(
                [
                    {
                        "filename": h["filename"],
                        "page": int(h["page"]),
                        "section": h.get("section", ""),
                        "rerank_score": round(float(h.get("rerank_score", 0.0)), 4),
                        "text": h["text"],
                    }
                    for h in ranked
                ],
                indent=2,
            )

        raise KeyError(name)

    def handle_rpc(self, payload: dict[str, Any], *, actor: str = "mcp") -> dict[str, Any] | None:
        """Handle one MCP JSON-RPC 2.0 request deterministically (returns None for notifications)."""
        has_id = "id" in payload
        rpc_id = payload.get("id")
        method = str(payload.get("method") or "")
        params = payload.get("params") or {}
        if not isinstance(params, dict):
            params = {}

        # JSON-RPC 2.0 notifications (e.g. notifications/initialized, notifications/cancelled) have no "id"
        # and MUST NOT receive a response frame.
        if not has_id or method.startswith("notifications/"):
            return None

        if method == "ping":
            return {"jsonrpc": "2.0", "id": rpc_id, "result": {"ok": True}}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "nullis-mcp", "version": __version__},
                    "schemaPins": dict(self._pins),
                },
            }

        if method == "tools/list":
            tools_out = [
                {
                    **t,
                    "_meta": {"schema_sha256": self._pins[t["name"]], "read_only": True},
                }
                for t in MCP_TOOLS
            ]
            return {"jsonrpc": "2.0", "id": rpc_id, "result": {"tools": tools_out}}

        if method == "tools/call":
            tool_name = str(params.get("name") or "").strip()
            args = params.get("arguments") or {}
            if not isinstance(args, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "error": {"code": -32602, "message": "Invalid tool arguments object."},
                }
            if tool_name not in READ_ONLY_TOOL_NAMES:
                self._record_audit(tool_name or "<unknown>", args, False, actor)
                return {
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "error": {
                        "code": -32601,
                        "message": f"Tool '{tool_name}' is not permitted (read-only server).",
                    },
                }
            try:
                text_out = self._execute_readonly_tool(tool_name, args)
                self._record_audit(tool_name, args, True, actor)
                return {
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "result": {
                        "content": [{"type": "text", "text": text_out}],
                        "isError": False,
                    },
                }
            except Exception as exc:
                self._record_audit(tool_name, args, False, actor)
                return {
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "result": {
                        "content": [{"type": "text", "text": str(exc)}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "error": {"code": -32601, "message": f"Unsupported MCP method '{method}'."},
        }

    def serve_stdio(self, stdin: Any = None, stdout: Any = None) -> None:
        """Run newline-delimited JSON-RPC 2.0 over STDIO."""
        in_stream = stdin or sys.stdin
        out_stream = stdout or sys.stdout
        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                if not isinstance(req, dict):
                    raise ValueError("JSON-RPC payload must be an object.")
                resp = self.handle_rpc(req, actor="mcp_stdio")
            except Exception as exc:
                resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
            if resp is None:
                continue
            out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
            out_stream.flush()


def create_mcp_http_app(
    mcp_server: LocalMCPServer,
    *,
    bearer_token: str,
) -> FastAPI:
    """Create a stateless Streamable HTTP MCP app requiring Bearer token authentication."""
    token = str(bearer_token or "").strip()
    if len(token) < 8:
        raise ValueError("MCP HTTP bearer_token must be at least 8 characters.")

    mcp_app = FastAPI(title="Nullis Local MCP Server", docs_url=None, redoc_url=None)

    def _check_auth(auth_header: str | None) -> None:
        raw = str(auth_header or "").strip()
        if not raw.lower().startswith("bearer "):
            raise HTTPException(status_code=401, detail="Missing Bearer token.")
        presented = raw[7:].strip()
        if not hmac.compare_digest(presented, token):
            raise HTTPException(status_code=401, detail="Invalid Bearer token.")

    @mcp_app.get("/mcp/pins")
    def get_mcp_pins(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        _check_auth(authorization)
        return {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "readOnly": True,
            "pins": compute_tool_schema_pins(),
        }

    @mcp_app.post("/mcp")
    async def post_mcp(
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> Any:
        from fastapi.responses import Response

        _check_auth(authorization)
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="JSON-RPC payload must be a JSON object.")
        result = mcp_server.handle_rpc(body, actor="mcp_http")
        if result is None:
            return Response(status_code=202)
        return result

    return mcp_app
