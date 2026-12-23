# SPDX-FileCopyrightText: 2026 Toaster Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Model Context Protocol server core: JSON-RPC in, JSON-RPC out. Independent of `bpy`.

Two eras of the protocol are served side by side:

- Legacy (up to 2025-11-25): the client opens with `initialize`.
- Modern (2026-07-28): no handshake, every request names its version in `_meta`
  and `server/discover` describes the server.
"""

__all__ = (
    "Registry",
    "Server",
    "Tool",
    "ToolError",
)

import json
import math
import traceback

LEGACY_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
MODERN_VERSIONS = ("2026-07-28",)

META = "io.modelcontextprotocol/"

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
UNSUPPORTED_VERSION = -32022


class ToolError(Exception):
    """A tool could not do what was asked. The message goes to the assistant."""


class RpcError(Exception):
    def __init__(self, code, message, data=None):
        super().__init__(message)
        self.code = code
        self.data = data


# -----------------------------------------------------------------------------
# Tools

class Tool:
    __slots__ = ("name", "title", "description", "schema", "func", "read_only", "destructive", "undo")

    def __init__(self, func, name, title, description, properties, required, read_only, destructive, undo):
        self.func = func
        self.name = name
        self.title = title
        self.description = description
        self.schema = {"type": "object", "properties": properties, "additionalProperties": False}
        if required:
            self.schema["required"] = list(required)
        self.read_only = read_only
        self.destructive = destructive
        self.undo = undo

    def describe(self):
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "inputSchema": self.schema,
            "annotations": {
                "readOnlyHint": self.read_only,
                "destructiveHint": self.destructive,
                "openWorldHint": False,
            },
        }


class Registry:
    def __init__(self):
        self.tools = {}

    def tool(self, title, description, properties=None, required=(), *, read_only=False, destructive=False, undo=None):
        """
        Decorator: the function becomes a tool with its own name.

        `undo` says if a call makes an undo step, by default every tool that is not read only.
        """
        def decorate(func):
            name = func.__name__
            assert name not in self.tools, name
            self.tools[name] = Tool(
                func, name, title, description, properties or {}, required,
                read_only, destructive, (not read_only) if undo is None else undo,
            )
            return func
        return decorate


_TYPES = {
    "string": str,
    "boolean": bool,
    "object": dict,
    "array": (list, tuple),
}


def _type_ok(value, name):
    if name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if name == "integer":
        return not isinstance(value, bool) and (
            isinstance(value, int) or (isinstance(value, float) and value.is_integer()))
    return isinstance(value, _TYPES[name])


def validate(value, schema, path=""):
    """Checks a value against the subset of JSON Schema the tools use. Messages say what would be accepted."""
    where = path or "arguments"
    if (kind := schema.get("type")) and not _type_ok(value, kind):
        raise ToolError("{:s}: expected {:s}, got {!r}".format(where, kind, value))
    if "enum" in schema and value not in schema["enum"]:
        raise ToolError("{:s}: {!r} is not one of {:s}".format(where, value, ", ".join(map(str, schema["enum"]))))
    if kind in {"number", "integer"}:
        if "minimum" in schema and value < schema["minimum"]:
            raise ToolError("{:s}: must be at least {}".format(where, schema["minimum"]))
        if "maximum" in schema and value > schema["maximum"]:
            raise ToolError("{:s}: must be at most {}".format(where, schema["maximum"]))
    elif kind == "array":
        lo, hi = schema.get("minItems", 0), schema.get("maxItems", math.inf)
        if not lo <= len(value) <= hi:
            count = str(lo) if lo == hi else "{} to {}".format(lo, hi) if hi != math.inf else "at least {}".format(lo)
            raise ToolError("{:s}: needs {:s} items, got {:d}".format(where, count, len(value)))
        if "items" in schema:
            for i, item in enumerate(value):
                validate(item, schema["items"], "{:s}[{:d}]".format(where, i))
    elif kind == "object":
        props = schema.get("properties", {})
        prefix = path + "." if path else ""
        for name in schema.get("required", ()):
            if name not in value:
                raise ToolError("Missing argument \"{:s}{:s}\"".format(prefix, name))
        if schema.get("additionalProperties") is False:
            for name in value:
                if name not in props:
                    raise ToolError("Unknown argument \"{:s}{:s}\". Accepted: {:s}".format(
                        prefix, name, ", ".join(props) or "none"))
        for name, item in value.items():
            if name in props:
                validate(item, props[name], prefix + name)


def clean(value):
    """Makes a result safe for JSON: no NaN or infinity, plain containers, short floats."""
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        return float("{:.6g}".format(value)) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [clean(v) for v in value]
    # Also vectors and matrices, which have no `__iter__`.
    if hasattr(value, "__len__") and hasattr(value, "__getitem__") and not isinstance(value, bytes):
        return [clean(v) for v in value]
    if hasattr(value, "__float__"):
        return clean(float(value))
    return str(value)


# -----------------------------------------------------------------------------
# Server

class Server:
    """
    `call(tool, arguments)` runs a tool and returns `(data, images)`, where images is a
    list of `(mime_type, base64_text)`.
    """

    def __init__(self, registry, call, *, name, title, version, guide, resources=None, prompts=None):
        self.registry = registry
        self.call = call
        self.info = {"name": name, "title": title, "version": version}
        self.guide = guide
        # URI -> (name, mime type, function that returns text)
        self.resources = resources or {}
        # name -> (title, description, [(argument, description, required)], function(arguments) -> text)
        self.prompts = prompts or {}

    @property
    def capabilities(self):
        return {"tools": {}, "resources": {}, "prompts": {}}

    # Transport entry point.

    def handle_line(self, line):
        """One message in, the answer as text out, or None when there is none."""
        try:
            message = json.loads(line)
        except ValueError as ex:
            return json.dumps(self._error(None, PARSE_ERROR, "Invalid JSON: {:s}".format(str(ex))))
        answer = self.handle(message)
        return None if answer is None else json.dumps(answer, ensure_ascii=False, separators=(",", ":"))

    def handle(self, message):
        if not isinstance(message, dict) or not isinstance(message.get("method"), str):
            if isinstance(message, dict) and ("result" in message or "error" in message):
                return None  # An answer to nothing that was asked.
            return self._error(None, INVALID_REQUEST, "Not a JSON-RPC request")
        if "id" not in message:
            return None  # Notifications need no action.
        ident = message["id"]
        params = message.get("params") or {}
        try:
            if not isinstance(params, dict):
                raise RpcError(INVALID_PARAMS, "params must be an object")
            modern = self._modern(message["method"], params)
            result = self._dispatch(message["method"], params, modern)
            if modern:
                result = {"resultType": "complete", **result}
                result["_meta"] = {META + "serverInfo": self.info}
            return {"jsonrpc": "2.0", "id": ident, "result": result}
        except RpcError as ex:
            return self._error(ident, ex.code, str(ex), ex.data)
        except Exception as ex:
            traceback.print_exc()
            return self._error(ident, INTERNAL_ERROR, "{:s}: {:s}".format(type(ex).__name__, str(ex)))

    @staticmethod
    def _error(ident, code, message, data=None):
        error = {"code": code, "message": message}
        if data is not None:
            error["data"] = data
        return {"jsonrpc": "2.0", "id": ident, "error": error}

    @staticmethod
    def _modern(method, params):
        meta = params.get("_meta")
        version = meta.get(META + "protocolVersion") if isinstance(meta, dict) else None
        if version is None:
            if method == "server/discover":
                raise RpcError(INVALID_PARAMS, "_meta needs " + META + "protocolVersion")
            return False
        if version not in MODERN_VERSIONS:
            raise RpcError(
                UNSUPPORTED_VERSION, "Unsupported protocol version",
                {"supported": list(MODERN_VERSIONS), "requested": version},
            )
        return True

    def _dispatch(self, method, params, modern):
        cache = {"ttlMs": 3600000, "cacheScope": "private"} if modern else {}
        if method == "initialize" and not modern:
            asked = params.get("protocolVersion")
            return {
                "protocolVersion": asked if asked in LEGACY_VERSIONS else LEGACY_VERSIONS[0],
                "capabilities": self.capabilities,
                "serverInfo": self.info,
                "instructions": self.guide,
            }
        if method == "server/discover":
            return {
                "supportedVersions": list(MODERN_VERSIONS),
                "capabilities": self.capabilities,
                "instructions": self.guide,
                **cache,
            }
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": [t.describe() for t in self.registry.tools.values()], **cache}
        if method == "tools/call":
            return self._tools_call(params)
        if method == "resources/list":
            return {
                "resources": [
                    {"uri": uri, "name": name, "mimeType": mime}
                    for uri, (name, mime, _func) in self.resources.items()
                ],
                **cache,
            }
        if method == "resources/templates/list":
            return {"resourceTemplates": [], **cache}
        if method == "resources/read":
            uri = params.get("uri")
            if uri not in self.resources:
                raise RpcError(INVALID_PARAMS, "Unknown resource \"{!s}\"".format(uri), {"uri": uri})
            _name, mime, func = self.resources[uri]
            if modern:
                cache["ttlMs"] = 0  # The scene changes at any time.
            return {"contents": [{"uri": uri, "mimeType": mime, "text": func()}], **cache}
        if method == "prompts/list":
            return {
                "prompts": [
                    {
                        "name": name, "title": title, "description": description,
                        "arguments": [{"name": a, "description": d, "required": r} for a, d, r in args],
                    }
                    for name, (title, description, args, _func) in self.prompts.items()
                ],
                **cache,
            }
        if method == "prompts/get":
            name = params.get("name")
            if name not in self.prompts:
                raise RpcError(INVALID_PARAMS, "Unknown prompt \"{!s}\"".format(name))
            _title, description, args, func = self.prompts[name]
            given = params.get("arguments") or {}
            for arg, _desc, required in args:
                if required and not given.get(arg):
                    raise RpcError(INVALID_PARAMS, "Missing argument \"{:s}\"".format(arg))
            return {
                "description": description,
                "messages": [{"role": "user", "content": {"type": "text", "text": func(given)}}],
            }
        raise RpcError(METHOD_NOT_FOUND, "Unknown method \"{:s}\"".format(method))

    def _tools_call(self, params):
        tool = self.registry.tools.get(params.get("name"))
        if tool is None:
            raise RpcError(INVALID_PARAMS, "Unknown tool \"{!s}\"".format(params.get("name")))
        arguments = params.get("arguments") or {}
        try:
            validate(arguments, tool.schema)
            data, images = self.call(tool, arguments)
        except ToolError as ex:
            return self._failed(str(ex))
        except Exception as ex:
            traceback.print_exc()
            return self._failed("{:s}: {:s}".format(type(ex).__name__, str(ex).strip()))
        data = clean(data)
        content = [{"type": "text", "text": json.dumps(data, ensure_ascii=False, separators=(",", ":"))}]
        content += [{"type": "image", "mimeType": mime, "data": text} for mime, text in images]
        return {"content": content, "structuredContent": data, "isError": False}

    @staticmethod
    def _failed(message):
        return {"content": [{"type": "text", "text": message}], "isError": True}
