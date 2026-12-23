# SPDX-FileCopyrightText: 2026 Toaster Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Ways for an MCP client to reach the server.

- `serve_stdio`: standard input and output of a process without a window.
- `LiveServer`: a local socket in the open window. Requests are answered on the main thread.
- `relay`: joins standard input and output to the socket of an open window.
"""

__all__ = (
    "LiveServer",
    "connect_live",
    "relay",
    "serve_stdio",
    "socket_path",
    "take_stdout",
)

import os
import queue
import socket
import stat
import sys
import tempfile
import threading

LIVE_SUPPORTED = hasattr(socket, "AF_UNIX") and hasattr(os, "getuid")

# A message holds at most this much. Pictures only travel in answers, so requests are small.
MAX_REQUEST = 1 << 26


def socket_path():
    """A path that only this user can reach."""
    base = os.environ.get("XDG_RUNTIME_DIR")
    if base and os.path.isdir(base):
        return os.path.join(base, "toaster-mcp.sock")
    base = os.path.join(tempfile.gettempdir(), "toaster-{:d}".format(os.getuid()))
    os.makedirs(base, mode=0o700, exist_ok=True)
    info = os.lstat(base)
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise OSError("{:s} belongs to another user or is open to others".format(base))
    return os.path.join(base, "mcp.sock")


def connect_live():
    """A socket to the open window, or None."""
    if not LIVE_SUPPORTED:
        return None
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.connect(socket_path())
        return sock
    except OSError:
        sock.close()
        return None


# -----------------------------------------------------------------------------
# Standard input and output

def take_stdout():
    """
    Reserves standard output for the protocol and returns it as a binary file.
    Everything else that prints, C++ code included, goes to standard error.
    """
    sys.stdout.flush()
    out = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    return out


def _write_all(out, data):
    view = memoryview(data)
    while view:
        view = view[out.write(view):]


def serve_stdio(server, out):
    for line in sys.stdin.buffer:
        if not line.strip():
            continue
        answer = server.handle_line(line)
        if answer is not None:
            try:
                _write_all(out, answer.encode() + b"\n")
            except BrokenPipeError:
                return


def relay(sock, out):
    """Passes messages both ways until the client is done and has every answer."""
    def upstream():
        try:
            for line in sys.stdin.buffer:
                sock.sendall(line)
            sock.shutdown(socket.SHUT_WR)
        except OSError:
            pass

    threading.Thread(target=upstream, daemon=True).start()
    while data := sock.recv(1 << 16):
        _write_all(out, data)


# -----------------------------------------------------------------------------
# Socket in the window

class LiveServer:
    """Threads read and write the socket, `poll` answers on the thread that calls it."""

    def __init__(self, server):
        self.server = server
        self.requests = queue.SimpleQueue()
        self.clients = set()
        self.path = None
        self._listener = None

    def start(self):
        if not LIVE_SUPPORTED:
            raise OSError("This system has no local sockets. Use the server without a window")
        if (other := connect_live()) is not None:
            other.close()
            raise OSError("Another window already serves assistants")
        path = socket_path()
        try:
            os.unlink(path)  # Left over from a crash: nobody answered above.
        except FileNotFoundError:
            pass
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        # The socket must never be reachable for others, not even for a moment.
        mask = os.umask(0o177)
        try:
            listener.bind(path)
        finally:
            os.umask(mask)
        listener.listen(8)
        self.path = path
        self._listener = listener
        threading.Thread(target=self._accept, args=(listener,), daemon=True).start()

    def stop(self):
        if self._listener is None:
            return
        listener, self._listener = self._listener, None
        for sock in (listener, *list(self.clients)):
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()
        self.clients.clear()
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass

    @property
    def running(self):
        return self._listener is not None

    def _accept(self, listener):
        while True:
            try:
                sock, _address = listener.accept()
            except OSError:
                return
            self.clients.add(sock)
            threading.Thread(target=self._client, args=(sock,), daemon=True).start()

    def _client(self, sock):
        try:
            with sock.makefile("rb") as lines:
                while line := lines.readline(MAX_REQUEST):
                    if not line.endswith(b"\n") and len(line) >= MAX_REQUEST:
                        break
                    if not line.strip():
                        continue
                    answer = queue.SimpleQueue()
                    self.requests.put((line, answer))
                    text = answer.get()
                    if text is not None:
                        sock.sendall(text.encode() + b"\n")
        except (OSError, ValueError):
            pass
        finally:
            self.clients.discard(sock)
            sock.close()

    def poll(self, budget=8):
        """Answers waiting requests. Returns how many there were."""
        for count in range(budget):
            try:
                line, answer = self.requests.get_nowait()
            except queue.Empty:
                return count
            text = None
            try:
                text = self.server.handle_line(line)
            finally:
                answer.put(text)
        return budget
