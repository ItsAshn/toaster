# SPDX-FileCopyrightText: 2026 Toaster Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Work in other processes: rendering, encoding and simulation.
"""

import json
import os
import re
import subprocess
import sys
import time

import bpy

from .common import integer, number, text, tool
from .protocol import ToolError

_jobs = {}


class Job:
    """
    A process with a folder for its log. Jobs of the render script tell their progress in `status.json`,
    others through `progress`, a regular expression that is looked up in the log. It has a group for what is done and
    another for the total, unless `info` tells it.
    """

    def __init__(self, kind, folder, command, *, progress=None, info=None, env=None):
        self.kind, self.folder, self.info = kind, folder, info or {}
        self.progress = re.compile(progress) if progress else None
        self.started = time.time()
        self.log = os.path.join(folder, "log.txt")
        self.was_cancelled = False
        with open(self.log, "wb") as fh:
            # A session of its own: the job goes on when the assistant or the window closes.
            self.process = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT,
                env={**os.environ, **(env or {})}, start_new_session=(os.name != "nt"))
        count = sum(j.kind == kind for j in _jobs.values()) + 1
        self.ident = "{:s}-{:d}".format(kind, count)
        _jobs[self.ident] = self

    def tail(self, size=3000):
        with open(self.log, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - size))
            return fh.read().decode("utf-8", "replace")

    def status(self):
        code = self.process.poll()
        data = {"job": self.ident, "folder": self.folder, **self.info}
        path = os.path.join(self.folder, "status.json")
        if self.progress is None and os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                data.update({k: v for k, v in json.load(fh).items() if k not in {"pid", "updated", "started"}})
        elif self.progress is not None:
            found = self.progress.findall(self.tail(100_000))
            last = found[-1] if found else 0
            data["done"], data["total"] = map(int, last if isinstance(last, tuple) else (last, self.info.get("total", 0)))
            if code is None:
                data["last"] = self.tail(200).strip().rpartition("\n")[2]
        if code is None:
            data["state"] = "running"
        elif self.was_cancelled:
            data["state"] = "cancelled"
        elif code != 0:
            data["state"] = "failed"
            data["log"] = self.tail(1500)
        elif data.get("state") in {None, "running"}:
            data["state"] = "done"
        data["seconds"] = round((time.time() if code is None else self.ended()) - self.started, 1)
        return data

    def ended(self):
        if not hasattr(self, "_ended"):
            self._ended = time.time()
        return self._ended

    def cancel(self):
        self.was_cancelled = True
        self.process.terminate()
        try:
            self.process.wait(5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


def start_script(kind, folder, task, info):
    """Starts the render script in a second Toaster, or in Python when this is the bpy module."""
    with open(os.path.join(folder, "job.json"), "w", encoding="utf-8") as fh:
        json.dump(task, fh, indent=1)
    script = os.path.join(os.path.dirname(__file__), "render_job.py")
    if bpy.app.binary_path:
        command = [bpy.app.binary_path, "--background", "--factory-startup", "--python-exit-code", "1",
                   "--python", script, "--", folder]
    else:
        command = [sys.executable, script, "--", folder]
    return Job(kind, folder, command, info=info)


def new_folder(kind):
    from .common import work_folder
    base = work_folder("toaster_jobs")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for n in range(1000):
        path = os.path.join(base, "{:s}-{:s}{:s}".format(kind, stamp, "-{:d}".format(n) if n else ""))
        try:
            os.mkdir(path)
            return path
        except FileExistsError:
            continue
    raise ToolError("Cannot make a folder in {:s}".format(base))


def running():
    return [j for j in _jobs.values() if j.process.poll() is None]


def get(ident):
    if ident not in _jobs:
        raise ToolError("No job \"{:s}\". There are: {:s}".format(ident, ", ".join(_jobs) or "none"))
    return _jobs[ident]


@tool(
    "Jobs",
    "Progress of background jobs. With wait, answers as soon as the job ends, or after that many seconds. "
    "With a window it answers at once.",
    {
        "job": text("Default: all jobs of this session"),
        "wait": number("Seconds to wait for the end of the job", minimum=0, maximum=600),
        "log": integer("Characters from the end of the log", minimum=0, maximum=20000),
    },
    read_only=True,
)
def jobs(job="", wait=0, log=0):
    found = get(job) if job else None
    if bpy.app.background:  # A window must not freeze.
        end = time.monotonic() + wait
        for task in [found] if found else running():
            try:
                task.process.wait(max(0.0, end - time.monotonic()))
            except subprocess.TimeoutExpired:
                break
    if found is None:
        return {"jobs": [j.status() for j in _jobs.values()]}
    data = found.status()
    if log:
        data["log"] = found.tail(log)
    return data


@tool("Cancel job", "Stops a background job. Finished frames stay, and starting the same render again goes on there.",
      {"job": text("Job")}, ("job",), destructive=True, undo=False)
def cancel_job(job):
    found = get(job)
    if found.process.poll() is None:
        found.cancel()
    return found.status()
