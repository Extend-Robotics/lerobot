# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Non-blocking, line-oriented stdin reading.

By default the listener assembles whole typed lines in canonical mode. An optional
hotkey callback enables immediate keypresses outside slash commands. The listener must be
the stream's *sole* consumer: it reads the file descriptor directly with ``os.read``,
so bytes already buffered by e.g. an earlier ``input()`` call are invisible to it.

Reading works over SSH, headless (no display server, unlike the ``pynput`` keyboard
backend) and from piped stdin.
"""

from __future__ import annotations

import codecs
import logging
import os
import select
import sys
from collections.abc import Callable
from threading import Thread
from typing import IO

logger = logging.getLogger(__name__)


class StdinCommandListener:
    """Daemon thread that reads input lines and forwards them to a callback.

    On POSIX the reader polls the stream with ``select`` so ``stop()`` can end the
    thread promptly; elsewhere (or for file-like objects without a file descriptor) it
    falls back to a blocking ``readline`` daemon thread that dies with the process.
    Blank lines are skipped; end-of-file and unexpected read errors trigger ``on_eof``,
    so a dead command channel never leaves the consumer waiting.
    """

    def __init__(
        self,
        on_line: Callable[[str], None],
        on_eof: Callable[[], None] | None = None,
        stream: IO[str] | IO[bytes] | None = None,
        poll_interval_s: float = 0.2,
        on_key: Callable[[str], None] | None = None,
    ) -> None:
        self._on_line = on_line
        self._on_eof = on_eof
        self._on_key = on_key
        self._terminal_attrs = None
        # sys.stdin can itself be None (pythonw, daemonized processes).
        self._stream = stream if stream is not None else sys.stdin
        self._poll_interval_s = poll_interval_s
        self._running = False
        self._thread: Thread | None = None
        self._use_select = False
        if os.name == "posix":
            try:
                self._stream.fileno()
                self._use_select = True
            except (OSError, ValueError, AttributeError):
                pass

    def start(self) -> None:
        """Start the reader thread (idempotent).

        Callbacks fire on the reader thread — except with a missing stream
        (``sys.stdin`` is ``None``), where ``on_eof`` fires synchronously here.
        """
        if self._thread is not None:
            return
        if self._stream is None:
            logger.warning("No stdin available for command input — treating as EOF")
            self._emit_eof()
            return
        if self._on_key is not None and self._use_select and self._stream.isatty():
            import termios
            import tty

            fd = self._stream.fileno()
            self._terminal_attrs = termios.tcgetattr(fd)
            tty.setcbreak(fd, termios.TCSANOW)
        self._running = True
        self._thread = Thread(target=self._run, daemon=True, name="StdinCommandListener")
        self._thread.start()
        if not self._use_select:
            logger.info("stdin listener running in blocking mode (select unavailable for this stream)")

    def stop(self) -> None:
        """Stop the reader thread.

        Blocking-mode threads may be stuck inside ``readline`` and cannot be joined;
        they are daemons and die with the process.  Late lines are ignored either way.
        """
        self._running = False
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive() and self._use_select:
            thread.join(timeout=1.0)
        if self._terminal_attrs is not None:
            import termios

            try:
                termios.tcsetattr(self._stream.fileno(), termios.TCSANOW, self._terminal_attrs)
            except (termios.error, OSError, ValueError):
                logger.warning("Unable to restore disconnected terminal")
            self._terminal_attrs = None

    def _run(self) -> None:
        try:
            if self._use_select:
                self._run_select()
            else:
                self._run_blocking()
        except Exception:
            # Losing the only input reader must also stop the controlled session.
            logger.exception("Input listener failed")
            self._emit_read_error()

    def _run_select(self) -> None:
        """Poll the file descriptor and split lines from raw bytes.

        Raw bytes rather than ``stream.readline()``: a buffered file object can slurp
        several lines at once, after which ``select`` reports the drained fd as
        not-ready and those lines would never be delivered.
        """
        try:
            fd = self._stream.fileno()
        except (OSError, ValueError):  # closed between construction and thread start
            self._emit_read_error()
            return
        buffer = b""
        command = ""
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        while self._running:
            try:
                ready, _, _ = select.select([fd], [], [], self._poll_interval_s)
            except (OSError, ValueError):  # stream closed underneath us
                self._emit_read_error()
                return
            if not ready:
                continue
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                self._emit_read_error()
                return
            if not self._running:
                return
            if chunk == b"":  # EOF: Ctrl-D or the piped input ended
                # A final command without trailing newline still counts.
                self._emit_line(buffer.decode(errors="replace"))
                self._emit_eof()
                return
            if self._on_key is not None:
                for char in decoder.decode(chunk):
                    if char == "\x04":  # Ctrl-D in cbreak mode
                        self._emit_eof()
                        return
                    if not command and char != "/":
                        self._on_key(char)
                        continue
                    if char in "\r\n":
                        self._echo("\n")
                        self._emit_line(command)
                        command = ""
                    elif char in "\x7f\x08\x15":
                        count = len(command) if char == "\x15" else 1
                        self._echo("\b \b" * count)
                        command = command[:-count]
                    elif char.isprintable():
                        command += char
                        self._echo(char)
                continue
            buffer += chunk
            while b"\n" in buffer:
                raw, buffer = buffer.split(b"\n", 1)
                self._emit_line(raw.decode(errors="replace"))

    def _echo(self, text: str) -> None:
        if self._terminal_attrs is not None:
            sys.stdout.write(text)
            sys.stdout.flush()

    def _run_blocking(self) -> None:
        while self._running:
            try:
                line = self._stream.readline()
            except (OSError, ValueError, AttributeError):
                self._emit_read_error()
                return
            if not self._running:
                return
            if not line:  # EOF: "" on text streams, b"" on bytes streams
                self._emit_eof()
                return
            self._emit_line(line if isinstance(line, str) else line.decode(errors="replace"))

    def _emit_line(self, line: str) -> None:
        line = line.strip()
        if not line:
            return
        try:
            self._on_line(line)
        except Exception:  # never let a handler error kill the reader thread
            logger.exception("Error while handling input line %r", line)

    def _emit_eof(self) -> None:
        logger.info("Input stream closed (EOF)")
        if self._on_eof is not None:
            try:
                self._on_eof()
            except Exception:
                logger.exception("Error while handling input EOF")

    def _emit_read_error(self) -> None:
        """Treat an unexpected read failure like EOF so consumers shut down.

        A deliberate ``stop()`` clears ``_running`` first and does not reach this.
        """
        if self._running:
            logger.warning("Input stream failed — treating as EOF")
            self._emit_eof()
