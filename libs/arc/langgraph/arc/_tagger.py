"""A thin `ctypes` binding of the Arc Tagger C library."""

from __future__ import annotations

import ctypes
import json
import os
import sys
from pathlib import Path
from typing import Any

_LIBRARY = {"darwin": "libarctag.dylib", "win32": "arctag.dll"}.get(
    sys.platform, "libarctag.so"
)
_META = "arctag_meta.json"


class ArcTagger:
    """One Arc Tagger word stream. Not thread-safe: use one per conversation.

    Args:
        home: A built checkout of https://github.com/WhissleAI/arc-tagger-c with its
            model files. Defaults to `$ARCTAG_HOME`.
        config: Name of a file in the checkout's `configs/`, without `.json`. Defaults to
            `bank_calls` for the banking model, else `contact_center`.
        model: `"standard"`, or the name of a folder in the checkout's `models/`, such as
            `"banking"`, or a folder's path. Defaults to `$ARCTAG_MODEL`, else standard.
    """

    _handle: int | None = None

    def __init__(
        self,
        home: str | os.PathLike[str] | None = None,
        config: str | None = None,
        model: str | os.PathLike[str] | None = None,
    ) -> None:
        where = home or os.environ.get("ARCTAG_HOME")
        if not where:
            raise ValueError(
                "Pass `home`, or set ARCTAG_HOME, to an arc-tagger-c checkout"
            )
        root = Path(where)
        path = next(
            (
                p
                for d in ("build", "build/Release")
                if (p := root / d / _LIBRARY).is_file()
            ),
            None,
        )
        if path is None:
            raise FileNotFoundError(
                f"{_LIBRARY} not found in {root / 'build'}: build it first"
            )
        choice = str(model or os.environ.get("ARCTAG_MODEL") or "standard")
        folder = Path(choice)
        if choice.isidentifier() and not (folder / _META).is_file():
            folder = root / ("model" if choice == "standard" else f"models/{choice}")
        if not (folder / _META).is_file():
            raise FileNotFoundError(
                f"No Arc Tagger model at {folder}: fetch it with the checkout's scripts"
            )
        if config is None:
            config = "bank_calls" if folder.name == "banking" else "contact_center"
        pointer, text = ctypes.c_void_p, ctypes.c_char_p
        lib = self._lib = ctypes.CDLL(str(path))
        for name, args, result in (
            ("arctag_create_from_config", [text, text, text, ctypes.c_size_t], pointer),
            ("arctag_push_words", [pointer, text], ctypes.c_int),
            ("arctag_poll", [pointer], pointer),
            ("arctag_reset", [pointer], None),
            ("arctag_last_error", [pointer], text),
            ("arctag_free_str", [pointer], None),
            ("arctag_destroy", [pointer], None),
        ):
            function = getattr(lib, name)
            function.argtypes, function.restype = args, result
        error = ctypes.create_string_buffer(512)
        self._handle = lib.arctag_create_from_config(
            str(folder).encode(),
            str(root / "configs" / f"{config}.json").encode(),
            error,
            len(error),
        )
        if not self._handle:
            raise RuntimeError(f"Arc Tagger did not load: {error.value.decode()}")

    def _open(self) -> int:
        if not self._handle:
            raise RuntimeError("Arc Tagger is closed")
        return self._handle

    def _fail(self, what: str) -> RuntimeError:
        return RuntimeError(
            f"{what}: {self._lib.arctag_last_error(self._handle).decode()}"
        )

    def read(self, word: str, index: int, speaker: str, end: bool) -> dict[str, Any]:
        """Add one word at `index` and return what changed. `end` closes the turn."""
        payload = {
            "words": [{"w": word, "spk": speaker}],
            "from": index,
            "endpoint": end,
        }
        handle = self._open()
        if self._lib.arctag_push_words(handle, json.dumps(payload).encode()) != 0:
            raise self._fail("Arc Tagger rejected a word")
        result = self._lib.arctag_poll(handle)
        if not result:
            raise self._fail("Arc Tagger gave no reading")
        try:
            return json.loads(ctypes.string_at(result).decode("utf-8", "replace"))
        finally:
            self._lib.arctag_free_str(result)

    def reset(self) -> None:
        """Forget the conversation."""
        self._lib.arctag_reset(self._open())

    def close(self) -> None:
        """Free the stream. Safe to call twice."""
        if self._handle:
            self._lib.arctag_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()
