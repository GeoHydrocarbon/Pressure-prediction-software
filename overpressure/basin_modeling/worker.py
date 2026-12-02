"""Isolated 1D Basin Modeling calculation worker; never imports Qt or torch."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import traceback

os.environ["MPLBACKEND"] = "Agg"

from .service import run_basin_job


def main() -> int:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        request = json.load(sys.stdin)
        config = request["config"]
        output_dir = request["output_dir"]
        export_formats = tuple(request.get("export_formats") or ("png",))

        def progress(message: str) -> None:
            print(
                json.dumps({"event": "stage", "message": message}, ensure_ascii=False),
                file=sys.__stdout__,
                flush=True,
            )

        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            out_dir, summary = run_basin_job(
                config,
                output_dir,
                export_formats=export_formats,
                progress=progress,
            )
        if log.getvalue():
            sys.stderr.write(log.getvalue())
        print(
            json.dumps(
                {"event": "completed", "path": str(out_dir), "summary": summary},
                ensure_ascii=False,
                allow_nan=False,
            ),
            flush=True,
        )
        return 0
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        print(
            json.dumps({"event": "error", "message": str(exc)}, ensure_ascii=False),
            flush=True,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
