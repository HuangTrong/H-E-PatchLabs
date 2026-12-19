"""# MỚI (QA/SEC 2026-11-28, SEC-02 + SEC-09): loopback hardening around the unchanged ``streamlit run`` CLI.

``scripts/run_gui.py`` starts ``python -m src.gui.server_boot run src/gui/app.py --server.…`` instead of
``python -m streamlit run …``. This module changes two library behaviours inside that server process
only, then hands the same argv to Streamlit's own entry point (``streamlit.web.cli.main``, the call
``python -m streamlit`` makes):

* SEC-02 -- no egress when a page tries a cross-origin WebSocket. For an Origin that is not
  localhost/127.0.0.1 Streamlit asks ``streamlit.net_util.get_internal_ip()`` (UDP connect to 8.8.8.8:1)
  and ``get_external_ip()`` (HTTP, then HTTPS, to checkip.amazonaws.com; 1.61.1 and 1.65.0 retry it on
  every attempt) before it answers 403. The GUI binds 127.0.0.1, so the only address it serves is
  127.0.0.1 -- already in Streamlit's own allowlist -- and it has no external address: both functions
  answer that locally. No origin that was refused is accepted now; an origin equal to the machine's LAN
  or public IP is refused too (nothing legitimate uses one: the GUI is opened at http://127.0.0.1:<port>).
* SEC-09 -- anti-framing headers. Every HTTP response carries ``X-Frame-Options: SAMEORIGIN`` and a CSP
  limited to ``frame-ancestors 'self'; base-uri 'self'; form-action 'self'; object-src 'none'``. Scripts,
  styles, images, fonts and connections are not restricted, so the Streamlit frontend and the PatchLab
  component load exactly as before; WebSocket traffic is not touched.

Fail closed: if the installed Streamlit lacks one of these hooks, ``main`` returns ``EXIT_UNSUPPORTED``
before any socket is bound (``scripts/run_gui.py`` reports it) instead of serving without the
protections. Both hooks were verified on the pinned streamlit==1.65.0 (requirements.txt) and on 1.61.1.
No pipeline computation, artifact or schema is involved.
"""
from __future__ import annotations

from typing import Any, Awaitable, Callable

EXIT_UNSUPPORTED = 3  # locked against scripts/run_gui.HARDENING_UNAVAILABLE_EXIT by tests/test_gui_launcher.py
LOOPBACK_ADDRESS = "127.0.0.1"
SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"x-frame-options", b"SAMEORIGIN"),
    (b"content-security-policy", b"frame-ancestors 'self'; base-uri 'self'; form-action 'self'; object-src 'none'"),
)
_HEADER_NAMES = frozenset(name for name, _ in SECURITY_HEADERS)
_MARK = "_patchlab_security_headers"


class UnsupportedStreamlit(RuntimeError):
    """The installed Streamlit no longer exposes a hook this bootstrap relies on."""


def loopback_internal_ip() -> str:
    """Stands in for ``streamlit.net_util.get_internal_ip``: the only address the GUI server binds."""
    return LOOPBACK_ADDRESS


def no_external_ip() -> None:
    """Stands in for ``streamlit.net_util.get_external_ip``: never asks a remote service ("not found")."""
    return None


class SecurityHeadersMiddleware:
    """Pure ASGI middleware: puts SECURITY_HEADERS on every HTTP response start, and changes nothing else.

    No body buffering (streamed media stays streamed); non-HTTP scopes (websocket, lifespan) pass through.
    """

    def __init__(self, app: Callable[..., Awaitable[None]]) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Callable[[], Awaitable[Any]],
                       send: Callable[[dict[str, Any]], Awaitable[None]]) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                kept = [(bytes(name), bytes(value)) for name, value in message.get("headers") or ()
                        if bytes(name).lower() not in _HEADER_NAMES]
                message = {**message, "headers": [*kept, *SECURITY_HEADERS]}
            await send(message)

        await self.app(scope, receive, send_with_headers)


def harden(net_util: Any = None, starlette_app: Any = None) -> None:
    """Install both protections into the given (default: the installed) Streamlit modules; idempotent.

    Raises ``UnsupportedStreamlit`` -- and changes nothing -- when a hook is missing.
    """
    if net_util is None:
        from streamlit import net_util
    if starlette_app is None:
        from streamlit.web.server.starlette import starlette_app
    hooks = ((net_util, "get_internal_ip"), (net_util, "get_external_ip"),
             (starlette_app, "create_streamlit_middleware"))
    missing = [name for module, name in hooks if not callable(getattr(module, name, None))]
    if missing:
        raise UnsupportedStreamlit("Streamlit hooks unavailable: " + ", ".join(missing))
    net_util.get_internal_ip = loopback_internal_ip
    net_util.get_external_ip = no_external_ip
    original = starlette_app.create_streamlit_middleware
    if getattr(original, _MARK, False):
        return

    def create_streamlit_middleware() -> list[Any]:
        from starlette.middleware import Middleware
        # Outermost: responses of Streamlit's own middleware (path security, gzip) get the headers too.
        return [Middleware(SecurityHeadersMiddleware), *original()]

    setattr(create_streamlit_middleware, _MARK, True)
    starlette_app.create_streamlit_middleware = create_streamlit_middleware


def main() -> int:
    """Harden this process, then run Streamlit's CLI on this process's arguments (``run <app> --opts``)."""
    try:
        harden()
    except (ImportError, UnsupportedStreamlit) as error:
        from src.utils.logger import get_logger
        reason = str(error) if isinstance(error, UnsupportedStreamlit) else type(error).__name__
        get_logger("gui.server_boot").error(
            "Streamlit lacks the loopback hardening hooks (SEC-02/SEC-09): %s. Install the version pinned in "
            "requirements.txt.", reason)
        return EXIT_UNSUPPORTED
    from streamlit.web.cli import main as streamlit_main
    # Same call as ``python -m streamlit``: click reads sys.argv[1:] and leaves through SystemExit.
    streamlit_main(prog_name="streamlit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
