"""Errors as JSON: every error response is {"error": {"code", "message", "request_id"}}, with the right status.

No traceback, file path or secret is ever sent: an unexpected error is logged with its traceback and the request id,
and the caller gets the request id to quote.
"""

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from langchain_core.exceptions import ModelError
from starlette.exceptions import HTTPException as StarletteHTTPException

from caseresolver.errors import CaseResolverError, ConfigurationError
from caseresolver.logs import get_logger
from caseresolver.processing import NotHeldError, NotWaitingError
from caseresolver.store import StoreError
from caseresolver.wins import WinAlreadyDecidedError, WinError

HTTP_CODES = {401: "unauthorized", 404: "not_found", 405: "method_not_allowed"}


class ApiError(Exception):
    """An error with a status, a short code and a message that is safe to show to the caller."""

    def __init__(self, status: int, code: str, message: str, headers: dict[str, str] | None = None) -> None:
        super().__init__(message)
        self.status, self.code, self.message, self.headers = status, code, message, headers


def error_response(
    request: Request, status: int, code: str, message: str, headers: dict[str, str] | None = None
) -> JSONResponse:
    body = {"error": {"code": code, "message": message, "request_id": getattr(request.state, "request_id", "")}}
    return JSONResponse(body, status_code=status, headers=headers)


def status_for(error: CaseResolverError) -> tuple[int, str]:
    """Case Resolver's own errors as HTTP statuses: conflicts with the current state are 409, bad input 4xx."""
    if isinstance(error, NotWaitingError | NotHeldError | WinAlreadyDecidedError | StoreError):
        return 409, "conflict"
    if isinstance(error, WinError):
        return 422, "invalid_decision"
    if isinstance(error, ConfigurationError):
        return 400, "bad_model_settings"  # a caller's X-Model/X-Model-Key (the server's own settings fail at start)
    return 500, "server_error"  # broken company data or help files: the server's problem, not the caller's


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def api_error(request: Request, error: ApiError) -> JSONResponse:
        return error_response(request, error.status, error.code, error.message, error.headers)

    @app.exception_handler(CaseResolverError)
    async def our_error(request: Request, error: CaseResolverError) -> JSONResponse:
        status, code = status_for(error)
        return error_response(request, status, code, str(error))

    @app.exception_handler(ModelError)
    async def model_error(request: Request, error: ModelError) -> JSONResponse:
        # only a call outside processing gets here (processing holds the message instead); no provider details
        return error_response(request, 502, "model_error", f"The model call failed ({type(error).__name__}).")

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in e['loc'] if part != 'body')}: {e['msg']}" for e in error.errors()
        )
        return error_response(request, 422, "invalid_request", f"The request is invalid: {problems}.")

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, error: StarletteHTTPException) -> JSONResponse:
        message = error.detail if isinstance(error.detail, str) else "Request failed."
        return error_response(request, error.status_code, HTTP_CODES.get(error.status_code, "error"), message)


def unexpected_error(request: Request, error: Exception) -> JSONResponse:
    """Any other exception: logged with its traceback and the request id; the caller gets only the request id.

    Called by the request middleware: Starlette handles plain exceptions outside the middleware, which would lose
    the X-Request-ID header.
    """
    get_logger().error(
        "http.unexpected_error",
        extra={"request_id": getattr(request.state, "request_id", ""), "error": type(error).__name__},
        exc_info=error,
    )
    return error_response(
        request, 500, "internal_error", "Something went wrong. Quote the request id if you report it."
    )
