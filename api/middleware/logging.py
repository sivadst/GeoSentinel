import time

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware

from src.utils.logger import get_logger

logger = get_logger("api")

class LoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        start_time = time.time()

        response = await call_next(request)

        process_time = time.time() - start_time
        req_id = getattr(request.state, "request_id", "unknown")

        logger.info(f"Req: {req_id} | {request.method} {request.url.path} | {response.status_code} | {process_time:.4f}s")
        return response
