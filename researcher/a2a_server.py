from dotenv import load_dotenv
load_dotenv()

import os
import sys
import secrets

import uvicorn
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill

from a2a_executor import ResearcherExecutor

HOST = os.getenv("HOST", "0.0.0.0")                
PORT = int(os.getenv("PORT", "9999"))               
PUBLIC_URL = os.getenv("PUBLIC_URL", f"http://127.0.0.1:{PORT}").rstrip("/")
API_KEYS = {k.strip() for k in os.getenv("A2A_API_KEY", "").split(",") if k.strip()}
ALLOW_NO_AUTH = os.getenv("A2A_ALLOW_NO_AUTH") == "1"  # for local

if not API_KEYS and not ALLOW_NO_AUTH:
    sys.exit(
        "A2A_API_KEY is not set. Generate one with:\n"
        '  python -c "import secrets; print(secrets.token_urlsafe(32))"\n'
        "or set A2A_ALLOW_NO_AUTH=1 for local development only."
    )


# authentication
class ApiKeyMiddleware(BaseHTTPMiddleware):
    """Require an x-api-key header on everything except the public agent card."""

    async def dispatch(self, request, call_next):
        if request.url.path.startswith("/.well-known/"):   # discovery stays public
            return await call_next(request)
        if API_KEYS:
            supplied = request.headers.get("x-api-key", "").encode()
            if not any(secrets.compare_digest(supplied, k.encode()) for k in API_KEYS):
                return JSONResponse({"error": "unauthorized"}, status_code=401)
        return await call_next(request)



skill = AgentSkill(
    id="web_research",
    name="Web Research",
    description="Researches a question on the web and returns sourced findings as JSON.",
    tags=["research", "web", "citations"],
    examples=["Evaluate the best coffee shops in San Francisco based on coffee quality"],
    input_modes=["text/plain"],
    output_modes=["application/json"],
)

card = AgentCard(
    name="Researcher Agent",
    description="Searches the web and returns structured, sourced findings for a writer.",
    version="0.1.0",
    default_input_modes=["text/plain"],
    default_output_modes=["application/json"],
    capabilities=AgentCapabilities(streaming=False),
    supported_interfaces=[
        AgentInterface(
            protocol_binding="JSONRPC",
            protocol_version="1.0",
            url=PUBLIC_URL,
        )
    ],
    skills=[skill],
)


handler = DefaultRequestHandler(
    agent_executor=ResearcherExecutor(),
    task_store=InMemoryTaskStore(),
    agent_card=card,
)

app = Starlette(
    routes=[
        *create_agent_card_routes(card),
        *create_jsonrpc_routes(handler, "/"),
    ],
    middleware=[Middleware(ApiKeyMiddleware)],
)

if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, proxy_headers=True, forwarded_allow_ips="*")