"""GET /api/admin/metrics — the process's own telemetry, readable in production.

The route-latency window and the per-stage (retrieval vs generation) window
are recorded in every web process, but until now were readable only behind
the dev-only debug router. This admin-gated read is the production surface
for them, alongside the feedback summary split by target.
"""

from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter, Depends

from src.internal.service.auth import AuthenticatedUser
from src.config import AppSettings
from src.internal.service.store_service import AgenticSearchStore
from src.internal.extension.observability.stage_metrics import STAGE_LATENCY
from src.pkg.resilience.circuit_breaker import breaker_snapshots
from src.internal.middleware.auth_middleware import make_require_admin
from src.internal.middleware.latency_logging import ROUTE_LATENCY


def create_metrics_router(db: AgenticSearchStore, settings: AppSettings) -> APIRouter:
    router = APIRouter(tags=["metrics"])
    require_admin = make_require_admin(settings)

    @router.get("/api/admin/metrics")
    def metrics(_: AuthenticatedUser = Depends(require_admin)) -> dict:
        """Route latency, per-stage latency, feedback rates by target, breakers."""
        return {
            "routes": ROUTE_LATENCY.snapshot(),
            "stages": STAGE_LATENCY.snapshot(),
            "feedback": db.get_feedback_summary(),
            "circuits": [asdict(s) for s in breaker_snapshots()],
        }

    return router
