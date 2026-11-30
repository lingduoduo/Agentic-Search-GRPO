"""Admin endpoints for offline parameter optimization.

POST /internal/optimize/bm25-tune       → BM25Params JSON
POST /internal/optimize/fusion-weights  → FusionWeights JSON
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import asdict

from fastapi import APIRouter, Depends

from src.internal.core.retrievers.bm25_tuner import BM25Tuner
from src.internal.core.retrievers.fusion_learner import FusionLearner
from src.internal.core.retrievers.fusion import FusionWeights
from src.internal.schema.retrieval_schema import BM25TuneRequest, FusionWeightsRequest
from src.internal.service.retrieval_service import _make_service

logger = logging.getLogger(__name__)


def create_optimize_router(require_admin: Callable | None = None) -> APIRouter:
    deps = [Depends(require_admin)] if require_admin is not None else []
    router = APIRouter(prefix="/internal/optimize", dependencies=deps)

    @router.post("/bm25-tune")
    def bm25_tune(req: BM25TuneRequest) -> dict:
        def factory(k1, b):
            return _make_service(bm25_k1=k1, bm25_b=b)

        tuner = BM25Tuner(factory)
        params = tuner.grid_search(
            req.qa_pairs_path,
            k1_range=req.k1_range,
            b_range=req.b_range,
        )
        return asdict(params)

    @router.post("/fusion-weights")
    def fusion_weights(req: FusionWeightsRequest) -> dict:
        def factory(w_s, w_d):
            return _make_service(fusion_weights=FusionWeights(w_s, w_d))

        learner = FusionLearner(factory)
        weights = learner.fit(req.qa_pairs_path, w_sparse_range=req.w_sparse_range)
        return asdict(weights)

    return router
