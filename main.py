"""
Production API for Scalable RAG System
FastAPI with health checks, metrics, and async support
"""

import os
import time
from typing import Optional, List, Dict, Any
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, HTTPException, Depends, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field
import uvicorn

from rag_engine import ScalableRAGEngine, RAGResponse, create_rag_engine
from rate_limiter import RateLimitExceededError, CircuitBreakerOpenError
from monitoring import start_metrics_server, get_health_checker

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global engine instance
_engine: Optional[ScalableRAGEngine] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler"""
    global _engine
    
    # Startup
    logger.info("Starting RAG application...")
    _engine = create_rag_engine()
    
    # Start metrics server (separate port)
    start_metrics_server()
    
    yield
    
    # Shutdown
    logger.info("Shutting down RAG application...")


# Create FastAPI app
app = FastAPI(
    title="Production RAG API",
    description="Scalable RAG system with caching, rate limiting, and monitoring",
    version="1.0.0",
    lifespan=lifespan
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Dependency to get engine
def get_engine() -> ScalableRAGEngine:
    if _engine is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    return _engine


# Request timing middleware
@app.middleware("http")
async def add_timing_header(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(process_time)
    return response


# =============================================================================
# REQUEST/RESPONSE MODELS
# =============================================================================

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=20)
    filters: Optional[Dict[str, Any]] = None
    use_cache: bool = True


class QueryResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]
    metadata: Dict[str, Any]
    cached: bool


class DocumentsRequest(BaseModel):
    texts: List[str] = Field(..., min_items=1)
    metadatas: Optional[List[Dict[str, Any]]] = None


class HealthResponse(BaseModel):
    status: str
    timestamp: str
    checks: Dict[str, Any]


class MetricsResponse(BaseModel):
    circuit_breakers: Dict[str, Any]
    cache_stats: Dict[str, Any]


# =============================================================================
# API ENDPOINTS
# =============================================================================

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "service": "Production RAG API",
        "version": "1.0.0",
        "status": "running"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check(engine: ScalableRAGEngine = Depends(get_engine)):
    """
    Comprehensive health check endpoint
    Returns status of all system components
    """
    status = engine.get_health_status()
    
    overall_healthy = status["status"] == "healthy"
    
    if not overall_healthy:
        # Return 503 if unhealthy but still return the status
        raise HTTPException(
            status_code=503,
            detail=status
        )
    
    return status


@app.get("/health/live")
async def liveness():
    """Kubernetes liveness probe"""
    return {"status": "alive"}


@app.get("/health/ready")
async def readiness(engine: ScalableRAGEngine = Depends(get_engine)):
    """Kubernetes readiness probe"""
    status = engine.get_health_status()
    
    if status["status"] != "healthy":
        raise HTTPException(status_code=503, detail="Not ready")
    
    return {"status": "ready"}


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics(engine: ScalableRAGEngine = Depends(get_engine)):
    """Prometheus metrics endpoint"""
    return Response(
        content=engine.get_metrics(),
        media_type="text/plain; charset=utf-8"
    )


@app.get("/status")
async def status(engine: ScalableRAGEngine = Depends(get_engine)):
    """Get system status including circuit breakers"""
    return {
        "circuit_breakers": engine.get_circuit_states(),
        "health": engine.get_health_status()
    }


@app.post("/query", response_model=QueryResponse)
async def query(
    request: QueryRequest,
    engine: ScalableRAGEngine = Depends(get_engine)
):
    """
    Query the RAG system
    
    - Automatic caching of responses
    - Rate limiting applied
    - Circuit breaker protection
    """
    try:
        response = await engine.aquery(
            question=request.question,
            k=request.k,
            filters=request.filters
        )
        
        return QueryResponse(
            answer=response.answer,
            sources=response.sources,
            metadata=response.metadata,
            cached=response.cached
        )
        
    except RateLimitExceededError as e:
        raise HTTPException(
            status_code=429,
            detail=str(e),
            headers={"Retry-After": "60"}
        )
    
    except CircuitBreakerOpenError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Service temporarily unavailable: {e}"
        )
    
    except Exception as e:
        logger.error(f"Query error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/documents")
async def add_documents(
    request: DocumentsRequest,
    engine: ScalableRAGEngine = Depends(get_engine)
):
    """Add documents to the knowledge base"""
    try:
        count = engine.add_documents(
            texts=request.texts,
            metadatas=request.metadatas
        )
        
        return {
            "status": "success",
            "documents_added": count
        }
        
    except Exception as e:
        logger.error(f"Add documents error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/cache")
async def clear_cache(engine: ScalableRAGEngine = Depends(get_engine)):
    """Clear all caches"""
    try:
        count = engine.cache.invalidate_all()
        return {"status": "success", "keys_cleared": count}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# CLI AND MAIN
# =============================================================================

def run_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    workers: int = 1,
    reload: bool = False
):
    """Run the API server"""
    uvicorn.run(
        "main:app",
        host=host,
        port=port,
        workers=workers,
        reload=reload,
        log_level="info"
    )


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Production RAG API Server")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind")
    parser.add_argument("--workers", type=int, default=1, help="Number of workers")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    
    args = parser.parse_args()
    
    run_server(
        host=args.host,
        port=args.port,
        workers=args.workers,
        reload=args.reload
    )
