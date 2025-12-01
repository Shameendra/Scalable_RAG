"""
Monitoring and Metrics for Production RAG
Prometheus metrics, health checks, and observability
"""

import time
import functools
from typing import Dict, Any, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime
from contextlib import contextmanager
import threading
import logging
import json

from prometheus_client import (
    Counter, Histogram, Gauge, Summary,
    CollectorRegistry, generate_latest, CONTENT_TYPE_LATEST,
    start_http_server
)

from config import MONITORING_CONFIG

logger = logging.getLogger(__name__)


# =============================================================================
# PROMETHEUS METRICS
# =============================================================================

# Create a custom registry
REGISTRY = CollectorRegistry()

# Request metrics
REQUEST_COUNT = Counter(
    'rag_requests_total',
    'Total number of RAG requests',
    ['endpoint', 'status'],
    registry=REGISTRY
)

REQUEST_LATENCY = Histogram(
    'rag_request_latency_seconds',
    'Request latency in seconds',
    ['endpoint'],
    buckets=[0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
    registry=REGISTRY
)

# LLM metrics
LLM_CALLS = Counter(
    'rag_llm_calls_total',
    'Total LLM API calls',
    ['model', 'status'],
    registry=REGISTRY
)

LLM_LATENCY = Histogram(
    'rag_llm_latency_seconds',
    'LLM call latency',
    ['model'],
    buckets=[0.5, 1.0, 2.0, 5.0, 10.0, 30.0],
    registry=REGISTRY
)

LLM_TOKENS = Counter(
    'rag_llm_tokens_total',
    'Total tokens used',
    ['model', 'type'],  # type: prompt, completion
    registry=REGISTRY
)

# Embedding metrics
EMBEDDING_CALLS = Counter(
    'rag_embedding_calls_total',
    'Total embedding API calls',
    ['status'],
    registry=REGISTRY
)

EMBEDDING_LATENCY = Histogram(
    'rag_embedding_latency_seconds',
    'Embedding call latency',
    buckets=[0.1, 0.25, 0.5, 1.0, 2.0],
    registry=REGISTRY
)

# Retrieval metrics
RETRIEVAL_COUNT = Counter(
    'rag_retrievals_total',
    'Total vector store retrievals',
    ['status'],
    registry=REGISTRY
)

RETRIEVAL_LATENCY = Histogram(
    'rag_retrieval_latency_seconds',
    'Retrieval latency',
    buckets=[0.05, 0.1, 0.25, 0.5, 1.0],
    registry=REGISTRY
)

DOCUMENTS_RETRIEVED = Histogram(
    'rag_documents_retrieved',
    'Number of documents retrieved per query',
    buckets=[1, 3, 5, 10, 20, 50],
    registry=REGISTRY
)

# Cache metrics
CACHE_HITS = Counter(
    'rag_cache_hits_total',
    'Cache hits',
    ['cache_type'],
    registry=REGISTRY
)

CACHE_MISSES = Counter(
    'rag_cache_misses_total',
    'Cache misses',
    ['cache_type'],
    registry=REGISTRY
)

# System metrics
ACTIVE_REQUESTS = Gauge(
    'rag_active_requests',
    'Currently active requests',
    registry=REGISTRY
)

QUEUE_SIZE = Gauge(
    'rag_queue_size',
    'Size of processing queue',
    registry=REGISTRY
)

# Error metrics
ERRORS = Counter(
    'rag_errors_total',
    'Total errors',
    ['error_type', 'component'],
    registry=REGISTRY
)


# =============================================================================
# METRICS HELPERS
# =============================================================================

class MetricsCollector:
    """Central metrics collection and reporting"""
    
    def __init__(self):
        self._start_time = time.time()
        self._custom_metrics: Dict[str, Any] = {}
        self._lock = threading.Lock()
    
    @contextmanager
    def track_request(self, endpoint: str):
        """Context manager to track request metrics"""
        ACTIVE_REQUESTS.inc()
        start_time = time.time()
        status = "success"
        
        try:
            yield
        except Exception as e:
            status = "error"
            ERRORS.labels(error_type=type(e).__name__, component="request").inc()
            raise
        finally:
            duration = time.time() - start_time
            REQUEST_COUNT.labels(endpoint=endpoint, status=status).inc()
            REQUEST_LATENCY.labels(endpoint=endpoint).observe(duration)
            ACTIVE_REQUESTS.dec()
    
    @contextmanager
    def track_llm_call(self, model: str):
        """Track LLM API call metrics"""
        start_time = time.time()
        status = "success"
        
        try:
            yield
        except Exception as e:
            status = "error"
            raise
        finally:
            duration = time.time() - start_time
            LLM_CALLS.labels(model=model, status=status).inc()
            LLM_LATENCY.labels(model=model).observe(duration)
    
    def record_tokens(self, model: str, prompt_tokens: int, completion_tokens: int):
        """Record token usage"""
        LLM_TOKENS.labels(model=model, type="prompt").inc(prompt_tokens)
        LLM_TOKENS.labels(model=model, type="completion").inc(completion_tokens)
    
    @contextmanager
    def track_embedding(self):
        """Track embedding call metrics"""
        start_time = time.time()
        status = "success"
        
        try:
            yield
        except Exception:
            status = "error"
            raise
        finally:
            EMBEDDING_CALLS.labels(status=status).inc()
            EMBEDDING_LATENCY.observe(time.time() - start_time)
    
    @contextmanager
    def track_retrieval(self):
        """Track retrieval metrics"""
        start_time = time.time()
        status = "success"
        
        try:
            yield
        except Exception:
            status = "error"
            raise
        finally:
            RETRIEVAL_COUNT.labels(status=status).inc()
            RETRIEVAL_LATENCY.observe(time.time() - start_time)
    
    def record_documents_retrieved(self, count: int):
        """Record number of documents retrieved"""
        DOCUMENTS_RETRIEVED.observe(count)
    
    def record_cache_hit(self, cache_type: str):
        """Record cache hit"""
        CACHE_HITS.labels(cache_type=cache_type).inc()
    
    def record_cache_miss(self, cache_type: str):
        """Record cache miss"""
        CACHE_MISSES.labels(cache_type=cache_type).inc()
    
    def record_error(self, error_type: str, component: str):
        """Record an error"""
        ERRORS.labels(error_type=error_type, component=component).inc()
    
    def set_queue_size(self, size: int):
        """Update queue size gauge"""
        QUEUE_SIZE.set(size)
    
    def get_metrics(self) -> bytes:
        """Get Prometheus metrics in exposition format"""
        return generate_latest(REGISTRY)
    
    def get_summary(self) -> Dict[str, Any]:
        """Get human-readable metrics summary"""
        return {
            "uptime_seconds": time.time() - self._start_time,
            "custom_metrics": self._custom_metrics.copy()
        }


# =============================================================================
# HEALTH CHECKS
# =============================================================================

@dataclass
class HealthCheckResult:
    """Result of a health check"""
    name: str
    healthy: bool
    message: str = ""
    latency_ms: float = 0.0
    details: Dict[str, Any] = field(default_factory=dict)


class HealthChecker:
    """System health monitoring"""
    
    def __init__(self):
        self._checks: Dict[str, Callable] = {}
        self._last_results: Dict[str, HealthCheckResult] = {}
    
    def register_check(self, name: str, check_func: Callable[[], HealthCheckResult]):
        """Register a health check"""
        self._checks[name] = check_func
    
    def run_check(self, name: str) -> HealthCheckResult:
        """Run a single health check"""
        if name not in self._checks:
            return HealthCheckResult(
                name=name,
                healthy=False,
                message="Check not found"
            )
        
        start_time = time.time()
        try:
            result = self._checks[name]()
            result.latency_ms = (time.time() - start_time) * 1000
            self._last_results[name] = result
            return result
        except Exception as e:
            result = HealthCheckResult(
                name=name,
                healthy=False,
                message=str(e),
                latency_ms=(time.time() - start_time) * 1000
            )
            self._last_results[name] = result
            return result
    
    def run_all_checks(self) -> Dict[str, HealthCheckResult]:
        """Run all registered health checks"""
        results = {}
        for name in self._checks:
            results[name] = self.run_check(name)
        return results
    
    def is_healthy(self) -> bool:
        """Check if system is overall healthy"""
        results = self.run_all_checks()
        return all(r.healthy for r in results.values())
    
    def get_status(self) -> Dict[str, Any]:
        """Get comprehensive health status"""
        results = self.run_all_checks()
        
        return {
            "status": "healthy" if all(r.healthy for r in results.values()) else "unhealthy",
            "timestamp": datetime.utcnow().isoformat(),
            "checks": {
                name: {
                    "healthy": result.healthy,
                    "message": result.message,
                    "latency_ms": result.latency_ms,
                    "details": result.details
                }
                for name, result in results.items()
            }
        }


# =============================================================================
# DISTRIBUTED TRACING (simplified)
# =============================================================================

@dataclass
class Span:
    """A trace span"""
    trace_id: str
    span_id: str
    operation: str
    start_time: float
    end_time: Optional[float] = None
    tags: Dict[str, str] = field(default_factory=dict)
    logs: list = field(default_factory=list)
    parent_id: Optional[str] = None
    
    def finish(self):
        """Finish the span"""
        self.end_time = time.time()
    
    def set_tag(self, key: str, value: str):
        """Set a tag"""
        self.tags[key] = value
    
    def log(self, message: str):
        """Add a log entry"""
        self.logs.append({
            "timestamp": time.time(),
            "message": message
        })
    
    @property
    def duration_ms(self) -> float:
        """Get span duration in milliseconds"""
        if self.end_time:
            return (self.end_time - self.start_time) * 1000
        return 0


class Tracer:
    """Simple distributed tracer"""
    
    def __init__(self):
        self._spans: Dict[str, Span] = {}
        self._active_span: Optional[Span] = None
        self._lock = threading.Lock()
    
    def _generate_id(self) -> str:
        """Generate a unique ID"""
        import uuid
        return uuid.uuid4().hex[:16]
    
    @contextmanager
    def start_span(self, operation: str, tags: Dict[str, str] = None):
        """Start a new span"""
        trace_id = self._active_span.trace_id if self._active_span else self._generate_id()
        parent_id = self._active_span.span_id if self._active_span else None
        
        span = Span(
            trace_id=trace_id,
            span_id=self._generate_id(),
            operation=operation,
            start_time=time.time(),
            tags=tags or {},
            parent_id=parent_id
        )
        
        previous_span = self._active_span
        self._active_span = span
        
        try:
            yield span
        finally:
            span.finish()
            with self._lock:
                self._spans[span.span_id] = span
            self._active_span = previous_span
    
    def get_trace(self, trace_id: str) -> list:
        """Get all spans for a trace"""
        return [
            span for span in self._spans.values()
            if span.trace_id == trace_id
        ]


# =============================================================================
# DECORATORS
# =============================================================================

def monitored(endpoint: str = None, track_tokens: bool = False):
    """Decorator to monitor function calls"""
    metrics = MetricsCollector()
    
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            ep = endpoint or func.__name__
            
            with metrics.track_request(ep):
                return func(*args, **kwargs)
        
        return wrapper
    return decorator


def traced(operation: str = None):
    """Decorator to add tracing to functions"""
    tracer = Tracer()
    
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            op = operation or func.__name__
            
            with tracer.start_span(op) as span:
                try:
                    result = func(*args, **kwargs)
                    span.set_tag("status", "success")
                    return result
                except Exception as e:
                    span.set_tag("status", "error")
                    span.set_tag("error.type", type(e).__name__)
                    span.log(str(e))
                    raise
        
        return wrapper
    return decorator


# =============================================================================
# GLOBAL INSTANCES
# =============================================================================

_metrics_collector: Optional[MetricsCollector] = None
_health_checker: Optional[HealthChecker] = None
_tracer: Optional[Tracer] = None


def get_metrics() -> MetricsCollector:
    """Get global metrics collector"""
    global _metrics_collector
    if _metrics_collector is None:
        _metrics_collector = MetricsCollector()
    return _metrics_collector


def get_health_checker() -> HealthChecker:
    """Get global health checker"""
    global _health_checker
    if _health_checker is None:
        _health_checker = HealthChecker()
    return _health_checker


def get_tracer() -> Tracer:
    """Get global tracer"""
    global _tracer
    if _tracer is None:
        _tracer = Tracer()
    return _tracer


def start_metrics_server(port: int = None):
    """Start Prometheus metrics HTTP server"""
    port = port or MONITORING_CONFIG["prometheus_port"]
    if MONITORING_CONFIG["prometheus_enabled"]:
        start_http_server(port, registry=REGISTRY)
        logger.info(f"Prometheus metrics server started on port {port}")
