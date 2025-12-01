"""
Configuration for Production-Grade Scalable RAG System
"""

import os
from dotenv import load_dotenv

load_dotenv()

# =============================================================================
# API KEYS
# =============================================================================
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")

# =============================================================================
# LLM CONFIGURATION
# =============================================================================
LLM_CONFIG = {
    "model": os.getenv("LLM_MODEL", "gpt-4o-mini"),
    "temperature": float(os.getenv("LLM_TEMPERATURE", "0.3")),
    "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "2000")),
    "timeout": int(os.getenv("LLM_TIMEOUT", "30")),
    "max_retries": int(os.getenv("LLM_MAX_RETRIES", "3")),
}

# =============================================================================
# EMBEDDING CONFIGURATION
# =============================================================================
EMBEDDING_CONFIG = {
    "model": os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
    "batch_size": int(os.getenv("EMBEDDING_BATCH_SIZE", "100")),
    "dimensions": int(os.getenv("EMBEDDING_DIMENSIONS", "1536")),
}

# =============================================================================
# VECTOR STORE CONFIGURATION (Pinecone)
# =============================================================================
VECTOR_STORE_CONFIG = {
    "index_name": os.getenv("PINECONE_INDEX", "production-rag"),
    "environment": os.getenv("PINECONE_ENV", "us-east-1"),
    "metric": "cosine",
    "replicas": int(os.getenv("PINECONE_REPLICAS", "1")),
    "shards": int(os.getenv("PINECONE_SHARDS", "1")),
}

# =============================================================================
# CACHE CONFIGURATION (Redis)
# =============================================================================
CACHE_CONFIG = {
    "enabled": os.getenv("CACHE_ENABLED", "true").lower() == "true",
    "ttl_seconds": int(os.getenv("CACHE_TTL", "3600")),
    "max_size_mb": int(os.getenv("CACHE_MAX_SIZE_MB", "100")),
    "embedding_cache_ttl": int(os.getenv("EMBEDDING_CACHE_TTL", "86400")),
}

# =============================================================================
# RATE LIMITING
# =============================================================================
RATE_LIMIT_CONFIG = {
    "requests_per_minute": int(os.getenv("RATE_LIMIT_RPM", "60")),
    "tokens_per_minute": int(os.getenv("RATE_LIMIT_TPM", "100000")),
    "concurrent_requests": int(os.getenv("MAX_CONCURRENT", "10")),
}

# =============================================================================
# CHUNKING CONFIGURATION
# =============================================================================
CHUNKING_CONFIG = {
    "chunk_size": int(os.getenv("CHUNK_SIZE", "1000")),
    "chunk_overlap": int(os.getenv("CHUNK_OVERLAP", "200")),
    "min_chunk_size": int(os.getenv("MIN_CHUNK_SIZE", "100")),
}

# =============================================================================
# RETRIEVAL CONFIGURATION
# =============================================================================
RETRIEVAL_CONFIG = {
    "top_k": int(os.getenv("TOP_K", "5")),
    "rerank_top_k": int(os.getenv("RERANK_TOP_K", "20")),
    "similarity_threshold": float(os.getenv("SIMILARITY_THRESHOLD", "0.7")),
    "use_reranking": os.getenv("USE_RERANKING", "true").lower() == "true",
    "use_hybrid_search": os.getenv("USE_HYBRID", "true").lower() == "true",
}

# =============================================================================
# MONITORING & OBSERVABILITY
# =============================================================================
MONITORING_CONFIG = {
    "prometheus_enabled": os.getenv("PROMETHEUS_ENABLED", "true").lower() == "true",
    "prometheus_port": int(os.getenv("PROMETHEUS_PORT", "9090")),
    "jaeger_enabled": os.getenv("JAEGER_ENABLED", "false").lower() == "true",
    "jaeger_host": os.getenv("JAEGER_HOST", "localhost"),
    "jaeger_port": int(os.getenv("JAEGER_PORT", "6831")),
    "log_level": os.getenv("LOG_LEVEL", "INFO"),
}

# =============================================================================
# QUEUE CONFIGURATION (for async processing)
# =============================================================================
QUEUE_CONFIG = {
    "broker_url": os.getenv("CELERY_BROKER", "redis://localhost:6379/0"),
    "result_backend": os.getenv("CELERY_BACKEND", "redis://localhost:6379/1"),
    "task_timeout": int(os.getenv("TASK_TIMEOUT", "300")),
}

# =============================================================================
# HEALTH CHECK CONFIGURATION
# =============================================================================
HEALTH_CONFIG = {
    "check_interval": int(os.getenv("HEALTH_CHECK_INTERVAL", "30")),
    "timeout": int(os.getenv("HEALTH_CHECK_TIMEOUT", "5")),
}
