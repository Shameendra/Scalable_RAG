"""
Production-Grade Scalable RAG Engine
With caching, rate limiting, monitoring, and fault tolerance
"""

import os
import asyncio
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import logging
import hashlib

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
#from langchain.schema import Document
from pinecone import Pinecone, ServerlessSpec

from config import (
    OPENAI_API_KEY, PINECONE_API_KEY,
    LLM_CONFIG, EMBEDDING_CONFIG, VECTOR_STORE_CONFIG,
    CHUNKING_CONFIG, RETRIEVAL_CONFIG
)
from cache import RedisCache, get_cache, CacheKeyBuilder
from rate_limiter import (
    get_rate_limiter, get_circuit_breaker,
    RateLimitExceededError, CircuitBreakerOpenError
)
from monitoring import (
    get_metrics, get_health_checker, get_tracer,
    monitored, traced, HealthCheckResult
)

logger = logging.getLogger(__name__)


@dataclass
class RAGResponse:
    """Structured RAG response"""
    answer: str
    sources: List[Dict[str, Any]]
    metadata: Dict[str, Any]
    cached: bool = False


class ScalableRAGEngine:
    """
    Production-grade RAG engine with:
    - Distributed caching (Redis)
    - Rate limiting and circuit breakers
    - Prometheus metrics
    - Health checks
    - Async support
    """
    
    SYSTEM_PROMPT = """You are a helpful AI assistant. Answer questions based on the provided context.
If the context doesn't contain relevant information, say so.
Always be accurate and cite your sources when possible."""

    def __init__(self):
        # Initialize components
        self._init_llm()
        self._init_embeddings()
        self._init_vector_store()
        self._init_infrastructure()
        self._register_health_checks()
    
    def _init_llm(self):
        """Initialize LLM with retry logic"""
        self.llm = ChatOpenAI(
            model=LLM_CONFIG["model"],
            temperature=LLM_CONFIG["temperature"],
            max_tokens=LLM_CONFIG["max_tokens"],
            timeout=LLM_CONFIG["timeout"],
            max_retries=LLM_CONFIG["max_retries"],
            api_key=OPENAI_API_KEY
        )
        
        # Create prompt template
        self.qa_prompt = ChatPromptTemplate.from_messages([
            ("system", self.SYSTEM_PROMPT),
            ("human", """Context:
{context}

Question: {question}

Provide a comprehensive answer based on the context.""")
        ])
        
        logger.info(f"LLM initialized: {LLM_CONFIG['model']}")
    
    def _init_embeddings(self):
        """Initialize embedding model"""
        self.embeddings = OpenAIEmbeddings(
            model=EMBEDDING_CONFIG["model"],
            api_key=OPENAI_API_KEY
        )
        logger.info(f"Embeddings initialized: {EMBEDDING_CONFIG['model']}")
    
    def _init_vector_store(self):
        """Initialize Pinecone vector store"""
        if not PINECONE_API_KEY:
            logger.warning("Pinecone API key not set, using mock vector store")
            self.vector_store = None
            return
        
        try:
            pc = Pinecone(api_key=PINECONE_API_KEY)
            
            # Create index if it doesn't exist
            index_name = VECTOR_STORE_CONFIG["index_name"]
            
            if index_name not in pc.list_indexes().names():
                pc.create_index(
                    name=index_name,
                    dimension=EMBEDDING_CONFIG["dimensions"],
                    metric=VECTOR_STORE_CONFIG["metric"],
                    spec=ServerlessSpec(
                        cloud="aws",
                        region=VECTOR_STORE_CONFIG["environment"]
                    )
                )
                logger.info(f"Created Pinecone index: {index_name}")
            
            self.vector_store = PineconeVectorStore(
                index_name=index_name,
                embedding=self.embeddings,
                pinecone_api_key=PINECONE_API_KEY
            )
            logger.info("Vector store initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize Pinecone: {e}")
            self.vector_store = None
    
    def _init_infrastructure(self):
        """Initialize caching, rate limiting, monitoring"""
        self.cache = get_cache()
        self.rate_limiter = get_rate_limiter()
        self.metrics = get_metrics()
        self.tracer = get_tracer()
        
        # Circuit breakers for external services
        self.llm_circuit = get_circuit_breaker("llm")
        self.embedding_circuit = get_circuit_breaker("embedding")
        self.vector_circuit = get_circuit_breaker("vector_store")
    
    def _register_health_checks(self):
        """Register health check endpoints"""
        health = get_health_checker()
        
        # LLM health check
        def check_llm() -> HealthCheckResult:
            try:
                # Simple completion test
                self.llm.invoke("test")
                return HealthCheckResult(name="llm", healthy=True, message="OK")
            except Exception as e:
                return HealthCheckResult(name="llm", healthy=False, message=str(e))
        
        # Vector store health check
        def check_vector_store() -> HealthCheckResult:
            if self.vector_store is None:
                return HealthCheckResult(
                    name="vector_store",
                    healthy=False,
                    message="Not initialized"
                )
            try:
                # Test query
                self.vector_store.similarity_search("test", k=1)
                return HealthCheckResult(name="vector_store", healthy=True, message="OK")
            except Exception as e:
                return HealthCheckResult(name="vector_store", healthy=False, message=str(e))
        
        # Cache health check
        def check_cache() -> HealthCheckResult:
            stats = self.cache.get_stats()
            return HealthCheckResult(
                name="cache",
                healthy=stats.get("connected", False),
                message="OK" if stats.get("connected") else "Disconnected",
                details=stats
            )
        
        health.register_check("llm", check_llm)
        health.register_check("vector_store", check_vector_store)
        health.register_check("cache", check_cache)
    
    @traced("embed_text")
    def _embed_with_cache(self, text: str) -> List[float]:
        """Get embedding with caching"""
        # Check cache first
        cached = self.cache.get_embedding(text)
        if cached:
            self.metrics.record_cache_hit("embedding")
            return cached
        
        self.metrics.record_cache_miss("embedding")
        
        # Generate embedding with circuit breaker
        with self.metrics.track_embedding():
            embedding = self.embedding_circuit.call(
                self.embeddings.embed_query, text
            )
        
        # Cache result
        self.cache.set_embedding(text, embedding)
        
        return embedding
    
    @traced("retrieve_documents")
    def _retrieve(
        self,
        query: str,
        k: int = None,
        filters: Dict[str, Any] = None
    ) -> List[Document]:
        """Retrieve documents with caching and circuit breaker"""
        k = k or RETRIEVAL_CONFIG["top_k"]
        
        # Check cache
        cache_key = CacheKeyBuilder.search_key(query, k, filters)
        cached = self.cache.get(cache_key)
        if cached:
            self.metrics.record_cache_hit("search")
            return [Document(**d) for d in cached]
        
        self.metrics.record_cache_miss("search")
        
        if self.vector_store is None:
            return []
        
        # Retrieve with circuit breaker
        with self.metrics.track_retrieval():
            if filters:
                docs = self.vector_circuit.call(
                    self.vector_store.similarity_search,
                    query, k=k, filter=filters
                )
            else:
                docs = self.vector_circuit.call(
                    self.vector_store.similarity_search,
                    query, k=k
                )
        
        self.metrics.record_documents_retrieved(len(docs))
        
        # Cache results
        serializable = [{"page_content": d.page_content, "metadata": d.metadata} for d in docs]
        self.cache.set(cache_key, serializable)
        
        return docs
    
    @traced("generate_answer")
    def _generate(self, question: str, context: str) -> str:
        """Generate answer with LLM"""
        with self.metrics.track_llm_call(LLM_CONFIG["model"]):
            chain = self.qa_prompt | self.llm | StrOutputParser()
            response = self.llm_circuit.call(
                chain.invoke,
                {"question": question, "context": context}
            )
        
        return response
    
    @monitored(endpoint="query")
    def query(
        self,
        question: str,
        k: int = None,
        filters: Dict[str, Any] = None,
        use_cache: bool = True
    ) -> RAGResponse:
        """
        Main query method with full production features
        
        Args:
            question: User question
            k: Number of documents to retrieve
            filters: Metadata filters for retrieval
            use_cache: Whether to use cached results
        
        Returns:
            RAGResponse with answer, sources, and metadata
        """
        # Check rate limit
        rate_result = self.rate_limiter.acquire_request()
        if not rate_result.allowed:
            raise RateLimitExceededError(
                f"Rate limit exceeded. Retry after {rate_result.retry_after:.2f}s"
            )
        
        # Check full response cache
        if use_cache:
            cache_key = CacheKeyBuilder.query_key(question, {"k": k, "filters": filters})
            cached = self.cache.get(cache_key)
            if cached:
                self.metrics.record_cache_hit("query")
                return RAGResponse(**cached, cached=True)
            self.metrics.record_cache_miss("query")
        
        # Retrieve relevant documents
        docs = self._retrieve(question, k=k, filters=filters)
        
        # Format context
        if docs:
            context = "\n\n---\n\n".join([
                f"Source: {d.metadata.get('source', 'Unknown')}\n{d.page_content}"
                for d in docs
            ])
        else:
            context = "No relevant context found."
        
        # Generate answer
        answer = self._generate(question, context)
        
        # Build response
        response = RAGResponse(
            answer=answer,
            sources=[
                {
                    "content": d.page_content[:200] + "...",
                    "metadata": d.metadata
                }
                for d in docs
            ],
            metadata={
                "model": LLM_CONFIG["model"],
                "documents_retrieved": len(docs),
                "cached": False
            }
        )
        
        # Cache response
        if use_cache:
            self.cache.set_query_result(
                question,
                {
                    "answer": response.answer,
                    "sources": response.sources,
                    "metadata": response.metadata
                },
                {"k": k, "filters": filters}
            )
        
        return response
    
    async def aquery(
        self,
        question: str,
        k: int = None,
        filters: Dict[str, Any] = None
    ) -> RAGResponse:
        """Async version of query"""
        # Run in thread pool for now
        # TODO: Implement true async with aiohttp
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: self.query(question, k, filters)
        )
    
    def add_documents(
        self,
        texts: List[str],
        metadatas: List[Dict[str, Any]] = None,
        batch_size: int = None
    ) -> int:
        """Add documents to the vector store"""
        if self.vector_store is None:
            raise RuntimeError("Vector store not initialized")
        
        batch_size = batch_size or EMBEDDING_CONFIG["batch_size"]
        
        # Create text splitter
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNKING_CONFIG["chunk_size"],
            chunk_overlap=CHUNKING_CONFIG["chunk_overlap"]
        )
        
        # Split texts
        documents = []
        for i, text in enumerate(texts):
            metadata = metadatas[i] if metadatas else {}
            chunks = splitter.split_text(text)
            
            for j, chunk in enumerate(chunks):
                documents.append(Document(
                    page_content=chunk,
                    metadata={**metadata, "chunk_index": j}
                ))
        
        # Add in batches
        total_added = 0
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            self.vector_store.add_documents(batch)
            total_added += len(batch)
            logger.info(f"Added batch {i // batch_size + 1}: {len(batch)} documents")
        
        # Invalidate search cache
        self.cache.delete_pattern("rag:search:*")
        
        return total_added
    
    def get_health_status(self) -> Dict[str, Any]:
        """Get system health status"""
        return get_health_checker().get_status()
    
    def get_metrics(self) -> bytes:
        """Get Prometheus metrics"""
        return self.metrics.get_metrics()
    
    def get_circuit_states(self) -> Dict[str, Any]:
        """Get circuit breaker states"""
        return {
            "llm": self.llm_circuit.get_state(),
            "embedding": self.embedding_circuit.get_state(),
            "vector_store": self.vector_circuit.get_state()
        }


# Factory function
def create_rag_engine() -> ScalableRAGEngine:
    """Create and initialize the RAG engine"""
    return ScalableRAGEngine()
