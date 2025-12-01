"""
Rate Limiting and Circuit Breaker
Protects against overload and cascading failures
"""

import time
import asyncio
from typing import Optional, Callable, Any
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import threading
import logging
from functools import wraps

from config import RATE_LIMIT_CONFIG

logger = logging.getLogger(__name__)


class CircuitState(Enum):
    """Circuit breaker states"""
    CLOSED = "closed"      # Normal operation
    OPEN = "open"          # Failing, rejecting requests
    HALF_OPEN = "half_open"  # Testing if service recovered


@dataclass
class RateLimitResult:
    """Result of rate limit check"""
    allowed: bool
    remaining: int
    reset_at: datetime
    retry_after: Optional[float] = None


class TokenBucketRateLimiter:
    """Token bucket rate limiter for smooth rate limiting"""
    
    def __init__(
        self,
        rate: float,  # tokens per second
        capacity: int,  # max tokens
        name: str = "default"
    ):
        self.rate = rate
        self.capacity = capacity
        self.name = name
        self.tokens = capacity
        self.last_update = time.monotonic()
        self._lock = threading.Lock()
    
    def _refill(self):
        """Refill tokens based on elapsed time"""
        now = time.monotonic()
        elapsed = now - self.last_update
        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
        self.last_update = now
    
    def acquire(self, tokens: int = 1) -> RateLimitResult:
        """Try to acquire tokens"""
        with self._lock:
            self._refill()
            
            if self.tokens >= tokens:
                self.tokens -= tokens
                return RateLimitResult(
                    allowed=True,
                    remaining=int(self.tokens),
                    reset_at=datetime.now() + timedelta(seconds=self.capacity / self.rate)
                )
            else:
                wait_time = (tokens - self.tokens) / self.rate
                return RateLimitResult(
                    allowed=False,
                    remaining=0,
                    reset_at=datetime.now() + timedelta(seconds=wait_time),
                    retry_after=wait_time
                )
    
    def wait_and_acquire(self, tokens: int = 1, timeout: float = None) -> bool:
        """Wait until tokens are available, then acquire"""
        start = time.monotonic()
        
        while True:
            result = self.acquire(tokens)
            if result.allowed:
                return True
            
            if timeout and (time.monotonic() - start) >= timeout:
                return False
            
            time.sleep(min(result.retry_after or 0.1, 1.0))


class SlidingWindowRateLimiter:
    """Sliding window rate limiter for precise rate limiting"""
    
    def __init__(
        self,
        limit: int,
        window_seconds: int,
        name: str = "default"
    ):
        self.limit = limit
        self.window_seconds = window_seconds
        self.name = name
        self.requests: list = []
        self._lock = threading.Lock()
    
    def _cleanup(self):
        """Remove old requests outside the window"""
        cutoff = time.monotonic() - self.window_seconds
        self.requests = [t for t in self.requests if t > cutoff]
    
    def acquire(self) -> RateLimitResult:
        """Check if request is allowed"""
        with self._lock:
            self._cleanup()
            
            if len(self.requests) < self.limit:
                self.requests.append(time.monotonic())
                return RateLimitResult(
                    allowed=True,
                    remaining=self.limit - len(self.requests),
                    reset_at=datetime.now() + timedelta(seconds=self.window_seconds)
                )
            else:
                oldest = min(self.requests)
                retry_after = oldest + self.window_seconds - time.monotonic()
                return RateLimitResult(
                    allowed=False,
                    remaining=0,
                    reset_at=datetime.now() + timedelta(seconds=retry_after),
                    retry_after=max(0, retry_after)
                )


@dataclass
class CircuitBreakerConfig:
    """Configuration for circuit breaker"""
    failure_threshold: int = 5
    success_threshold: int = 2
    timeout_seconds: float = 30.0
    half_open_max_calls: int = 3


class CircuitBreaker:
    """Circuit breaker to prevent cascading failures"""
    
    def __init__(self, name: str, config: CircuitBreakerConfig = None):
        self.name = name
        self.config = config or CircuitBreakerConfig()
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.last_failure_time: Optional[float] = None
        self.half_open_calls = 0
        self._lock = threading.Lock()
    
    def _should_allow_request(self) -> bool:
        """Check if request should be allowed"""
        with self._lock:
            if self.state == CircuitState.CLOSED:
                return True
            
            if self.state == CircuitState.OPEN:
                # Check if timeout has passed
                if self.last_failure_time:
                    elapsed = time.monotonic() - self.last_failure_time
                    if elapsed >= self.config.timeout_seconds:
                        self.state = CircuitState.HALF_OPEN
                        self.half_open_calls = 0
                        logger.info(f"Circuit {self.name}: OPEN -> HALF_OPEN")
                        return True
                return False
            
            if self.state == CircuitState.HALF_OPEN:
                if self.half_open_calls < self.config.half_open_max_calls:
                    self.half_open_calls += 1
                    return True
                return False
            
            return False
    
    def record_success(self):
        """Record a successful call"""
        with self._lock:
            if self.state == CircuitState.HALF_OPEN:
                self.success_count += 1
                if self.success_count >= self.config.success_threshold:
                    self.state = CircuitState.CLOSED
                    self.failure_count = 0
                    self.success_count = 0
                    logger.info(f"Circuit {self.name}: HALF_OPEN -> CLOSED")
            elif self.state == CircuitState.CLOSED:
                self.failure_count = 0
    
    def record_failure(self):
        """Record a failed call"""
        with self._lock:
            self.last_failure_time = time.monotonic()
            
            if self.state == CircuitState.HALF_OPEN:
                self.state = CircuitState.OPEN
                self.success_count = 0
                logger.warning(f"Circuit {self.name}: HALF_OPEN -> OPEN")
            elif self.state == CircuitState.CLOSED:
                self.failure_count += 1
                if self.failure_count >= self.config.failure_threshold:
                    self.state = CircuitState.OPEN
                    logger.warning(f"Circuit {self.name}: CLOSED -> OPEN")
    
    def call(self, func: Callable, *args, **kwargs) -> Any:
        """Execute function with circuit breaker protection"""
        if not self._should_allow_request():
            raise CircuitBreakerOpenError(f"Circuit {self.name} is OPEN")
        
        try:
            result = func(*args, **kwargs)
            self.record_success()
            return result
        except Exception as e:
            self.record_failure()
            raise
    
    async def async_call(self, func: Callable, *args, **kwargs) -> Any:
        """Execute async function with circuit breaker protection"""
        if not self._should_allow_request():
            raise CircuitBreakerOpenError(f"Circuit {self.name} is OPEN")
        
        try:
            result = await func(*args, **kwargs)
            self.record_success()
            return result
        except Exception as e:
            self.record_failure()
            raise
    
    def get_state(self) -> dict:
        """Get current circuit breaker state"""
        return {
            "name": self.name,
            "state": self.state.value,
            "failure_count": self.failure_count,
            "success_count": self.success_count
        }


class CircuitBreakerOpenError(Exception):
    """Raised when circuit breaker is open"""
    pass


class RateLimitExceededError(Exception):
    """Raised when rate limit is exceeded"""
    pass


# Combined rate limiter for different resources
class ResourceRateLimiter:
    """Rate limiter for multiple resources"""
    
    def __init__(self):
        self.limiters = {
            "requests": SlidingWindowRateLimiter(
                limit=RATE_LIMIT_CONFIG["requests_per_minute"],
                window_seconds=60,
                name="requests"
            ),
            "tokens": TokenBucketRateLimiter(
                rate=RATE_LIMIT_CONFIG["tokens_per_minute"] / 60,
                capacity=RATE_LIMIT_CONFIG["tokens_per_minute"],
                name="tokens"
            ),
        }
        self._semaphore = threading.Semaphore(
            RATE_LIMIT_CONFIG["concurrent_requests"]
        )
    
    def acquire_request(self) -> RateLimitResult:
        """Acquire permission for a request"""
        return self.limiters["requests"].acquire()
    
    def acquire_tokens(self, count: int) -> RateLimitResult:
        """Acquire tokens (for LLM calls)"""
        return self.limiters["tokens"].acquire(count)
    
    def acquire_concurrent(self, timeout: float = None) -> bool:
        """Acquire concurrent request slot"""
        return self._semaphore.acquire(timeout=timeout)
    
    def release_concurrent(self):
        """Release concurrent request slot"""
        self._semaphore.release()


def rate_limited(limiter_name: str = "requests"):
    """Decorator for rate limiting functions"""
    def decorator(func):
        limiter = ResourceRateLimiter()
        
        @wraps(func)
        def wrapper(*args, **kwargs):
            result = limiter.limiters[limiter_name].acquire()
            if not result.allowed:
                raise RateLimitExceededError(
                    f"Rate limit exceeded. Retry after {result.retry_after:.2f}s"
                )
            return func(*args, **kwargs)
        
        return wrapper
    return decorator


def circuit_protected(name: str, config: CircuitBreakerConfig = None):
    """Decorator for circuit breaker protection"""
    breaker = CircuitBreaker(name, config)
    
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            return breaker.call(func, *args, **kwargs)
        
        wrapper.circuit_breaker = breaker
        return wrapper
    
    return decorator


# Global instances
_rate_limiter: Optional[ResourceRateLimiter] = None
_circuit_breakers: dict = {}


def get_rate_limiter() -> ResourceRateLimiter:
    """Get global rate limiter"""
    global _rate_limiter
    if _rate_limiter is None:
        _rate_limiter = ResourceRateLimiter()
    return _rate_limiter


def get_circuit_breaker(name: str) -> CircuitBreaker:
    """Get or create circuit breaker by name"""
    if name not in _circuit_breakers:
        _circuit_breakers[name] = CircuitBreaker(name)
    return _circuit_breakers[name]
