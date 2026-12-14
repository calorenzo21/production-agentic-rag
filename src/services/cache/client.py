import hashlib
import json
import logging
from datetime import timedelta

from pydantic import BaseModel, ValidationError
from redis.asyncio import Redis
from src.config import RedisSettings
from src.exceptions import CacheUnavailable
from src.schemas.api.ask import AskRequest, AskResponse, Source

logger = logging.getLogger(__name__)


# Not in the course, which caches the whole response, though here it holds the conversation_id of the Conversation its
# Answer was saved in, which a hit does not continue (README.md).
class CachedResponse(BaseModel):
    """What the cache holds of a response: its Answer's text, its Sources, how many Chunks it used and its search_mode."""

    answer: str
    sources: list[Source]
    chunks_used: int
    search_mode: str


class CacheClient:
    """Redis-based exact match cache for RAG queries."""

    def __init__(self, redis_client: Redis, settings: RedisSettings) -> None:
        self.redis = redis_client
        self.settings = settings
        self.ttl = timedelta(hours=settings.ttl_hours)

    def _generate_cache_key(self, request: AskRequest) -> str:
        """Generate exact cache key based on request parameters."""
        key_data = {
            "query": request.query,
            "model": request.model,
            "top_k": request.top_k,
            "use_hybrid": request.use_hybrid,
            "categories": sorted(request.categories) if request.categories else [],
        }
        key_string = json.dumps(key_data, sort_keys=True)
        key_hash = hashlib.sha256(key_string.encode()).hexdigest()[:16]
        return f"exact_cache:{key_hash}"

    async def find_cached_response(self, request: AskRequest) -> CachedResponse | None:
        """
        Find cached response for exact query match.

        Raises:
            CacheUnavailable: Redis failed the read, or did not answer it in time
        """
        cache_key = self._generate_cache_key(request)

        # A failed read raises, where the course's reports it as a miss, so that the question's Answer is not written to
        # the cache either, and the question waits on Redis about a second at most (README.md).
        try:
            # Simple Redis GET operation - O(1)
            cached_response = await self.redis.get(cache_key)
        except Exception as e:
            logger.error(f"Error checking cache: {e}")
            raise CacheUnavailable(str(e)) from e

        if cached_response:
            try:
                response = CachedResponse.model_validate_json(cached_response)
            except ValidationError as e:
                logger.warning(f"Failed to deserialize cached response: {e}")
                return None
            logger.info("Cache hit for exact query match")
            return response
        return None

    async def store_response(self, request: AskRequest, response: AskResponse) -> bool:
        """Store response for exact query matching."""
        try:
            cache_key = self._generate_cache_key(request)
            # Without the conversation_id, which the course's caches with the rest (README.md).
            cached = CachedResponse(
                answer=response.answer,
                sources=response.sources,
                chunks_used=response.chunks_used,
                search_mode=response.search_mode,
            )

            # Simple Redis SET operation with TTL
            success = await self.redis.set(cache_key, cached.model_dump_json(), ex=self.ttl)

            if success:
                logger.info(f"Stored response in exact cache with key {cache_key[:16]}...")
                return True
            else:
                logger.warning("Failed to store response in cache")
                return False

        except Exception as e:
            logger.error(f"Error storing in cache: {e}")
            return False

    # Not in the course, which answers each question on its own, so has no Conversation to delete (README.md).
    async def remove_response(self, request: AskRequest) -> None:
        """
        Remove the response stored for the request, if the cache holds one. A removal that fails is skipped, as a write
        that fails is.
        """
        try:
            await self.redis.delete(self._generate_cache_key(request))
        except Exception as e:
            logger.error(f"Error removing from cache: {e}")

    # Not in the course, which never closes its Redis client (README.md).
    async def close(self) -> None:
        """Close the client's connections to Redis."""
        await self.redis.aclose()
