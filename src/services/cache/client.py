from redis.asyncio import Redis
from src.config import RedisSettings


class CacheClient:
    """Redis-based exact match cache for RAG queries."""

    def __init__(self, redis_client: Redis, settings: RedisSettings) -> None:
        self.redis = redis_client
        self.settings = settings

    # Not in the course, which never closes its Redis client (README.md).
    async def close(self) -> None:
        """Close the client's connections to Redis."""
        await self.redis.aclose()
