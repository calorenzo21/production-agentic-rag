from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from src.config import Settings
from src.services.cache.client import CacheClient


# Unlike the course's, it builds an asynchronous client, so that nothing synchronous runs on a request's path, and does
# not ping Redis, so that the API starts without it, as the client connects only when a request first needs Redis. Its
# client waits as long as the settings say, 1 second by default where the course's waits 30, and does not retry, where
# the course's retries, so that a Redis that hangs never holds a request for much longer than a second (README.md).
def make_redis_client(settings: Settings) -> Redis:
    """Create Redis client with connection pooling."""
    redis_settings = settings.redis
    return Redis(
        host=redis_settings.host,
        port=redis_settings.port,
        password=redis_settings.password or None,
        db=redis_settings.db,
        decode_responses=redis_settings.decode_responses,
        socket_timeout=redis_settings.socket_timeout,
        socket_connect_timeout=redis_settings.socket_connect_timeout,
        # redis-py retries a timeout or a connection error 10 times by default.
        retry=Retry(NoBackoff(), retries=0),
    )


def make_cache_client(settings: Settings) -> CacheClient:
    """Create exact match cache client."""
    return CacheClient(make_redis_client(settings), settings.redis)
