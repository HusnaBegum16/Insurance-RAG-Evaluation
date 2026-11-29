
import os
import hashlib
import logging

import redis
from dotenv import load_dotenv

load_dotenv(override=True)

logger = logging.getLogger(__name__)

REDIS_URL = os.getenv(
    "REDIS_URL",
    "redis://localhost:6379/0"
)

CACHE_TTL = int(os.getenv("REDIS_CACHE_TTL", "3600"))

# Create Redis connection
redis_client = redis.Redis.from_url(
    REDIS_URL,
    decode_responses=True,
    socket_connect_timeout=2,
    socket_timeout=2
)


def create_cache_key(question: str) -> str:
    """Create a unique cache key for each question."""
    normalized_question = " ".join(question.lower().split())

    question_hash = hashlib.sha256(
        normalized_question.encode("utf-8")
    ).hexdigest()

    return f"insurance_rag:answer:{question_hash}"


def get_cached_answer(question: str):
    """Retrieve an answer from Redis."""
    try:
        cache_key = create_cache_key(question)
        cached_answer = redis_client.get(cache_key)

        if cached_answer:
            logger.info("Redis cache HIT")
            return cached_answer

        logger.info("Redis cache MISS")
        return None

    except redis.RedisError as error:
        logger.warning("Redis read failed: %s", error)
        return None


def set_cached_answer(question: str, answer: str):
    """Save an answer in Redis with an expiration time."""
    try:
        cache_key = create_cache_key(question)

        redis_client.setex(
            cache_key,
            CACHE_TTL,
            answer
        )

        logger.info("Answer successfully saved in Redis")

    except redis.RedisError as error:
        logger.warning("Redis write failed: %s", error)


def check_redis_connection() -> bool:
    """Check whether Redis is available."""
    try:
        return redis_client.ping()
    except redis.RedisError:
        return False
