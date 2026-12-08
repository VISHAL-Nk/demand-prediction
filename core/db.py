"""One shared MongoDB client for the whole process (the old code opened one per request)."""
import threading

from pymongo import MongoClient

from .config import settings

_client: MongoClient | None = None
_lock = threading.Lock()


def get_db():
    global _client
    if not settings.mongodb_uri:
        raise RuntimeError("MONGODB_URI is not set (env, .env, or ../.env.local)")
    with _lock:
        if _client is None:
            _client = MongoClient(settings.mongodb_uri)
    return _client.get_database()  # default database from the URI


def close_db() -> None:
    global _client
    with _lock:
        if _client is not None:
            _client.close()
            _client = None
