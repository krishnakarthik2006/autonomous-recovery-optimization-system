"""
Shared pytest fixtures.
Provides a scoped in-memory SQLite database for persistence tests
without polluting the app's real database or leaking overrides across files.
"""
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.models import Base
from app.database import get_db
from app.main import app


@pytest.fixture(scope="function")
def test_db_session():
    """
    Create a fresh in-memory SQLite database for one test function.

    Uses a single shared connection so the in-memory database persists
    across multiple get_db() calls within the same test (SQLite :memory:
    databases are connection-scoped).

    Overrides get_db for the duration of the test and restores it after.
    """
    # Single connection keeps the in-memory DB alive for the whole test
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
    )
    connection = engine.connect()
    Base.metadata.create_all(bind=connection)

    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=connection)

    def override_get_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    yield
    app.dependency_overrides.pop(get_db, None)
    connection.close()
    engine.dispose()
