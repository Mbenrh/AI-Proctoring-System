import os

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker


def get_database_url() -> str:
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise RuntimeError(
            "DATABASE_URL is not configured. "
            "Set it in your environment or .env file."
        )

    return database_url


def create_database_engine():
    return create_engine(
        get_database_url(),
        pool_pre_ping=True,
    )


engine = create_database_engine() if os.getenv("DATABASE_URL") else None

SessionLocal = (
    sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )
    if engine is not None
    else None
)


def get_db():
    if SessionLocal is None:
        raise RuntimeError("Database is not configured.")

    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()
