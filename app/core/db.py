"""Postgres tables, with pgvector for the chunk embeddings."""

from collections.abc import Iterator
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    DateTime,
    ForeignKey,
    UniqueConstraint,
    create_engine,
    func,
    select,
    text,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
)

from app.core.config import settings

# Values are hidden, so document text and vectors stay out of logs and errors.
engine = create_engine(settings.database_url, pool_pre_ping=True, hide_parameters=True)

# There is no login yet, so every document belongs to this one user.
LOCAL_EMAIL = "local@localhost"


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    email: Mapped[str] = mapped_column(unique=True)


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (UniqueConstraint("user_id", "sha256"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    title: Mapped[str]
    storage_path: Mapped[str]
    sha256: Mapped[str]
    uploaded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


class Chunk(Base):
    __tablename__ = "chunks"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    text: Mapped[str]
    embedding_model: Mapped[str]
    embedding: Mapped[list[float]] = mapped_column(Vector(768))
    document: Mapped[Document] = relationship(back_populates="chunks")


def init_db() -> None:
    with engine.begin() as connection:
        connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        Base.metadata.create_all(connection)
    with Session(engine) as session:
        if not session.scalar(select(User).where(User.email == LOCAL_EMAIL)):
            session.add(User(email=LOCAL_EMAIL))
            session.commit()


def get_session() -> Iterator[Session]:
    with Session(engine) as session:
        yield session


def local_user_id(session: Session) -> int:
    return session.scalars(select(User.id).where(User.email == LOCAL_EMAIL)).one()
