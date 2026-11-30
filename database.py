from sqlalchemy import (
    create_engine,
    Integer,
    String,
    Text,
    DateTime,
    func
)

from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    sessionmaker
)

from config import DATABASE_URL


print("\n[DATABASE] Creating PostgreSQL engine...")

engine = create_engine(DATABASE_URL)


print("[DATABASE] Defining database model...")


class Base(DeclarativeBase):
    pass


class QuestionHistory(Base):

    __tablename__ = "question_history"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True
    )

    pdf_id: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        index=True
    )

    question: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )

    answer: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )

    created_at: Mapped[DateTime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now()
    )


print("[DATABASE] Creating database session...")


SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False
)


print("[DATABASE] Creating history table...")


Base.metadata.create_all(bind=engine)


print("[DATABASE] Connecting to PostgreSQL...")


with engine.connect() as connection:

    print("[DATABASE] PostgreSQL connection successful!")


print("[DATABASE] Question history table ready!")