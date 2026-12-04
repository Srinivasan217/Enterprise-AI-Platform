
from datetime import datetime, timezone

from sqlalchemy import (
    Column,
    DateTime,
    ForeignKey,
    Integer,
    Numeric,
    String,
    Text,
)
from sqlalchemy.orm import relationship

from src.database.connection import Base


class Conversation(Base):
    __tablename__ = "conversations"

    id = Column(Integer, primary_key=True, index=True)

    conversation_id = Column(
        String(36),
        unique=True,
        nullable=False,
        index=True,
    )

    title = Column(String(255), nullable=True)

    summary = Column(Text, nullable=True)

    summary_through_message_id = Column(
        Integer,
        nullable=True,
    )

    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    updated_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    messages = relationship(
        "Message",
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="Message.created_at",
    )


class Message(Base):
    __tablename__ = "messages"

    id = Column(Integer, primary_key=True, index=True)

    conversation_id = Column(
        String(36),
        ForeignKey(
            "conversations.conversation_id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    role = Column(String(20), nullable=False)
    content = Column(Text, nullable=False)

    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    conversation = relationship(
        "Conversation",
        back_populates="messages",
    )


class TokenUsage(Base):
    __tablename__ = "token_usage"

    id = Column(Integer, primary_key=True, index=True)

    conversation_id = Column(
        String(36),
        ForeignKey(
            "conversations.conversation_id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    model = Column(String(255), nullable=False)

    operation = Column(
        String(100),
        nullable=False,
    )

    prompt_tokens = Column(Integer, nullable=False, default=0)

    completion_tokens = Column(Integer, nullable=False, default=0)

    total_tokens = Column(Integer, nullable=False, default=0)

    usage_source = Column(
        String(30),
        nullable=False,
        default="actual",
    )

    estimated_cost_usd = Column(
        Numeric(12, 8),
        nullable=True,
    )

    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
