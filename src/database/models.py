
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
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


# --------------------------------------------------
# EXISTING CONVERSATION MODELS
# --------------------------------------------------

class Conversation(Base):
    __tablename__ = "conversations"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(
    Integer,
    ForeignKey("users.id"),
    nullable=True,
    index=True,
     )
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
    user_id = Column(
    Integer,
    ForeignKey("users.id"),
    nullable=True,
    index=True,
      )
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
    operation = Column(String(100), nullable=False)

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


# --------------------------------------------------
# AGENT RUN MODEL
# --------------------------------------------------

class AgentRun(Base):
    __tablename__ = "agent_runs"

    id = Column(Integer, primary_key=True, index=True)

    run_id = Column(
        String(36),
        unique=True,
        nullable=False,
        index=True,
    )

    conversation_id = Column(
        String(36),
        ForeignKey(
            "conversations.conversation_id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    user_id = Column(
        String(100),
        nullable=False,
        default="demo-user",
    )

    user_input = Column(Text, nullable=False)
    final_output = Column(Text, nullable=True)

    status = Column(
        String(30),
        nullable=False,
        default="running",
        index=True,
    )

    iterations = Column(Integer, nullable=False, default=0)

    prompt_tokens = Column(Integer, nullable=False, default=0)
    completion_tokens = Column(Integer, nullable=False, default=0)
    total_tokens = Column(Integer, nullable=False, default=0)

    estimated_cost_usd = Column(
        Numeric(12, 8),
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

    steps = relationship(
        "AgentStep",
        back_populates="run",
        cascade="all, delete-orphan",
        order_by="AgentStep.step_number",
    )

    approvals = relationship(
        "AgentApproval",
        back_populates="run",
        cascade="all, delete-orphan",
    )


# --------------------------------------------------
# AGENT TOOL EXECUTION STEPS
# --------------------------------------------------

class AgentStep(Base):
    __tablename__ = "agent_steps"

    id = Column(Integer, primary_key=True, index=True)

    run_id = Column(
        String(36),
        ForeignKey(
            "agent_runs.run_id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    step_number = Column(Integer, nullable=False)

    step_type = Column(
        String(50),
        nullable=False,
    )

    tool_name = Column(
        String(100),
        nullable=True,
    )

    action_input = Column(Text, nullable=True)
    action_output = Column(Text, nullable=True)

    status = Column(
        String(30),
        nullable=False,
        default="completed",
    )

    error_message = Column(Text, nullable=True)

    duration_ms = Column(Integer, nullable=True)

    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    run = relationship(
        "AgentRun",
        back_populates="steps",
    )


# --------------------------------------------------
# HUMAN-IN-THE-LOOP APPROVALS
# --------------------------------------------------

class AgentApproval(Base):
    __tablename__ = "agent_approvals"

    id = Column(Integer, primary_key=True, index=True)

    action_id = Column(
        String(36),
        unique=True,
        nullable=False,
        index=True,
    )

    run_id = Column(
        String(36),
        ForeignKey(
            "agent_runs.run_id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    action_type = Column(
        String(100),
        nullable=False,
    )

    action_payload = Column(Text, nullable=False)

    status = Column(
        String(30),
        nullable=False,
        default="pending",
        index=True,
    )

    requested_by = Column(
        String(100),
        nullable=True,
    )

    decided_by = Column(
        String(100),
        nullable=True,
    )

    decision_note = Column(Text, nullable=True)

    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    decided_at = Column(
        DateTime(timezone=True),
        nullable=True,
    )

    run = relationship(
        "AgentRun",
        back_populates="approvals",
    )


# --------------------------------------------------
# AGENT AUDIT LOG
# --------------------------------------------------

class AgentAuditLog(Base):
    __tablename__ = "agent_audit_logs"

    id = Column(Integer, primary_key=True, index=True)

    run_id = Column(
        String(36),
        nullable=True,
        index=True,
    )

    actor = Column(
        String(100),
        nullable=False,
        default="system",
    )

    event_type = Column(
        String(100),
        nullable=False,
        index=True,
    )

    details = Column(Text, nullable=True)

    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True,
    )
# --------------------------------------------------
# USER AUTHENTICATION MODEL
# --------------------------------------------------

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)

    email = Column(
        String(255),
        unique=True,
        nullable=False,
        index=True,
    )

    hashed_password = Column(
        String(255),
        nullable=False,
    )

    is_active = Column(
        Boolean,
        default=True,
        nullable=False,
    )

    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )