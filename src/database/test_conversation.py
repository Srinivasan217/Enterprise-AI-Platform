
import uuid

from sqlalchemy.orm import Session

from src.database.connection import SessionLocal
from src.database.models import Conversation, Message


def test_conversation_storage():
    db: Session = SessionLocal()
    conversation_id = str(uuid.uuid4())

    try:
        conversation = Conversation(
            conversation_id=conversation_id,
            title="Employee Leave Policy Test",
        )

        db.add(conversation)
        db.flush()

        db.add_all([
            Message(
                conversation_id=conversation_id,
                role="user",
                content="What is the employee leave policy?",
            ),
            Message(
                conversation_id=conversation_id,
                role="assistant",
                content="Employees receive annual, casual and sick leave.",
            ),
        ])

        db.commit()

        saved_conversation = (
            db.query(Conversation)
            .filter_by(conversation_id=conversation_id)
            .first()
        )

        print("Conversation saved:", saved_conversation.conversation_id)
        print("Conversation title:", saved_conversation.title)
        print("Messages saved:", len(saved_conversation.messages))

        for message in saved_conversation.messages:
            print(f"{message.role}: {message.content}")

        print("\nConversation storage test: PASSED")

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


if __name__ == "__main__":
    test_conversation_storage()
