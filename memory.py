
from database import QuestionHistory


def get_conversation_history(db, pdf_id):

    print("[MEMORY] Fetching previous conversations...")

    history = db.query(QuestionHistory).filter(
        QuestionHistory.pdf_id == pdf_id
    ).order_by(
        QuestionHistory.id.asc()
    ).all()

    conversation = []

    for item in history:
        conversation.append({
            "id": item.id,
            "question": item.question,
            "answer": item.answer
        })

    print(f"[MEMORY] Total conversations: {len(conversation)}")

    return conversation
