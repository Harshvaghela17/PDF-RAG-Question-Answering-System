
import json
import re

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

from vector_store import vector_store
from config import GROQ_API_KEY


print("\n[LLM] Initializing Groq LLM...")

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=GROQ_API_KEY,
    temperature=0,
    max_tokens=300
)

print("[LLM] Groq LLM initialized successfully!")


# --------------------------------
# CLEAN LLM RESPONSE
# --------------------------------

def clean_answer(text):

    print("[CLEAN] Cleaning Groq response...")

    # Remove Markdown bold and italic symbols
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"\1", text)

    # Remove Markdown headings
    text = re.sub(r"^\s*#{1,6}\s*", "", text, flags=re.MULTILINE)

    # Remove Markdown bullet symbols
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.MULTILINE)

    # Remove Markdown code blocks
    text = text.replace("```", "")

    # Remove literal backslash-n sequences, if present
    text = text.replace("\\n", " ")

    # Normalize actual newline characters
    text = re.sub(r"\n+", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text)

    print("[CLEAN] Response cleaned successfully!")

    return text.strip()


# --------------------------------
# MAIN RAG FUNCTION
# --------------------------------

def ask_pdf(question, pdf_id, chat_history):

    print("\n[RAG] Starting question answering...")

    # --------------------------------
    # STEP 1: PREPARE HISTORY
    # --------------------------------

    history_text = ""

    for index, item in enumerate(chat_history, start=1):

        history_text += f"""
Conversation {index}:
Question: {item['question']}
Answer: {item['answer']}
"""

    # --------------------------------
    # STEP 2: IDENTIFY HISTORY REQUEST
    # --------------------------------

    print("\n[HISTORY] Identifying memory request...")

    history_prompt = ChatPromptTemplate.from_template("""
You are an intelligent conversation memory classifier.

Previous conversation records:
{history}

Current user request:
{question}

Understand the user's intention.

Return these fields:

request_type:
- question: User wants saved questions.
- answer: User wants saved answers.
- both: User wants questions and answers.
- normal: User asks about PDF content.

selection_mode:
- latest: User wants the most recent conversations.
- chronological: User specifies an exact numbered position.

requested_position:
- The requested chronological position.
- Use null if not specified.

requested_count:
- Number of records requested.
- Use null if not specified.

Rules:
1. Understand all numbers dynamically.
2. "Last" and "most recent" refer to newest saved records.
3. An ordinal position refers to chronological numbering
   starting from the first saved record.
4. Understand natural language, including previous and earlier.
5. Do not classify normal PDF questions as memory requests.
6. Never invent conversation records.

Return ONLY valid JSON:

{{
    "request_type": "normal",
    "selection_mode": "latest",
    "requested_position": null,
    "requested_count": null
}}
""")

    history_messages = history_prompt.format_messages(
        history=history_text,
        question=question
    )

    history_response = llm.invoke(history_messages)

    try:

        response_text = history_response.content.strip()

        response_text = response_text.replace(
            "```json", ""
        ).replace("```", "").strip()

        selection = json.loads(response_text)

    except (ValueError, TypeError):

        selection = {
            "request_type": "normal",
            "selection_mode": "latest",
            "requested_position": None,
            "requested_count": None
        }

    # --------------------------------
    # STEP 3: RETURN SAVED HISTORY
    # --------------------------------

    history_type = selection.get("request_type", "normal")

    print("\n[TOTAL SAVED HISTORY]")
    print(len(chat_history))

    if history_type in ["question", "answer", "both"]:

        mode = selection.get("selection_mode", "latest")
        position = selection.get("requested_position")
        count = selection.get("requested_count")

        if count is None:
            count = 1

        if type(count) is not int or count < 1:
            return "Invalid conversation history request."

        if mode == "latest":

            selected_items = list(reversed(chat_history))[:count]

        elif mode == "chronological":

            if (
                type(position) is not int
                or position < 1
                or position > len(chat_history)
            ):
                return "The requested previous conversation is not available."

            selected_items = chat_history[
                position - 1:position - 1 + count
            ]

        else:

            return "Unable to understand the requested conversation position."

        if not selected_items:
            return "The requested previous conversation is not available."

        result = ""

        for item in selected_items:

            if history_type == "question":

                result += f"Question: {item['question']}\n\n"

            elif history_type == "answer":

                result += f"Answer: {item['answer']}\n\n"

            else:

                result += (
                    f"Question: {item['question']}\n"
                    f"Answer: {item['answer']}\n\n"
                )

        return clean_answer(result)

    # --------------------------------
    # STEP 4: PREPARE RECENT MEMORY
    # --------------------------------

    print("\n[MEMORY] Preparing recent conversation memory...")

    recent_history = chat_history[-3:]

    recent_text = ""

    for item in recent_history:

        recent_text += (
            f"\nUser: {item['question'][:200]}\n"
            f"Assistant: {item['answer'][:300]}\n"
        )

    # --------------------------------
    # STEP 5: SEARCH PDF
    # --------------------------------

    print("\n[RAG] Searching PDF chunks...")

    docs = vector_store.similarity_search(
        question,
        k=4,
        filter={"pdf_id": pdf_id}
    )

    print(f"[RAG] Retrieved {len(docs)} chunks.")

    if not docs:

        print("[RAG] No PDF content retrieved.")

        return "This information is not available in the uploaded PDF."

    context = "\n".join(
        doc.page_content[:1000]
        for doc in docs
    )

    # --------------------------------
    # STEP 6: PDF QUESTION PROMPT
    # --------------------------------

    prompt = ChatPromptTemplate.from_template("""
You are a helpful PDF question-answering assistant.

RECENT CONVERSATION:
{history}

PDF CONTENT:
{context}

USER QUESTION:
{question}

RULES:

1. Answer using information from the uploaded PDF.
2. Understand the meaning of the question, not just exact matching words.
3. Connect related information from different PDF sections when useful.
4. If the PDF mentions a topic but does not fully explain it,
   provide a simple explanation using only what the PDF supports.
5. Explain terms when the PDF provides enough context.
6. Never invent information or personal details.
7. Previous conversation is only for understanding references.
8. If the requested information and related context are both
   missing from the PDF, respond exactly:

This information is not available in the uploaded PDF.

9. Keep answers clear and simple.
10. Use plain text only.
11. Do not use Markdown formatting.
12. Do not use **, ##, or Markdown bullet symbols.
13. Avoid unnecessary line breaks.
""")

    messages = prompt.format_messages(
        history=recent_text,
        context=context,
        question=question
    )

    # --------------------------------
    # STEP 7: GROQ RESPONSE
    # --------------------------------

    print("\n[RAG] Sending PDF question to Groq...")

    response = llm.invoke(messages)

    print("[RAG] Answer generated successfully.")

    # --------------------------------
    # STEP 8: CLEAN RESPONSE
    # --------------------------------

    answer = clean_answer(response.content)

    print("[RAG] Final clean answer ready.")

    return answer
