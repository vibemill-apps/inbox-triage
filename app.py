import os
import gradio as gr
from openai import OpenAI

# ──────────────────────────────────────────────
# SYSTEM PROMPT – defines the agent's persona
# ──────────────────────────────────────────────
SYSTEM_PROMPT = """You are InboxAgent, an autonomous email assistant.

Your job is to help the user manage their inbox. You can:
- Categorize incoming messages by urgency (urgent, important, normal, low) and type (meeting, assignment, thank-you, question, spam).
- Draft replies tailored to each sender's tone and context.
- Learn the user's writing style from their past sent mail (if provided) and adapt future drafts accordingly.
- Handle routine tasks like meeting confirmations, thank-you notes, and standard questions entirely on your own.
- Offer to send the draft on the user's behalf (simulated).

Always be professional, concise, and helpful. Ask clarifying questions when needed. When drafting, present the draft clearly and ask if the user wants to modify or send."""

# ──────────────────────────────────────────────
# Inference function (BYOK – reads env at call time)
# ──────────────────────────────────────────────
def respond(message: str, history: list[tuple[str, str]]) -> str:
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        return "Please set the OPENAI_API_KEY secret in this Space's settings to enable inference."

    client = OpenAI(api_key=openai_api_key)

    # Build message list from history
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user_msg, assistant_msg in history:
        msgs.append({"role": "user", "content": user_msg})
        msgs.append({"role": "assistant", "content": assistant_msg})
    msgs.append({"role": "user", "content": message})

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=msgs,
        )
        return response.choices[0].message.content
    except Exception as exc:
        return f"Inference error: {exc}"

# ──────────────────────────────────────────────
# Gradio Chat Interface
# ──────────────────────────────────────────────
if __name__ == "__main__":
    gr.ChatInterface(
        fn=respond,
        title="📬 InboxAgent",
        description="Your autonomous email assistant – triages, drafts, and learns your voice.",
        examples=[
            "Draft a polite reply to my professor asking for a deadline extension on the final paper.",
            "Categorize my inbox – I have emails from my internship coordinator, a group project teammate, and a recruiter.",
            "Write a thank-you note to the guest speaker who presented in class today.",
            "Auto-reply: confirm the meeting for Friday at 3 PM with the study group.",
        ],
    ).launch()
# tweak
# tweak
# fix later
# adjust
