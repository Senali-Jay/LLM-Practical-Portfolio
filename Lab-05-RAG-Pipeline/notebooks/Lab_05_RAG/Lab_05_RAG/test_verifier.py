
from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

question = (
    "Within how many working days should "
    "assessment feedback be provided?"
)

answer = (
    "Assessment feedback should normally be "
    "provided within 20 working days of submission."
)

contexts = {
    "Compressed context": (
        "assessments made available within a maximum "
        "of 20 working days of submission."
    ),

    "Full original context": (
        "Provisional scores or grades, and personal, "
        "group or general constructive feedback for all "
        "assessments made available within a maximum "
        "of 20 working days of submission. In exceptional "
        "circumstances, students will be told of any "
        "reason for a delay and a revised date issued."
    )
}

for name, context in contexts.items():

    prompt = f"""
You are an evidence verification assistant.

Determine whether the proposed answer is supported
by the supplied evidence.

Question:
{question}

Proposed answer:
{answer}

Evidence:
{context}

Return a verdict of SUPPORTED or UNSUPPORTED,
followed by a brief explanation.

Do not use external knowledge.
"""

    response = llm.invoke(prompt)

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    # repr helps reveal unexpected output formatting.
    print(repr(response.content))
