
import ast
import shutil
from pathlib import Path

path = Path(__file__).resolve().parent / "corrective_rag.py"
source = path.read_text(encoding="utf-8-sig")

replacement = r'''
def extract_verified_answer(
    question, evidence, cfg, trace, search_question=None
):
    """Select evidence, generate naturally, and verify."""

    import json
    from langchain_ollama import ChatOllama

    candidates = []
    seen = set()

    # Use the original question, its reformulation,
    # and the final interrogative sentence.
    focused = re.split(r"(?<=[.!?])\s+", question)[-1]

    queries = list(dict.fromkeys([
        question,
        search_question or question,
        focused
    ]))

    # Extract complete sentences from original chunks.
    for chunk in evidence:

        original = re.sub(
            r"\s+", " ",
            chunk.get("full_text") or chunk["text"]
        ).strip()

        for sentence in re.split(
            r"(?<=[.!?])\s+", original
        ):
            sentence = sentence.strip()

            if len(sentence) < 25:
                continue

            if sentence.endswith("?"):
                continue

            if sentence in seen:
                continue

            seen.add(sentence)

            candidates.append(
                (sentence, chunk, original)
            )

    if not candidates:
        return None

    # Rerank sentences rather than whole PDF chunks.
    # Use multiple question formulations.
    scores = [-float("inf")] * len(candidates)

    for query in queries:

        relevance = get_reranker().predict([
            (query, candidate[0])
            for candidate in candidates
        ])

        scores = [
            max(old, float(new))
            for old, new in zip(scores, relevance)
        ]

    ranked = sorted(
        zip(candidates, scores),
        key=lambda item: item[1],
        reverse=True
    )

    # Keep the strongest sentences and ensure that
    # each retrieved source has a chance to contribute.
    selected = [candidate for candidate, _ in ranked[:8]]

    covered = {
        (c[1]["document"], c[1]["page"])
        for c in selected
    }

    for candidate, score in ranked:

        key = (
            candidate[1]["document"],
            candidate[1]["page"]
        )

        if key not in covered:
            selected.append(candidate)
            covered.add(key)

        if len(selected) >= 14:
            break

    options = "\n\n".join(
        f"{i}. {c[0]}"
        for i, c in enumerate(selected, 1)
    )

    schema = {
        "type": "object",
        "properties": {
            "choice": {
                "type": "integer",
                "enum": list(range(len(selected) + 1))
            },
            "answer": {
                "type": "string"
            }
        },
        "required": ["choice", "answer"],
        "additionalProperties": False
    }

    selector = ChatOllama(
        model=llm.model,
        temperature=0,
        num_predict=160,
        format=schema
    )

    trace["llm_calls"] += 1

    try:

        response = selector.invoke([
            SystemMessage(content="""
You are a friendly university assistant.

Choose the passage that actually answers the question.

Ignore passages discussing unrelated deadlines or rules.
Preserve the meaning, numbers and qualifications.
Do not introduce information that is not in the passage.

Write a short, natural answer in your own words.
Speak directly to the student.
Do not include source citations.

Choose 0 if no passage answers the question.
Return the requested JSON.
"""),
            HumanMessage(content=(
                f"Question: {question}\n\n"
                f"Search intent: {search_question or question}\n\n"
                f"Evidence:\n{options}"
            ))
        ])

        result = json.loads(response.content)

        choice = result["choice"]
        answer = result["answer"].strip()

    except Exception as exc:
        print("Evidence selection error:", exc)
        return None

    if type(choice) is not int:
        return None

    if not 1 <= choice <= len(selected):
        return None

    quote, chunk, original = selected[choice - 1]

    if quote not in original:
        return None

    # Verify both relevance and factual grounding.
    # Only provide the chosen evidence to the verifier.
    check_schema = {
        "type": "object",
        "properties": {
            "relevant": {"type": "boolean"},
            "supported": {"type": "boolean"}
        },
        "required": ["relevant", "supported"],
        "additionalProperties": False
    }

    checker = ChatOllama(
        model=llm.model,
        temperature=0,
        num_predict=64,
        format=check_schema
    )

    trace["llm_calls"] += 1

    try:

        response = checker.invoke([
            SystemMessage(content="""
Evaluate the supplied evidence and answer.

relevant: true only if the selected evidence directly
answers the user's question.

supported: true only if the answer's factual claims
are supported by the selected evidence.

Accept accurate paraphrases.
Do not require identical wording.
Check numerical values and qualifications.
Return only the requested JSON.
"""),
            HumanMessage(content=(
                f"Question: {question}\n\n"
                f"Selected evidence: {quote}\n\n"
                f"Proposed answer: {answer}"
            ))
        ])

        check = json.loads(response.content)

    except Exception as exc:
        print("Evidence verification error:", exc)
        return None

    if check.get("relevant") is not True:
        return None

    # Prefer conversational answers.
    if check.get("supported") is True and answer:

        answer = re.sub(
            r"\[Source\s+\d+\]", "", answer
        ).strip()

        verdict = "SUPPORTED"

    else:

        # Safe fallback to the relevant original quotation.
        answer = quote
        verdict = "EXTRACTIVE_MATCH"

    print("\n[SELECTED EVIDENCE]")
    print(quote)

    print("\n[FINAL ANSWER]")
    print(answer)

    return {
        "answer": answer + " [Source 1]",
        "source": {
            **chunk,
            "text": quote
        },
        "verdict": verdict
    }
'''

# Replace the old extractive function.
tree = ast.parse(source)
lines = source.splitlines(keepends=True)

node = next(
    (
        n for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "extract_verified_answer"
    ),
    None
)

if node is None:
    raise SystemExit(
        "Previous extractive patch not found."
    )

source = (
    "".join(lines[:node.lineno - 1])
    + replacement.strip() + "\n\n"
    + "".join(lines[node.end_lineno:])
)

# Recognize questions after introductory sentences.
marker = "    # Multiple requirements may need additional retrieval."

if marker not in source:
    raise SystemExit("Unexpected pipeline structure.")

source = source.replace(
    marker,
    '''
    simple = simple or bool(re.search(
        r"\\b(how long|how many|how much|"
        r"within how many|what is|when should)\\b",
        question,
        flags=re.IGNORECASE
    ))

''' + marker,
    1
)

# CRITICAL FIX:
# Do not reject the extractive answering path simply
# because retrieval was graded AMBIGUOUS.

old = (
    'if simple and grade == "CORRECT" '
    'and cfg.use_verifier:'
)

new = (
    'if cfg.use_verifier and '
    '(simple or grade == "AMBIGUOUS") '
    'and grade in {"CORRECT", "AMBIGUOUS"}:'
)

if old not in source:
    raise SystemExit("Expected evidence selection block not found.")

source = source.replace(old, new, 1)

source = source.replace(
    '''extracted = extract_verified_answer(
                question, evidence, cfg, trace
            )''',
    '''extracted = extract_verified_answer(
                question, evidence, cfg, trace,
                search_question
            )''',
    1
)

source = source.replace(
    'verdict="EXTRACTIVE_MATCH",',
    'verdict=extracted["verdict"],',
    1
)

source = source.replace(
    'step("Evidence check: exact quotation verified")',
    'step(f"Evidence check: {extracted[\'verdict\']}")',
    1
)

# Avoid unnecessary multi-hop retrieval for
# straightforward factual questions.
source = source.replace(
    'and not (simple and grade == "CORRECT")',
    'and not (simple and grade in {"CORRECT", "AMBIGUOUS"})'
)

# Check syntax before saving.
compile(source, str(path), "exec")

backup = path.with_suffix(".py.backup")

if not backup.exists():
    shutil.copy2(path, backup)

path.write_text(source, encoding="utf-8")

print("RAG FIX APPLIED SUCCESSFULLY")
print("Original file backed up:", backup)
print("Syntax validation passed.")