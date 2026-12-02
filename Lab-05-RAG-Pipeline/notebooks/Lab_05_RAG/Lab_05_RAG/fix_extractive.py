
from pathlib import Path
import shutil
import tempfile

path = Path(__file__).parent / "corrective_rag.py"
source = path.read_text(encoding="utf-8-sig")

helper = r'''
def extract_verified_answer(question, evidence, cfg, trace):
    """Select a grounded answer directly from original evidence."""

    import json
    from langchain_ollama import ChatOllama

    candidates = []
    seen = set()

    for chunk in evidence:
        original = re.sub(
            r"\s+", " ",
            chunk.get("full_text") or chunk["text"]
        ).strip()

        sentences = re.split(r"(?<=[.!?])\s+", original)

        for sentence in sentences:
            sentence = sentence.strip()

            if len(sentence) < 25:
                continue

            if sentence.endswith("?"):
                continue

            if sentence in seen:
                continue

            seen.add(sentence)
            candidates.append((sentence, chunk, original))

    if not candidates:
        return None

    # Rank individual sentences against the actual question.
    scores = get_reranker().predict([
        (question, sentence)
        for sentence, _, _ in candidates
    ])

    ranked = sorted(
        zip(candidates, scores),
        key=lambda item: float(item[1]),
        reverse=True
    )

    # Keep a small set of relevant candidate answers.
    selected = [
        candidate
        for candidate, score in ranked[:6]
        if float(score) >= cfg.low_threshold
    ]

    if not selected:
        return None

    options = "\n\n".join(
        f"{i}. {candidate[0]}"
        for i, candidate in enumerate(selected, 1)
    )

    # Restrict the model to selecting a candidate number.
    schema = {
        "type": "object",
        "properties": {
            "choice": {
                "type": "integer",
                "enum": list(range(len(selected) + 1))
            }
        },
        "required": ["choice"],
        "additionalProperties": False
    }

    selector = ChatOllama(
        model=llm.model,
        temperature=0,
        num_predict=32,
        format=schema
    )

    trace["llm_calls"] += 1

    try:
        response = selector.invoke([
            SystemMessage(content=(
                "Select the sentence that directly and completely "
                "answers the question. Preserve qualifications. "
                "Choose 0 if none of the sentences answers it. "
                "Do not invent information. "
                "Return only the JSON choice."
            )),
            HumanMessage(content=(
                f"Question: {question}\n\n"
                f"Candidate answers:\n{options}"
            ))
        ])

        choice = json.loads(response.content)["choice"]

    except Exception as exc:
        print("Extractive selection failed:", exc)
        return None

    if type(choice) is not int:
        return None

    if not 1 <= choice <= len(selected):
        return None

    quote, chunk, original = selected[choice - 1]

    # Deterministic verification against the original passage.
    if quote not in original:
        return None

    return {
        "answer": quote + " [Source 1]",
        "source": {
            **chunk,
            "text": quote
        }
    }


'''

insertion = '''
    # Extractive answering for strongly retrieved factual questions.
    if simple and grade == "CORRECT" and cfg.use_verifier:

        step("Selecting an answer directly from source evidence")

        with timed(trace, "generation"):
            extracted = extract_verified_answer(
                question, evidence, cfg, trace
            )

        if extracted is not None:

            step("Evidence check: exact quotation verified")

            return _finish(
                trace, started,
                answer=extracted["answer"],
                abstained=False,
                verdict="EXTRACTIVE_MATCH",
                grade=grade,
                sources=[extracted["source"]],
                retries=retries,
                queries=queries
            )

        step("No complete extractive answer; using generative RAG")

'''

function_marker = "def run_corrective_rag("
generation_marker = "    # Generate the answer."

if "def extract_verified_answer(" in source:
    raise SystemExit("Patch already applied.")

if source.count(function_marker) != 1:
    raise SystemExit("Unexpected pipeline structure. No files changed.")

if source.count(generation_marker) != 1:
    raise SystemExit("Previous patch not detected. No files changed.")

source = source.replace(
    function_marker,
    helper + function_marker,
    1
)

source = source.replace(
    generation_marker,
    insertion + generation_marker,
    1
)

# Validate before saving.
compile(source, str(path), "exec")

backup = Path(tempfile.mkdtemp(prefix="rag_extractive_backup_"))
shutil.copy2(path, backup)

path.write_text(source, encoding="utf-8")

print("Extractive RAG patch applied successfully.")
print("Syntax validation passed.")
print("Backup:", backup)
