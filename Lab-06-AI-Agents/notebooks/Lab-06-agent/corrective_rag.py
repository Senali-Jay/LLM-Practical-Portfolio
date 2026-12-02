"""
Group 3: Corrective and Evidence-Verified RAG

Pipeline
  1. Query expansion        HyDE (hypothetical answer) + alternative queries
  2. Retrieval + reranking  vector search for every query, merged, cross-encoder rerank
  3. Retrieval-quality check  CORRECT / AMBIGUOUS / INCORRECT, retry with a rewritten query
  4. Abstain early          if the evidence is still INCORRECT after the retries
  5. Contextual compression keep only the relevant sentences of each chunk
  6. Multi-hop retrieval    ask what is still missing, retrieve again, add the new evidence
  7. Generate the answer
  8. Evidence verification  check the answer against the context, regenerate strictly or abstain

Every stage can be switched on or off with Config, which is what makes the
ablation study in evaluate.py possible.
"""

import re
import time
from contextlib import contextmanager
from dataclasses import dataclass

from langchain_core.messages import HumanMessage, SystemMessage

from ingest import get_vectorstore
from rag_pipeline import SYSTEM_PROMPT, build_messages, get_reranker, llm

ABSTAIN_TEXT = "I could not find this in the provided documents."

ABSTAIN_MARKERS = (
    "could not find",
    "cannot find",
    "can't find",
    "not available",
    "unavailable",
    "does not contain",
    "not provided",
    "no information",
    "not mentioned",
    "not stated",
    "not specified",
)


@dataclass
class Config:
    # Which stages are active
    use_rerank: bool = True
    use_hyde: bool = True
    use_variants: bool = True
    use_compression: bool = True
    use_checker: bool = True
    use_multihop: bool = True
    use_verifier: bool = True

    # Retrieval size
    fetch_k: int = 8   # candidates per query
    top_k: int = 4     # chunks kept after reranking

    # Retrieval-quality checker (cross-encoder score thresholds).
    # These are starting values. Calibrate them with: python evaluate.py --calibrate
    high_threshold: float = 2.0    # best score at or above this = CORRECT
    low_threshold: float = -2.0    # best score below this = INCORRECT
    max_retries: int = 1

    # Multi-hop
    max_hops: int = 1

    # Contextual compression
    compress_margin: float = 6.0   # keep sentences within this score of the best one
    compress_max: int = 8          # never keep more sentences than this per chunk


# ---------------------------------------------------------------- helpers

@contextmanager
def timed(trace, name):
    start = time.time()
    yield
    trace["timings"][name] = trace["timings"].get(name, 0.0) + (time.time() - start)


def _ask(system, user, trace):
    """One LLM call that returns plain text."""
    trace["llm_calls"] += 1
    reply = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    return reply.content.strip()


def _clean_query(text):
    text = re.sub(r"^[\-\*\d\.\)\s]+", "", text.strip())
    return text.strip(' "\'')


def is_abstention(answer):
    lowered = answer.lower()
    return len(answer) < 300 and any(marker in lowered for marker in ABSTAIN_MARKERS)


def make_chunk(doc, score, text, hop=0):
    return {
        "document": doc.metadata.get("filename", "Unknown document"),
        "page": doc.metadata.get("page", 0) + 1,
        "score": score,
        "text": text,
        "full_text": doc.page_content,
        "hop": hop,
    }


def _doc_key(doc):
    return (doc.metadata.get("filename", ""), doc.metadata.get("page", 0), doc.page_content[:80])


def _chunk_key(chunk):
    return (chunk["document"], chunk["page"] - 1, chunk["full_text"][:80])


# ---------------------------------------------------------------- 1. query expansion

HYDE_SYSTEM = (
    "You write short passages for a university handbook. "
    "Write 2 or 3 sentences that would directly answer the question, "
    "as if they were copied from the handbook. Do not say that you do not know."
)

VARIANT_SYSTEM = (
    "Rewrite the question as 2 different search queries that use alternative wording "
    "and likely academic terms. Output one query per line, with no numbering and no extra text."
)


def _query_variants(question, trace):
    raw = _ask(VARIANT_SYSTEM, question, trace)
    lines = [_clean_query(line) for line in raw.splitlines() if line.strip()]
    return [line for line in lines if line][:2]


# ---------------------------------------------------------------- 2. retrieval + reranking

def retrieve_candidates(queries, k):
    """Vector search for every query, merged and de-duplicated."""
    store = get_vectorstore()
    seen, merged = set(), []
    for query in queries:
        for doc in store.similarity_search(query, k=k):
            key = _doc_key(doc)
            if key not in seen:
                seen.add(key)
                merged.append(doc)
    return merged


def rank(question, docs, cfg, always=False):
    """Return (doc, score) pairs. Scores are None when nothing needs them."""
    if not docs:
        return []

    need_scores = always or cfg.use_rerank or cfg.use_checker
    if not need_scores:
        return [(doc, None) for doc in docs]

    scores = get_reranker().predict([(question, d.page_content) for d in docs])
    pairs = [(doc, float(score)) for doc, score in zip(docs, scores)]
    if always or cfg.use_rerank:
        pairs.sort(key=lambda item: item[1], reverse=True)
    return pairs


# ---------------------------------------------------------------- 3. retrieval-quality checker

GRADER_SYSTEM = (
    "You grade search results. Reply with exactly one word: "
    "YES if the passages contain information needed to answer the question, otherwise NO."
)

REWRITE_SYSTEM = (
    "The search for this question returned poor results. Rewrite the question as one better "
    "search query that uses specific academic terms such as module names, programme names or codes. "
    "Output only the query."
)


def grade_retrieval(question, top, cfg, trace):
    """CORRECT, AMBIGUOUS or INCORRECT."""
    best = max(score for _, score in top)
    if best >= cfg.high_threshold:
        return "CORRECT"
    if best < cfg.low_threshold:
        return "INCORRECT"

    # Borderline score: ask the LLM as a second opinion
    passages = "\n\n".join(doc.page_content[:600] for doc, _ in top[:2])
    verdict = _ask(GRADER_SYSTEM, f"Question: {question}\n\nPassages:\n{passages}", trace)
    return "CORRECT" if verdict.upper().startswith("YES") else "AMBIGUOUS"


def rewrite_query(question, top, trace):
    hints = "\n".join(doc.page_content[:150].replace("\n", " ") for doc, _ in top[:2])
    reply = _ask(REWRITE_SYSTEM, f"Question: {question}\n\nWhat was found (not helpful enough):\n{hints}", trace)
    first_line = reply.splitlines()[0] if reply else question
    return _clean_query(first_line) or question


# ---------------------------------------------------------------- 5. contextual compression

def compress(question, text, cfg):
    """Keep only the sentences or lines that matter for the question."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", text) if len(p.strip()) > 15]
    if len(parts) <= 3:
        return text

    scores = [float(s) for s in get_reranker().predict([(question, p) for p in parts])]
    best = max(scores)
    keep = [i for i, s in enumerate(scores) if s >= best - cfg.compress_margin]
    keep = sorted(sorted(keep, key=lambda i: scores[i], reverse=True)[: cfg.compress_max])

    if not keep:
        return text
    return "\n".join(parts[i] for i in keep)


# ---------------------------------------------------------------- 6. multi-hop

HOP_SYSTEM = (
    "You help answer a question using passages from university documents. "
    "If the passages already contain everything needed, reply with exactly: DONE. "
    "Otherwise reply with ONE short search query for the missing information, for example "
    "the name of a module, a prerequisite or a regulation that the passages refer to."
)


def next_hop_query(question, evidence, trace):
    passages = "\n\n".join(c["text"][:500] for c in evidence)
    reply = _ask(HOP_SYSTEM, f"Question: {question}\n\nPassages:\n{passages}", trace)
    first_line = reply.splitlines()[0].strip() if reply else ""
    if not first_line or first_line.upper().startswith("DONE"):
        return None
    return _clean_query(first_line) or None


# ---------------------------------------------------------------- 7 and 8. generation + verification

STRICT_SUFFIX = (
    "\n7. State only facts that appear in the context. "
    "Leave out anything you are unsure about."
)

VERIFY_SYSTEM = (
    "You are a strict fact checker. Decide whether every factual claim in the ANSWER "
    "is supported by the CONTEXT. Reply with exactly one word: "
    "SUPPORTED, PARTIAL or UNSUPPORTED."
)


def generate(question, chunks, trace, strict=False):
    messages = build_messages(question, chunks)
    if strict:
        messages[0] = SystemMessage(content=SYSTEM_PROMPT + STRICT_SUFFIX)
    trace["llm_calls"] += 1
    return llm.invoke(messages).content.strip()


def verify(answer, chunks, trace):
    context = "\n\n".join(f"[Source {i}] {c['text']}" for i, c in enumerate(chunks, start=1))
    reply = _ask(VERIFY_SYSTEM, f"CONTEXT:\n{context}\n\nANSWER:\n{answer}", trace).upper()
    if "UNSUPPORTED" in reply:      # must be checked before "SUPPORTED"
        return "UNSUPPORTED"
    if "PARTIAL" in reply:
        return "PARTIAL"
    if "SUPPORTED" in reply:
        return "SUPPORTED"
    return "PARTIAL"


# ---------------------------------------------------------------- result builder

def _finish(trace, started, **fields):
    return {
        "latency": round(time.time() - started, 2),
        "llm_calls": trace["llm_calls"],
        "timings": {k: round(v, 2) for k, v in trace["timings"].items()},
        "steps": trace["steps"],
        **fields,
    }


# ---------------------------------------------------------------- baseline (basic RAG)

def run_baseline(question, k=3):
    """Basic RAG: vector top-k, no reranking, one LLM call."""
    started = time.time()
    trace = {"llm_calls": 0, "timings": {}, "steps": []}

    docs = get_vectorstore().similarity_search(question, k=k)
    chunks = [make_chunk(d, None, d.page_content) for d in docs]

    if not chunks:
        return _finish(trace, started, answer="No university documents are indexed yet.",
                       abstained=True, verdict="N/A", grade="N/A", sources=[], retries=0, queries=[question])

    with timed(trace, "generation"):
        answer = generate(question, chunks, trace)

    return _finish(trace, started, answer=answer, abstained=is_abstention(answer),
                   verdict="N/A", grade="N/A", sources=chunks, retries=0, queries=[question])


# ---------------------------------------------------------------- corrective pipeline

def run_corrective_rag(question, cfg=None, on_step=None):
    cfg = cfg or Config()
    started = time.time()
    trace = {"llm_calls": 0, "timings": {}, "steps": []}

    def step(message):
        trace["steps"].append(message)
        if on_step:
            on_step(message)

    # ---- 1. query expansion
    queries = [question]
    with timed(trace, "query_expansion"):
        if cfg.use_hyde:
            step("Writing a hypothetical answer (HyDE)")
            queries.append(_ask(HYDE_SYSTEM, question, trace))
        if cfg.use_variants:
            step("Writing alternative search queries")
            queries += _query_variants(question, trace)

    # ---- 2 and 3. retrieve, rerank, check quality, retry
    fetch_k = cfg.fetch_k
    grade = "SKIPPED"
    retries = 0

    while True:
        with timed(trace, "retrieval"):
            step(f"Retrieving with {len(queries)} queries")
            docs = retrieve_candidates(queries, fetch_k)
            top = rank(question, docs, cfg)[: cfg.top_k]

        if not top:
            step("No documents are indexed")
            return _finish(trace, started, answer="No university documents are indexed yet.",
                           abstained=True, verdict="N/A", grade="N/A", sources=[],
                           retries=retries, queries=queries)

        if not cfg.use_checker:
            break

        with timed(trace, "checker"):
            grade = grade_retrieval(question, top, cfg, trace)
        best = max(score for _, score in top)
        step(f"Retrieval quality: {grade} (best score {best:.2f})")

        if grade == "CORRECT" or retries >= cfg.max_retries:
            break

        retries += 1
        with timed(trace, "retry"):
            rewritten = rewrite_query(question, top, trace)
        step(f"Retry {retries}: searching again with '{rewritten}'")
        queries = [question, rewritten]
        fetch_k = cfg.fetch_k * 2

    # ---- 4. abstain early when the evidence is still irrelevant
    if cfg.use_checker and grade == "INCORRECT":
        step("The evidence is not relevant enough, so the system abstains")
        closest = [make_chunk(doc, score, doc.page_content) for doc, score in top]
        return _finish(trace, started, answer=ABSTAIN_TEXT, abstained=True, verdict="N/A",
                       grade=grade, sources=closest, retries=retries, queries=queries)

    # ---- 5. contextual compression
    evidence = []
    with timed(trace, "compression"):
        for doc, score in top:
            text = compress(question, doc.page_content, cfg) if cfg.use_compression else doc.page_content
            evidence.append(make_chunk(doc, score, text))
    if cfg.use_compression:
        step("Compressed each passage to its relevant sentences")

    # ---- 6. multi-hop retrieval
    if cfg.use_multihop:
        for hop in range(1, cfg.max_hops + 1):
            with timed(trace, "multihop"):
                follow_up = next_hop_query(question, evidence, trace)
                if not follow_up:
                    step("No further information is needed")
                    break

                step(f"Hop {hop}: looking up '{follow_up}'")
                known = {_chunk_key(c) for c in evidence}
                hop_docs = retrieve_candidates([follow_up], cfg.fetch_k)
                added = 0
                for doc, score in rank(follow_up, hop_docs, cfg, always=True)[:3]:
                    if score < cfg.high_threshold or _doc_key(doc) in known:
                        continue
                    text = compress(follow_up, doc.page_content, cfg) if cfg.use_compression else doc.page_content
                    evidence.append(make_chunk(doc, score, text, hop=hop))
                    added += 1
                    if added == 2:
                        break
                step(f"Hop {hop}: added {added} new passage(s)")

    # ---- 7. generate
    with timed(trace, "generation"):
        step("Generating the answer")
        answer = generate(question, evidence, trace)

    abstained = is_abstention(answer)
    verdict = "N/A"

    # ---- 8. evidence verification
    if cfg.use_verifier and not abstained:
        with timed(trace, "verification"):
            verdict = verify(answer, evidence, trace)
            step(f"Evidence check: {verdict}")

            if verdict != "SUPPORTED":
                step("Regenerating with a stricter prompt")
                answer = generate(question, evidence, trace, strict=True)

                if is_abstention(answer):
                    abstained = True
                else:
                    verdict = verify(answer, evidence, trace)
                    step(f"Second evidence check: {verdict}")
                    if verdict == "UNSUPPORTED":
                        answer, abstained = ABSTAIN_TEXT, True
                    elif verdict == "PARTIAL":
                        answer += "\n\n_Note: some details could not be fully verified against the documents._"

    return _finish(trace, started, answer=answer, abstained=abstained, verdict=verdict,
                   grade=grade, sources=evidence, retries=retries, queries=queries)
