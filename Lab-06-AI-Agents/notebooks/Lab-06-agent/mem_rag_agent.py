"""
PUSL 3205 - Lab 6, Parts B, C & D: ONE agent with memory + RAG + Google Calendar

Tools:
  calculator                  - maths
  search_student_memory       - reads long-term memory from SQLite (memory.db)        (Part B)
  search_university_knowledge - RAG over your Lab 5 ChromaDB                          (Part C)
  check_today_schedule        - today's Google Calendar events (calendar_tools.py)    (Part D)
  create_calendar_event       - add an event, asks you to approve first               (Part D)

Memory types:
  short-term : last few chat messages (Python list)
  long-term  : facts about the user in SQLite
  working    : scratchpad for the current turn (goal + tools already used)

Run:  python mem_rag_agent.py
Extra commands while chatting:  /memories  (list what is stored)   /forget  (wipe memory.db)
"""
import json
import re
import sqlite3
from datetime import datetime, timedelta, timezone

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama, OllamaEmbeddings

try:  # Windows needs `pip install tzdata` for named time zones
    from zoneinfo import ZoneInfo
    TZ = ZoneInfo("Asia/Colombo")
except Exception:
    TZ = timezone(timedelta(hours=5, minutes=30))

# ------------------------------------------------------------- settings
ENABLE_RAG = True                  # Part C
ENABLE_CALENDAR = True             # Part D (needs calendar_tools.py + credentials.json)
LLM_MODEL = "llama3.2:3b"
EMBED_MODEL = "qwen3-embedding:0.6b"
CHROMA_DIR = "chroma_db"           # only used if `from ingest import get_vectorstore` fails
COLLECTION = "university_knowledge"  # same as ingest.py (fallback only)
RAG_TOP_K = 4
DB_PATH = "memory.db"
SHORT_TERM_LIMIT = 10              # messages kept in short-term memory

STOPWORDS = {
    "what", "whats", "is", "are", "my", "the", "you", "your", "do", "does", "did",
    "know", "about", "tell", "me", "can", "please", "who", "which", "and", "for",
    "have", "has", "was", "were", "with", "that", "this", "any", "from", "remember",
    "am", "im", "myself", "hows", "how",
}

TOOLS: list = []
tool_map: dict = {}
STATUS = {"rag": False, "calendar": False}


# ------------------------------------------------- long-term memory (SQLite)
NAME_PREFIX = "User's name is "


def init_db() -> None:
    con = sqlite3.connect(DB_PATH)
    con.execute(
        """CREATE TABLE IF NOT EXISTS memories (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               fact TEXT UNIQUE,
               created_at TEXT DEFAULT CURRENT_TIMESTAMP)"""
    )
    con.commit()
    con.close()


def save_memory(fact: str) -> bool:
    """Save a fact. A new name REPLACES the old one, so 'I'm Senali' overrides 'I'm Thilini'."""
    fact = fact.strip()
    con = sqlite3.connect(DB_PATH)
    if fact.startswith(NAME_PREFIX):
        con.execute("DELETE FROM memories WHERE fact LIKE ? AND fact != ?", (NAME_PREFIX + "%", fact))
    cur = con.execute("INSERT OR IGNORE INTO memories (fact) VALUES (?)", (fact,))
    con.commit()
    inserted = cur.rowcount > 0
    con.close()
    return inserted


def load_memories(keywords=None) -> list:
    con = sqlite3.connect(DB_PATH)
    if keywords:
        clause = " OR ".join(["LOWER(fact) LIKE ?"] * len(keywords))
        rows = con.execute(
            f"SELECT fact FROM memories WHERE {clause} ORDER BY id DESC", [f"%{k}%" for k in keywords]
        ).fetchall()
    else:
        rows = con.execute("SELECT fact FROM memories ORDER BY id DESC LIMIT 20").fetchall()
    con.close()
    return [r[0] for r in rows]


def clear_memories() -> None:
    con = sqlite3.connect(DB_PATH)
    con.execute("DELETE FROM memories")
    con.commit()
    con.close()


QUESTION_START = r"(what|how|who|when|where|why|which|can|could|is|are|do|does|did|tell me|explain|list|show)\b"
COMMAND_START = r"(add|create|book|schedule|set|remind|calculate|open|find|search|check|make|delete|cancel)\b"


def is_question(text: str) -> bool:
    t = text.strip().lower()
    return "?" in t or bool(re.match(QUESTION_START, t))


def is_command(text: str) -> bool:
    return bool(re.match(COMMAND_START, text.strip().lower()))


# ---- rule-based fact extraction: reliable, because a 3B model often returns nothing
NAME_STOP = {
    "a", "an", "the", "not", "so", "very", "just", "really", "also", "still", "here", "back",
    "new", "from", "in", "at", "on", "to", "with", "and", "but", "who", "how", "what", "when",
    "where", "why", "about", "studying", "learning", "doing", "working", "going", "trying",
    "looking", "feeling", "interested", "good", "fine", "ok", "okay", "well", "great", "happy",
    "sad", "tired", "hungry", "ready", "sure", "sorry", "student", "stuck", "confused", "bored",
    "late", "busy", "free", "done", "curious", "excited", "worried", "wondering", "having",
    "taking", "planning", "wanting", "asking", "thinking", "currently", "now",
}

# (pattern, ignore_case). For "I'm X" the optional 2nd word must be capitalised (surname).
NAME_PATTERNS = [
    (r"\bmy name(?:'s| is)\s+([a-z][a-z'\-]*(?:\s+[a-z][a-z'\-]*)?)", True),
    (r"\bcall me\s+([a-z][a-z'\-]*)", True),
    (r"\b(?:[Ii] am|[Ii]'m|[Ii]m)\s+([A-Za-z][A-Za-z'\-]*(?:\s+[A-Z][a-z'\-]*)?)", False),
    (r"\bthis is\s+([a-z][a-z'\-]*)\s*(?:$|[.,!])", True),
]

FACT_PATTERNS = [
    (r"\bi(?:'m| am) (?:currently )?(?:studying|pursuing)\s+(?:a |an |the )?(.+)", "User is studying {}"),
    (r"\bi study\s+(?:a |an |the )?(.+)", "User is studying {}"),
    (r"\bmy (degree|course|programme|program|major|subject) is\s+(.+)", "User's {} is {}"),
    (r"\bmy (favou?rite [a-z ]+?) is\s+(.+)", "User's {} is {}"),
    (r"\bi (?:like|love|enjoy)\s+(.+)", "User likes {}"),
    (r"\bmy (goal|aim|dream) is(?: to)?\s+(.+)", "User's {} is {}"),
    (r"\bi(?:'m| am) from\s+(.+)", "User is from {}"),
    (r"\bi live in\s+(.+)", "User lives in {}"),
]


def _clean_value(v: str) -> str:
    # cut the value where a second clause starts: "red velvet cake, also whats 2+1" -> "red velvet cake"
    v = re.split(
        r"[.!?;\n]|,?\s+(?:also|but)\b"
        r"|,?\s+and\s+(?:i|my|what|whats|what's|how|can|could|please|tell|calculate|show|create|add)\b",
        v, maxsplit=1, flags=re.I)[0]
    return v.strip(" ,'\"")[:80]


def find_name(text: str):
    for pat, ignore_case in NAME_PATTERNS:
        m = re.search(pat, text, re.I if ignore_case else 0)
        if not m:
            continue
        words = m.group(1).split()
        if not words or words[0].lower() in NAME_STOP:
            continue
        keep = [words[0]]
        if len(words) > 1 and words[1].lower() not in NAME_STOP:
            keep.append(words[1])
        return " ".join(w.capitalize() for w in keep)
    return None


def rule_based_facts(text: str) -> list:
    t = text.replace("’", "'").strip()
    facts = []
    name = find_name(t)
    if name:
        facts.append(NAME_PREFIX + name)
    for pat, template in FACT_PATTERNS:
        m = re.search(pat, t, re.I)
        if m:
            parts = [_clean_value(g) for g in m.groups()]
            if all(parts):
                facts.append(template.format(*parts))
    return facts


extractor = ChatOllama(model=LLM_MODEL, temperature=0, format="json")

EXTRACT_PROMPT = """Extract long-term facts about the USER from the message below
(name, degree, interests, preferences, goals, deadlines).
Ignore greetings, questions and general knowledge.
Reply ONLY with JSON: {{"memories": ["User's name is Alex"]}}
If there is nothing worth saving reply {{"memories": []}}.

Message: {message}"""


def extract_and_save(user_input: str) -> list:
    """Save new facts about the user. Returns the list of facts that were newly saved."""
    # Questions and commands never contain facts to store (small models invent them).
    if is_question(user_input) or is_command(user_input):
        print("\n[MEMORY] No new information to save.")
        return []
    facts = rule_based_facts(user_input)
    # The LLM is only a fallback, and only for sentences that talk about the user.
    if not facts and re.search(r"\b(i|i'm|im|my|me)\b", user_input.lower().replace("’", "'")):
        try:
            raw = extractor.invoke(EXTRACT_PROMPT.format(message=user_input)).content
            facts = [f for f in json.loads(raw).get("memories", []) if isinstance(f, str) and f.strip()]
        except Exception:
            facts = []
    new = [f for f in facts if save_memory(f)]
    if new:
        print("\n[NEW MEMORIES DETECTED]")
        for f in new:
            print(f"[SAVED] {f}")
    elif facts:
        print("\n[MEMORY] Already stored, nothing new to save.")
    else:
        print("\n[MEMORY] No new information to save.")
    return new


# ------------------------------------------------------------------ tools
@tool
def calculator(expression: str) -> str:
    """Perform a mathematical calculation. Input is a plain expression such as
    '25*4', '(3+5)/2', '2**5' (power) or 'sqrt(16)'."""
    expr = (
        expression.replace("^", "**").replace("×", "*").replace("x", "*")
        .replace("÷", "/").replace(" ", "")
    )
    expr = re.sub(r"sqrt\(([^()]+)\)", r"((\1)**0.5)", expr)
    if not re.fullmatch(r"[0-9+\-*/().]+", expr):
        return f"Invalid expression: {expression!r}"
    try:
        value = eval(expr, {"__builtins__": {}}, {})
        value = int(value) if float(value).is_integer() else round(value, 10)
        return f"{expression} = {value}"
    except Exception as e:
        return f"Could not evaluate: {e}"


@tool
def search_student_memory(query: str) -> str:
    """Search previously stored information about the user (name, degree, interests,
    preferences, goals). Use it when the user asks about themselves or refers to
    something they said earlier."""
    words = re.findall(r"[a-z0-9]+", query.lower().replace("'", "").replace("’", ""))
    keywords = [w for w in words if w not in STOPWORDS and len(w) > 2]
    keywords = [k[:4] if len(k) > 5 else k for k in keywords]   # crude stem: studies -> stud
    facts = load_memories(keywords) if keywords else load_memories()
    if not facts:
        return "No matching memories found."
    return "Stored memories:\n- " + "\n- ".join(facts)


def load_vectorstore():
    """Use the SAME vector store as Lab 5 so embeddings and collection always match."""
    try:
        from ingest import get_vectorstore
        return get_vectorstore()
    except Exception as e:
        print(f"[RAG] Could not use get_vectorstore() from ingest.py ({e}).")
        print(f"[RAG] Falling back to Chroma at '{CHROMA_DIR}', collection '{COLLECTION}'.")
        from langchain_chroma import Chroma
        return Chroma(
            persist_directory=CHROMA_DIR,
            collection_name=COLLECTION,
            embedding_function=OllamaEmbeddings(model=EMBED_MODEL),
        )


def _source_name(meta: dict) -> str:
    """ingest.py stores the clean name in 'filename' and a hash-prefixed name in 'source'."""
    return meta.get("filename") or meta.get("source") or "unknown"


def _page_number(meta: dict):
    """PyMuPDFLoader pages are 0-based; show 1-based page numbers to humans."""
    page = meta.get("page")
    return page + 1 if isinstance(page, int) else "?"


def build_rag_tool():
    store = load_vectorstore()
    try:
        count = store._collection.count()
        print(f"[RAG] Vector store ready: {count} chunks.")
        if count == 0:
            print("[RAG] WARNING: the store is empty - run ingest.py first.")
    except Exception:
        pass

    @tool
    def search_university_knowledge(query: str) -> str:
        """Search the university knowledge base (handbooks, degree programmes, modules,
        subjects, policies, regulations). Use it for ANY question about the university."""
        print(f"\n[EXECUTING] Searching university knowledge for: '{query}'...")
        docs = store.similarity_search(query, k=RAG_TOP_K)
        if not docs:
            return "No relevant information found in the university knowledge base."
        return "\n\n".join(
            f"Source: {_source_name(d.metadata)}, Page: {_page_number(d.metadata)}\n{d.page_content[:1200]}"
            for d in docs
        )

    return search_university_knowledge


def setup_tools() -> None:
    TOOLS[:] = [calculator, search_student_memory]
    if ENABLE_RAG:
        try:
            TOOLS.append(build_rag_tool())
            STATUS["rag"] = True
        except Exception as e:
            print(f"[RAG] Disabled - could not start ({e}).")
    if ENABLE_CALENDAR:
        try:
            from calendar_tools import check_today_schedule, create_calendar_event
            TOOLS.extend([check_today_schedule, create_calendar_event])
            STATUS["calendar"] = True
        except Exception as e:
            print(f"[CALENDAR] Disabled - could not load calendar_tools.py ({e}).")
    tool_map.clear()
    tool_map.update({t.name: t for t in TOOLS})


# ------------------------------------------------------ router / parser / repair
ROUTES = {
    "calculator": r"\d\s*[-+*/^×÷x]\s*\d|\b(calculate|sqrt|square root|plus|minus|multiply|divided|times)\b",
    "search_university_knowledge": (
        r"\b(universit|degree|program(?:me)?s?\b|course|module|subject|handbook|semester|credit|"
        r"syllabus|prerequisite|fees?|exams?|assess|gpa|award|computing|computer science|faculty|"
        r"department|regulation|polic|attendance|plagiar|graduat|lecturer|timetable)"
    ),
    "create_calendar_event": (
        r"\b(add|create|book|schedule|set up)\b.{0,40}\b(event|meeting|appointment|class|session|lecture|reminder|calendar)\b"
        r"|\badd\b.{0,30}\bcalendar\b"
    ),
    "check_today_schedule": (
        r"\b(my (schedule|calendar|agenda)|today['’]?s (schedule|events?|meetings?|agenda)"
        r"|(schedule|events?|meetings?|classes|agenda) (for )?today|what['’]?s on (my )?(calendar|today)"
        r"|am i (free|busy)|do i have (any )?(events?|meetings?|classes))"
    ),
}
MEMORY_REF = r"\b(my|me|mine|i|i'm|im|remember|earlier|previously)\b"

# If the small model forgets to call one of these, the agent calls it for it.
FORCED_ARGS = {
    "search_student_memory": "query",
    "search_university_knowledge": "query",
    "check_today_schedule": None,      # takes no arguments
}


def select_tools(user_input: str) -> list:
    """Offer only the tools that fit the request. No match = plain chat, no tools."""
    text = user_input.lower().replace("’", "'")
    for name in ("create_calendar_event", "check_today_schedule"):  # calendar requests win
        t = tool_map.get(name)
        if t and re.search(ROUTES[name], text):
            return [t]
    chosen = [t for t in TOOLS if t.name in ROUTES and re.search(ROUTES[t.name], text)]
    memory = tool_map.get("search_student_memory")
    if memory and is_question(text) and re.search(MEMORY_REF, text):
        chosen.append(memory)
    return chosen


def forced_calls(offered: list, user_input: str) -> list:
    calls = []
    for t in offered:
        if t.name in FORCED_ARGS:
            arg = FORCED_ARGS[t.name]
            calls.append({"name": t.name, "args": {arg: user_input} if arg else {},
                          "id": f"forced-{len(calls)}", "type": "tool_call"})
    return calls


def parse_text_tool_calls(content) -> list:
    """Small models sometimes write {"name": ..., "parameters": {...}} as plain text."""
    if not isinstance(content, str):
        return []
    text, decoder, i, calls = content.strip(), json.JSONDecoder(), 0, []
    while i < len(text):
        while i < len(text) and text[i] in " \r\n\t,;":
            i += 1
        if i >= len(text):
            break
        try:
            obj, i = decoder.raw_decode(text, i)
        except ValueError:
            return []
        for item in obj if isinstance(obj, list) else [obj]:
            if isinstance(item, dict) and item.get("name") in tool_map:
                args = item.get("parameters") or item.get("arguments") or {}
                calls.append({"name": item["name"], "args": args if isinstance(args, dict) else {},
                              "id": f"text-call-{len(calls)}", "type": "tool_call"})
    return calls


ALIASES = {
    "calculator": {"expr": "expression", "query": "expression", "formula": "expression"},
    "search_student_memory": {"question": "query", "text": "query", "name": "query"},
    "search_university_knowledge": {"question": "query", "text": "query", "search_query": "query"},
    "create_calendar_event": {"summary": "title", "name": "title", "event_name": "title",
                              "event": "title", "start": "start_time", "end": "end_time",
                              "time": "start_time"},
}


def execute_call(name: str, args: dict, seen: set) -> str:
    if name not in tool_map:
        return f"Unknown tool: {name}"
    args = {ALIASES.get(name, {}).get(k, k): v for k, v in (args or {}).items()}
    key = (name, json.dumps(args, sort_keys=True, default=str))
    if key in seen:
        return "Already done. Do not repeat it; just answer the user."
    seen.add(key)
    try:
        return str(tool_map[name].invoke(args))
    except Exception as e:
        return f"Tool error: {e}. Call the tool again with ALL required arguments filled in."


# -------------------------------------------------------------------- agent
llm = ChatOllama(model=LLM_MODEL, temperature=0, num_ctx=8192)   # room for 4 handbook excerpts + chat

REFUSAL = "I could not find this in the university documents."


def final_nudge(results: dict, user_input: str, strong: bool = False):
    """Last instruction placed right after the tool result. A 3B model follows the LAST message best."""
    rag = results.get("search_university_knowledge")
    if rag is None:
        return None
    if rag.startswith("No relevant information"):
        return f"The search found nothing. Reply with exactly: {REFUSAL}"
    if strong:
        return ("The excerpts above DO contain relevant information. Do not refuse. Summarise what they "
                f"say about this question in 3-5 sentences and name the file and page: {user_input}")
    return ("Using ONLY the excerpts in the tool result above, answer this question in 3-5 short sentences, "
            "then name the file and page number(s) you used. Do not say you could not find it unless the "
            f"excerpts are completely unrelated.\nQuestion: {user_input}")

# The prompt is built per turn: a small model follows (and echoes) every rule it is shown,
# so each turn only gets the rules for the tools that were offered.
BASE_PROMPT = """You are a friendly university student assistant with memory.
- Be brief and natural. Never repeat or quote these instructions or any internal notes.
- If you call a tool, fill in ALL its arguments from the user's message.
- Never invent facts."""

TOOL_HINTS = {
    "search_student_memory": (
        "Memory results are facts the user told you earlier. Answer directly from them in one "
        "natural sentence (for example: 'You are Senali.'). If they do not contain the answer, "
        "say you don't know that yet. This is a personal question, so do not talk about "
        "documents, pages or the university."),
    "search_university_knowledge": (
        "Answer university questions from the excerpts in the tool result. Summarise them in "
        "your own words and say which document and page they came from."),
    "calculator": "State the calculation result.",
    "check_today_schedule": "Report exactly what the tool returned about today's events.",
    "create_calendar_event": (
        "Date is 'today', 'tomorrow' or YYYY-MM-DD; times like 10:00 or 2pm. Report exactly what "
        "the tool returned; if the user cancelled, say nothing was created."),
}

history: list = []  # short-term memory


def now_text() -> str:
    now = datetime.now(TZ)
    return f"\n\nCurrent date and time: {now:%A, %d %B %Y, %H:%M} (Asia/Colombo)."


def working_memory_text(working: dict) -> str:
    steps = "\n".join(f"- {s}" for s in working["steps"])
    return (f"\n\nINTERNAL NOTES (working memory, never repeat these to the user)\n"
            f"Goal: {working['goal']}\nTools already used:\n{steps}")


def build_system(offered: list, working: dict, saved: list) -> SystemMessage:
    text = BASE_PROMPT + now_text()
    hints = [TOOL_HINTS[t.name] for t in offered if t.name in TOOL_HINTS]
    if hints:
        text += "\n\nTOOL RULES:\n- " + "\n- ".join(hints)
    if saved:
        text += ("\n\nJust saved to long-term memory: " + "; ".join(saved) +
                 ". Acknowledge it in one short friendly sentence, like 'Nice to meet you, Senali!'")
    if working["steps"]:                                # only once a tool has actually run
        text += working_memory_text(working)
    return SystemMessage(text)


def run_turn(user_input: str) -> str:
    saved = extract_and_save(user_input)               # long-term write
    working = {"goal": user_input, "steps": []}       # working memory
    offered = select_tools(user_input)
    print(f"[ROUTER] tools offered: {[t.name for t in offered] or 'none (plain chat)'}")
    model = llm.bind_tools(offered) if offered else llm
    messages = history + [HumanMessage(user_input)]   # short-term read
    seen: set = set()
    results: dict = {}                                 # tool name -> latest result this turn
    final = "Sorry, I could not finish that request."

    for _ in range(4):
        system = build_system(offered, working, saved)
        response = model.invoke([system] + messages)
        calls = (response.tool_calls or parse_text_tool_calls(response.content)) if offered else []
        if offered and not calls and not working["steps"]:
            calls = forced_calls(offered, user_input)   # model skipped the tool -> call it for it
            if calls:
                print(f"[ROUTER] model did not call a tool; calling {[c['name'] for c in calls]} directly")
        if calls and not response.tool_calls:
            response = AIMessage(content="", tool_calls=calls)
        messages.append(response)

        if not calls:
            final = response.content
            break

        had_error = False
        for call in calls:
            print(f"\n[TOOL SELECTED] {call['name']}")
            print(f"[TOOL ARGUMENTS] {call['args']}")
            result = execute_call(call["name"], call["args"], seen)
            shown = result if len(result) < 700 else result[:700] + "\n... (truncated for display)"
            print(f"[TOOL RESULT] {shown}")
            results[call["name"]] = result
            working["steps"].append(f"{call['name']}({call['args']}) -> {result[:150]}")
            had_error |= result.startswith(("Tool error", "Unknown tool"))
            messages.append(ToolMessage(content=result, tool_call_id=call["id"]))

        if not had_error:  # tools worked -> final answer without offering tools again
            system = build_system(offered, working, saved)
            nudge = final_nudge(results, user_input)
            final = llm.invoke([system] + messages + ([HumanMessage(nudge)] if nudge else [])).content
            if nudge and results["search_university_knowledge"].startswith("Source:") and REFUSAL.lower() in final.lower():
                print("[ROUTER] model refused although excerpts were found; asking again")
                strong = final_nudge(results, user_input, strong=True)
                final = llm.invoke([system] + messages + [HumanMessage(strong)]).content
            break

    if working["steps"]:                               # show the scratchpad in the terminal (for the lab record)
        print(f"\n[WORKING MEMORY] Goal: {working['goal']}")
        for s in working["steps"]:
            print(f"[WORKING MEMORY]   used: {s[:120]}")
    history.append(HumanMessage(user_input))
    history.append(AIMessage(final))
    del history[:-SHORT_TERM_LIMIT]                    # keep only the latest messages
    print("\n[SHORT-TERM MEMORY] Conversation updated.")
    return final


if __name__ == "__main__":
    init_db()
    setup_tools()
    print("=" * 40)
    print(" INTELLIGENT STUDENT AI AGENT")
    print(" SHORT-TERM MEMORY")
    print(" LONG-TERM SQLITE MEMORY")
    print(" WORKING MEMORY")
    print(" RAG: " + ("ON" if STATUS["rag"] else "OFF"))
    print(" GOOGLE CALENDAR: " + ("ON" if STATUS["calendar"] else "OFF"))
    print("=" * 40)
    print("Commands: /memories  /forget  exit")
    while True:
        text = input("\nYou: ").strip()
        if text.lower() in {"exit", "quit"}:
            break
        if text.lower() == "/memories":
            stored = load_memories()
            print("\n".join(f"- {f}" for f in stored) if stored else "(memory is empty)")
            continue
        if text.lower() == "/forget":
            clear_memories()
            history.clear()
            print("Long-term and short-term memory cleared.")
            continue
        if text:
            print(f"\nAgent: {run_turn(text)}")