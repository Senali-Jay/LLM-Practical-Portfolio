"""
PUSL 3205 - Lab 6, Part A + multi-tool exercise
Tool-using agent: Ollama (llama3.2:3b) + LangChain, controlling Windows.

Install:  pip install langchain langchain-ollama pyautogui pygetwindow psutil
Run:      python agent.py

Small local models are unreliable with many tools, so this agent adds three safeguards:
  1. ROUTER      - only the tools that match the request are offered to the model
  2. TEXT PARSER - if the model writes a tool call as plain JSON text, it is still executed
  3. ARG REPAIR  - common wrong argument names are fixed, duplicate calls are skipped
"""
import pyperclip
import datetime
import json
import os
import platform
import re
import subprocess
import time

import psutil
import pyautogui
import pygetwindow as gw
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

pyautogui.FAILSAFE = True# move the mouse to the top-left corner to abort
pyautogui.PAUSE = 0.02  # default is 0.1 s after EVERY keystroke

# ---------------------------------------------------------------- helpers
def focus_window(title_part: str, timeout: float = 5.0) -> bool:
    """Wait for a window whose title contains `title_part`, then bring it to front."""
    end = time.time() + timeout
    while time.time() < end:
        windows = gw.getWindowsWithTitle(title_part)
        if windows:
            win = windows[0]
            try:
                if win.isMinimized:
                    win.restore()
                win.activate()
            except Exception:
                pass  # pygetwindow sometimes raises even though focus worked
            time.sleep(0.5)
            return True
        time.sleep(0.3)
    return False


def _sqrt_inner(expr: str):
    """If expr is a square root (sqrt(x), x**(1/2), x**0.5) return the inside, else None."""
    m = re.fullmatch(r"sqrt\((.+)\)", expr)
    if m:
        return m.group(1)
    m = re.fullmatch(r"(?:\((.+)\)|([0-9.]+))\*\*(?:\(1/2\)|0\.5)", expr)
    if m:
        return m.group(1) or m.group(2)
    return None


# ------------------------------------------------------------------ tools
@tool
def open_calculator(expression: str) -> str:
    """Open the Windows Calculator and type a maths expression into it.
    Use this for ANY calculation. Examples: '25*4', '(3+5)/2', '2**5' (power),
    'sqrt(16)' (square root). For square roots always use sqrt(x)."""
    expr = (
        expression.replace("^", "**").replace("×", "*").replace("x", "*")
        .replace("X", "*").replace("÷", "/").replace(" ", "")
    )
    inner = _sqrt_inner(expr)
    body = inner if inner else expr
    if not re.fullmatch(r"[0-9+\-*/().]+", body):
        return f"Invalid expression: {expression!r}"
    try:
        value = eval(body, {"__builtins__": {}}, {})  # safe: characters are whitelisted
        if inner:
            if value < 0:
                return "Cannot take the square root of a negative number."
            value = value ** 0.5
        answer = int(value) if float(value).is_integer() else round(value, 10)
    except Exception as e:
        return f"Could not evaluate {expr}: {e}"

    print(f"[EXECUTING] Opening Windows Calculator for {expr} ...")
    subprocess.Popen("calc.exe")
    time.sleep(2)
    if not focus_window("Calculator"):
        return "Calculator did not open."
    pyautogui.hotkey("alt", "2")        # Scientific mode
    time.sleep(0.7)
    pyautogui.press("esc")              # clear any old entry
    pyautogui.write(body.replace("**", "^"), interval=0.1)
    pyautogui.press("enter")            # evaluate what is inside
    if inner:
        time.sleep(0.3)
        pyautogui.write("@")            # Calculator's square-root shortcut
    return f"Entered {expr} into Windows Calculator. The result is {answer}."


@tool
def get_date_time() -> str:
    """Get the current date and time of this computer."""
    return datetime.datetime.now().strftime("%A, %d %B %Y, %I:%M %p")


@tool
def open_notepad(text: str) -> str:
    """Open Windows Notepad and type the given text into it.
    The 'text' argument is required: the exact words to write."""
    print("[EXECUTING] Opening Notepad ...")
    subprocess.Popen("notepad.exe")
    time.sleep(2)
    if not focus_window("Notepad"):
        return "Notepad did not open."
    pyperclip.copy(text)
    pyautogui.hotkey("ctrl", "v")   # instant, and handles any characters
    return f"Wrote '{text}' in Notepad."


@tool
def search_files(directory: str, query: str) -> str:
    """Search a directory (including sub-folders) for files by name or extension.
    directory example: 'D:\\MSC AI'.
    query example: '.pdf' (extension, include the dot) or 'handbook' (part of a name)."""
    if not os.path.isdir(directory):
        return f"Directory not found: {directory}"
    q = query.lower().strip().lstrip("*")
    skip = {"rag_env", ".git", "node_modules", "__pycache__"}
    matches = []
    for root, dirs, files in os.walk(directory):
        dirs[:] = [d for d in dirs if d not in skip]
        for name in files:
            n = name.lower()
            if (q.startswith(".") and n.endswith(q)) or (not q.startswith(".") and q in n):
                matches.append(os.path.join(root, name))
    if not matches:
        return f"No files matching '{query}' found in {directory}."
    shown = matches[:50]
    extra = f"\n... and {len(matches) - 50} more" if len(matches) > 50 else ""
    return f"Found {len(matches)} file(s):\n" + "\n".join(shown) + extra


@tool
def create_text_file(file_path: str, content: str) -> str:
    """Create a text file at the full path given (for example 'D:\\MSC AI\\test.txt')
    containing the given content. Both file_path and content are required."""
    try:
        folder = os.path.dirname(file_path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Created {file_path} with content: {content}"
    except Exception as e:
        return f"Could not create file: {e}"


@tool
def get_system_info() -> str:
    """Get the computer's operating system, processor and memory information."""
    mem = psutil.virtual_memory()
    return (
        f"OS: {platform.system()} {platform.release()} ({platform.version()})\n"
        f"Processor: {platform.processor()}\n"
        f"Cores: {psutil.cpu_count(logical=False)} physical / {psutil.cpu_count(logical=True)} logical\n"
        f"RAM: {mem.total / 1024**3:.1f} GB total, {mem.available / 1024**3:.1f} GB available"
    )


# Part A: use only [open_calculator].  Exercise: use ALL_TOOLS.
ALL_TOOLS = [
    open_calculator, get_date_time, open_notepad,
    search_files, create_text_file, get_system_info,
]
TOOLS = ALL_TOOLS  # <- change to [open_calculator] for Part A
tool_map = {t.name: t for t in TOOLS}

# ------------------------------------------------------ 1. ROUTER
ROUTES = {
    "open_calculator": r"\d\s*[-+*/^×÷x]\s*\d|\b(calculate|calculator|sqrt|square root|plus|minus|multiply|multiplied|divided|times)\b",
    "get_date_time": r"\b(date|time|today|clock)\b",
    "open_notepad": r"\bnotepad\b",
    "search_files": r"\b(find|search|locate|look for|list)\b",
    "create_text_file": r"\b(create|make|save|generate)\b.*\b(file|txt)\b",
    "get_system_info": r"\b(specs?|specifications?|system info(rmation)?|processor|cpu|ram|memory|operating system)\b",
}


def select_tools(user_input: str) -> list:
    """Offer the model only the tools that match the request (all tools if none match)."""
    text = user_input.lower()
    chosen = [t for t in TOOLS if t.name in ROUTES and re.search(ROUTES[t.name], text)]
    return chosen or TOOLS


# ------------------------------------------------------ 2. TEXT PARSER
def parse_text_tool_calls(content) -> list:
    """Small models sometimes write {"name": ..., "parameters": {...}} as plain text.
    Turn that text into real tool calls."""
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
            return []  # not pure JSON -> it is a normal answer
        for item in obj if isinstance(obj, list) else [obj]:
            if isinstance(item, dict) and item.get("name") in tool_map:
                args = item.get("parameters") or item.get("arguments") or {}
                calls.append({"name": item["name"], "args": args if isinstance(args, dict) else {},
                              "id": f"text-call-{len(calls)}", "type": "tool_call"})
    return calls


# ------------------------------------------------------ 3. ARG REPAIR
ALIASES = {
    "create_text_file": {"path": "file_path", "filepath": "file_path", "filename": "file_path",
                         "file_name": "file_path", "text": "content"},
    "search_files": {"path": "directory", "dir": "directory", "folder": "directory",
                     "extension": "query", "name": "query", "pattern": "query"},
    "open_notepad": {"content": "text", "message": "text"},
    "open_calculator": {"expr": "expression", "formula": "expression", "query": "expression"},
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


# -------------------------------------------------------------------- LLM
llm = ChatOllama(model="llama3.2:3b", temperature=0)

SYSTEM_PROMPT = """You are an assistant that controls a Windows computer using tools.
When the request needs an action, call the matching tool with ALL of its arguments
filled in from the user's message. Never leave arguments empty.
After a tool result arrives, reply to the user in one short sentence.
Do not call the same tool twice."""


# ------------------------------------------------------- agent execution loop
def run_agent(user_input: str, history: list) -> str:
    offered = select_tools(user_input)
    print(f"[ROUTER] tools offered: {[t.name for t in offered]}")
    model = llm.bind_tools(offered)
    messages = [SystemMessage(SYSTEM_PROMPT)] + history + [HumanMessage(user_input)]
    seen: set = set()
    final = "Sorry, I could not finish that request."

    for _ in range(4):  # max steps, avoids infinite loops
        response = model.invoke(messages)
        calls = response.tool_calls or parse_text_tool_calls(response.content)
        if calls and not response.tool_calls:  # parsed from text -> rebuild a proper message
            response = AIMessage(content="", tool_calls=calls)
        messages.append(response)

        if not calls:  # normal answer
            final = response.content
            break

        had_error = False
        for call in calls:
            print(f"\n[TOOL SELECTED] {call['name']}")
            print(f"[TOOL ARGUMENTS] {call['args']}")
            result = execute_call(call["name"], call["args"], seen)
            print(f"[TOOL RESULT] {result}")
            had_error |= result.startswith(("Tool error", "Unknown tool"))
            messages.append(ToolMessage(content=result, tool_call_id=call["id"]))

        if not had_error:  # tools worked -> write the final answer without offering tools again
            final = llm.invoke(messages).content
            break

    history.append(HumanMessage(user_input))
    history.append(AIMessage(final))
    del history[:-10]
    return final


if __name__ == "__main__":
    print("Tool-using agent ready. Type 'exit' to quit.")
    chat_history: list = []
    while True:
        user_text = input("\nYou: ").strip()
        if user_text.lower() in {"exit", "quit"}:
            break
        if user_text:
            print(f"\nAgent: {run_agent(user_text, chat_history)}")
