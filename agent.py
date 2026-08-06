"""
Coding Agent Tutorial — Merged Version
=======================================

A teaching-first agent that evolves through three steps:
  Step 1: Stateless prompt (no memory, no tools — just ask and answer)
  Step 2: Memory loop (conversation history gives context across turns)
  Step 3: Full autonomous agent (tools + execution + agentic loop)

Each step is a standalone function you can demo independently.

Run:
    pip install openai
    export FRIENDLI_API_KEY="your-key-here"
    python agent_merged.py
"""

import json
import os
import subprocess
import sys
from openai import OpenAI

# ─────────────────────────────────────────────────────────────────────────────
# CLIENT SETUP
# FriendliAI is OpenAI-compatible: same SDK, different base_url.
# This is where FriendliAI fits — it's the inference engine behind the API.
# ─────────────────────────────────────────────────────────────────────────────

client = OpenAI(
    base_url="https://api.friendli.ai/serverless/v1",
    api_key=os.environ.get("FRIENDLI_API_KEY"),
)

MODEL = "zai-org/GLM-5.2"


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1: STATELESS PROMPT (The Naive Loop)
# ══════════════════════════════════════════════════════════════════════════════
# The simplest possible interaction: one message in, one response out.
# No memory of previous turns. No ability to act. Just text generation.

def step_1_naive_prompt(prompt: str) -> str:
    """Single-shot prompt — no memory, no tools."""
    print("\n--- Step 1: Stateless Prompt ---")

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
    )

    reply = response.choices[0].message.content
    print(f"\nAgent: {reply}\n")
    return reply


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2: MEMORY LOOP (Conversation State)
# ══════════════════════════════════════════════════════════════════════════════
# Now we persist messages across turns. The model can reference earlier context.
# Still can't DO anything — but it can remember and reason across a conversation.

conversation_history = [
    {"role": "system", "content": "You are a helpful coding assistant. Keep answers brief."},
]


def step_2_memory_loop(user_message: str) -> str:
    """Multi-turn conversation with persistent memory."""
    print("\n--- Step 2: Memory Loop ---")

    conversation_history.append({"role": "user", "content": user_message})

    response = client.chat.completions.create(
        model=MODEL,
        messages=conversation_history,
    )

    reply = response.choices[0].message.content
    conversation_history.append({"role": "assistant", "content": reply})

    print(f"\nAgent: {reply}\n")
    return reply


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3: FULL AUTONOMOUS AGENT (Tools + Loop)
# ══════════════════════════════════════════════════════════════════════════════
# Now we add:
#   - Tool definitions (what the model CAN do)
#   - Tool implementations (what ACTUALLY happens — under developer control)
#   - The agentic loop (keep going until the task is done)
#
# The model decides what to do. The harness executes it. Results feed back in.
# ─────────────────────────────────────────────────────────────────────────────

# --- Tool Definitions (sent to the model) ---

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file at the given path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "The file path to read"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file. Creates or overwrites.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "The file path to write to"},
                    "content": {"type": "string", "description": "The content to write"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command and return its output.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The shell command to execute"},
                },
                "required": ["command"],
            },
        },
    },
]

# --- Tool Implementations (the harness — entirely under developer control) ---


def read_file(path: str) -> str:
    try:
        with open(path, "r") as f:
            return f.read()
    except FileNotFoundError:
        return f"Error: File '{path}' not found."
    except Exception as e:
        return f"Error reading file: {e}"


def write_file(path: str, content: str) -> str:
    try:
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        with open(path, "w") as f:
            f.write(content)
        return f"Successfully wrote {len(content)} characters to '{path}'."
    except Exception as e:
        return f"Error writing file: {e}"


def run_command(command: str) -> str:
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=30)
        output = ""
        if result.stdout:
            output += result.stdout
        if result.stderr:
            output += ("\n" if output else "") + result.stderr
        if result.returncode != 0:
            output += f"\n[Exit code: {result.returncode}]"
        return output if output else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Command timed out after 30 seconds."
    except Exception as e:
        return f"Error running command: {e}"


TOOL_FUNCTIONS = {
    "read_file": read_file,
    "write_file": write_file,
    "run_command": run_command,
}

# --- The Agentic Loop ---

SYSTEM_PROMPT = """You are a coding agent. You can read files, write files, and run shell commands.

Rules:
- Break complex tasks into steps
- Read existing files before modifying them
- After writing code, run it to verify it works
- If a command fails, read the error and fix the issue
- When the task is complete, respond WITHOUT any tool calls to signal you are done
"""


def step_3_agent(task: str, max_iterations: int = 10):
    """Full autonomous agent — tools + loop + memory."""
    print(f"\n{'='*60}")
    print(f"  Step 3: Autonomous Agent")
    print(f"{'='*60}")
    print(f"  Task: {task}\n")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]

    for iteration in range(1, max_iterations + 1):
        print(f"── Iteration {iteration}/{max_iterations} ──")

        # Small delay to avoid rate limiting
        if iteration > 1:
            import time; time.sleep(2)

        # Call the model
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )

        message = response.choices[0].message

        # Does the model want to use tools?
        if message.tool_calls:
            # Add assistant message with tool calls to history
            messages.append({
                "role": "assistant",
                "tool_calls": [tc.model_dump() for tc in message.tool_calls],
            })

            # Execute each tool call
            for tool_call in message.tool_calls:
                fn_name = tool_call.function.name
                args = json.loads(tool_call.function.arguments)
                print(f"  🔧 {fn_name}({json.dumps(args, indent=2)})")

                # Harness executes the tool — this is developer-controlled
                result = TOOL_FUNCTIONS[fn_name](**args)

                display = result[:150] + "..." if len(result) > 150 else result
                print(f"  ✅ {display}\n")

                # Feed result back into conversation
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })
        else:
            # No tool calls — model is done
            print(f"\n{'='*60}")
            print(f"  ✨ TASK COMPLETE")
            print(f"{'='*60}")
            print(f"\n{message.content}\n")
            return message.content

    print("\n⚠️  Reached max iterations.")
    return None


# ─────────────────────────────────────────────────────────────────────────────
# DEMO RUNNER
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    BUGGY_CODE = '''def paginate(items, page, page_size=3):
    start = page * page_size
    end = start + page_size
    return items[start:end]'''

    step = sys.argv[1] if len(sys.argv) > 1 else "3"

    if step == "1":
        step_1_naive_prompt(f"What's wrong with this pagination function?\n\n{BUGGY_CODE}")

    elif step == "2":
        step_2_memory_loop(f"What's wrong with this pagination function?\n\n{BUGGY_CODE}")
        import time; time.sleep(2)
        step_2_memory_loop("How would you fix it?")

    elif step == "3":
        task = "There's a bug in buggy.py — page 1 should return the first items but it doesn't. Read buggy.py, fix the bug, save the fixed version as buggy_fix.py, and run buggy_fix.py to confirm the output is correct."
        step_3_agent(task)

    else:
        print("Usage: python agent.py [1|2|3]")
