import os
import subprocess
import traceback
from typing import Literal

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, MessagesState
from langgraph.prebuilt import ToolNode


# --- 1. Define Tools ---
@tool
def execute_command(command: str):
    """Execute a terminal command."""
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=30)
        return f"STDOUT: {result.stdout}\nSTDERR: {result.stderr}\nReturn Code: {result.returncode}"
    except Exception as e:
        return f"Error executing command: {str(e)}"

@tool
def create_file(path: str, content: str = ""):
    """Create a file at the specified path with the given content."""
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            f.write(content)
        return f"File created at {path}"
    except Exception as e:
        return f"Error creating file: {str(e)}"

@tool
def delete_file(path: str):
    """Delete the file at the specified path."""
    try:
        if os.path.exists(path):
            os.remove(path)
            return f"File deleted at {path}"
        else:
            return f"File not found: {path}"
    except Exception as e:
        return f"Error deleting file: {str(e)}"

tools = [execute_command, create_file, delete_file]
tool_node = ToolNode(tools)

# --- 2. Set up LLM ---
# Qwen2.5-3B via Ollama
model_name = "llama3.1"
model = ChatOllama(
    model=model_name,
    temperature=0.0,
).bind_tools(tools)

# --- 3. Define Graph Logic ---
def call_model(state: MessagesState):
    messages = state['messages']
    print(messages)
    response = model.invoke(messages)
    return {"messages": [response]}

def should_continue(state: MessagesState) -> Literal["tools", "__end__"]:
    messages = state['messages']
    last_message = messages[-1]
    if last_message.tool_calls:
        return "tools"
    return "__end__"

workflow = StateGraph(MessagesState)
workflow.add_node("agent", call_model)
workflow.add_node("tools", tool_node)

workflow.add_edge(START, "agent")
workflow.add_conditional_edges("agent", should_continue)
workflow.add_edge("tools", "agent")

checkpointer = MemorySaver()
app = workflow.compile(checkpointer=checkpointer, interrupt_before=["tools"])

# --- 4. Textual TUI ---
from textual.app import App, ComposeResult
from textual.widgets import Input, RichLog, Header, Footer
from textual.binding import Binding

class AgentTUI(App):
    CSS = """
    RichLog {
        height: 1fr;
        border: solid green;
        margin: 1;
    }
    Input {
        dock: bottom;
    }
    .system { color: #FFA500; }
    .user { color: #00FFFF; }
    .agent { color: #00FF00; }
    .tool { color: #FF00FF; }
    """

    BINDINGS = [
        Binding("ctrl+c", "quit", "Quit"),
    ]

    def __init__(self, agent_app):
        super().__init__()
        self.messages = []
        self.agent_app = agent_app
        self.config = {"configurable": {"thread_id": "1"}}
        self.waiting_for_approval = False

    def compose(self) -> ComposeResult:
        yield Header()
        yield RichLog(highlight=True, markup=True)
        yield Input(placeholder="Type your message here...")
        yield Footer()

    def on_mount(self) -> None:
        self.log_widget = self.query_one(RichLog)
        self.log_widget.write(f"[system] Welcome to the LangGraph Agent TUI ({model_name})[/system]")

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if self.waiting_for_approval:
            if event.value.strip() == "y":
                self.action_approve()
                return
            self.log_widget.write("[system] Please approve (y) or reject (n) the tool call first.[/system]")
            return

        user_input = event.value.strip()
        if not user_input:
            return

        self.log_widget.write(f"[user] You: {user_input}[/user]")
        event.input.value = ""

        self.run_agent(HumanMessage(content=user_input))

    def run_agent(self, input_data=None):
        try:
            if input_data:
                self.messages.append(input_data)
                result = self.agent_app.invoke({"messages": self.messages}, self.config)
            else:
                result = self.agent_app.invoke({}, self.config)

            self.messages = result["messages"]
            last_msg = self.messages[-1]

            if last_msg.content:
                self.log_widget.write(f"[agent] Agent: {last_msg.content}[/agent]")

            if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
                for tc in last_msg.tool_calls:
                    self.log_widget.write(
                        f"[tool] Requesting permission for: {tc['name']}({tc['args']})[/tool]"
                    )
                self.log_widget.write(
                    "[system] Press 'y' to approve or 'n' to reject.[/system]"
                )
                self.waiting_for_approval = True

        except Exception as e:
            self.log_widget.write(f"[system] Error: {str(e)}[/system]\n{str(traceback.format_exc())}")

    def action_approve(self):
        if not self.waiting_for_approval:
            return

        self.log_widget.write("[system] Approved.[/system]")
        self.waiting_for_approval = False
        self.run_agent(None)

    def action_reject(self):
        if not self.waiting_for_approval:
            return
        self.log_widget.write("[system] Rejected.[/system]")
        self.waiting_for_approval = False
        
        snapshot = self.agent_app.get_state(self.config)
        last_msg = snapshot.values["messages"][-1]
        
        tool_outputs = []
        for tc in last_msg.tool_calls:
            tool_outputs.append(ToolMessage(
                tool_call_id=tc["id"],
                content="User rejected the tool execution."
            ))
        
        self.run_agent(HumanMessage(content=user_input))


def debug():
    config = {"configurable": {"thread_id": "1"}}
    user_content = "Hello"
    input_data = {"messages":[HumanMessage(content=user_content)]}
    tui = AgentTUI(app)
    tui.run_agent(input_data)


if __name__ == "__main__":
    tui = AgentTUI(app)
    tui.run()
    # debug()
