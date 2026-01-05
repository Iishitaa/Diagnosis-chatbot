from typing import Literal, Dict, Any
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph, MessagesState
from langgraph.prebuilt import ToolNode

import os
from tools.detection import ChestXRayDetectionTool
from tools.classification import ChestXRayClassificationTool

# ✅ Set the remote Ollama server running in Docker
OLLAMA_SERVER_URL = "http://narmada.merai.cloud:11434"

# ✅ Initialize Ollama model
model = ChatOllama(
    model="llama3.3:70b-instruct-q6_K",
    base_url=OLLAMA_SERVER_URL,  # Connect to remote server
    temperature=0.7
)

# ✅ Initialize tools
detection_tool = ChestXRayDetectionTool(model_path="/mnt/nvme_disk2/User_data/ss57076k/medchat/models/detection.pt")
classification_tool = ChestXRayClassificationTool()

# ✅ Register tools as LangChain tools
tools = [detection_tool, classification_tool]
tool_node = ToolNode(tools)

from langgraph.graph import END

def should_continue(state: MessagesState) -> Literal["tools", END]:
    messages = state['messages']
    last_message = messages[-1]

    # Extract content properly (for AIMessage and dict cases)
    content = getattr(last_message, "content", "")

    # ✅ Route to 'tools' if image is detected or tool calls exist
    if isinstance(content, str) and "image_path" in content:
        return "tools"
    if getattr(last_message, "tool_calls", None):
        return "tools"

    # ✅ Ensure workflow ends properly when needed
    return END


# ✅ Function to call the LLM model and decide if a tool is needed
def call_model(state: MessagesState):
    messages = state['messages']
    response = model.invoke(messages)
    return {"messages": [response]}

# ✅ Function to execute the tool (only if an image is provided)
def execute_tools(state: MessagesState) -> Dict[str, Any]:
    messages = state["messages"]
    last_message = messages[-1]
    
    image_path = None
    query = ""

    # Extract image path and query from messages
    for message in messages:
        content = message.get("content", "")
        if isinstance(content, str):
            if content.startswith("image_path: "):
                image_path = content.replace("image_path: ", "").strip()
            else:
                query = content
        elif isinstance(content, list):
            for item in content:
                if item.get("type") == "text":
                    query = item.get("text", "")

    # ✅ No image, model just provides an answer (No tool execution)
    if not image_path or not os.path.exists(image_path):
        return {
            "messages": [{"role": "assistant", "content": "🔹 No image uploaded. Let me assist you based on your query."}]
        }

    # ✅ Decide which tool to use based on query
    if "classify" in query.lower():
        tool = classification_tool
    else:
        tool = detection_tool  # Default to detection

    print(f"🔍 Running {tool.name} on image: {image_path}")
    result = tool.run(image_path)
    
    return {"messages": [{"role": "assistant", "content": f"✅ Analysis Complete:\n{result}"}]}

# ✅ Define a new graph for the agent
workflow = StateGraph(MessagesState)
workflow.add_node("agent", call_model)
workflow.add_node("tools", execute_tools)

# ✅ Set the entrypoint
workflow.add_edge(START, "agent")

# ✅ Add conditional logic
workflow.add_conditional_edges("agent", should_continue)

# ✅ Connect tools back to agent
workflow.add_edge("tools", "agent")

# ✅ Initialize memory for persistence
checkpointer = MemorySaver()

# ✅ Compile the workflow
app = workflow.compile(checkpointer=checkpointer)

# ✅ Test Cases
# Case 1: User uploads an image and asks for analysis
image_path = "/mnt/nvme_disk2/User_data/data_kanpur/transformed_data/rtdtr_yolo/images/test/ 121(7).png"  # Replace with actual image path
final_state = app.invoke(
    {"messages": [
        {"role": "user", "content": f"image_path: {image_path}"}, 
        {"role": "user", "content": "Analyze this X-ray for abnormalities"}
    ]},
    config={"configurable": {"thread_id": 42}}
)
print(final_state["messages"][-1].content)


