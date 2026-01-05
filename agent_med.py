import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Dict, Any
from tools import classification, detection, segmentation, heatmap
import re
import os
from langchain_ollama import ChatOllama
from langchain.memory import ConversationBufferMemory

torch.cuda.set_device(2)
OLLAMA_SERVER_URL = "http://narmada.merai.cloud:11434"
memory = ConversationBufferMemory(memory_key="chat_history")

class MedChat:
    """
    AI agent that dynamically selects and runs medical imaging tools 
    based on user queries.
    """
    tools = {
        "classification": classification.ChestXRayClassificationTool(),
        "detection": detection.ChestXRayDetectionTool('/mnt/nvme_disk2/User_data/ss57076k/medchat/models/detection.pt'),
        "segmentation": segmentation.ChestXRaySegmentationTool(),
        "heatmap": heatmap.HeatmapGenerationTool('/mnt/nvme_disk2/User_data/ss57076k/medchat/models/best_active_vs_latent.pt')
    }

    def __init__(self, model_name="mistralai/Mistral-7B-Instruct-v0.1", device="cuda"):
        """
        Initialize MedChat agent with a lightweight model.

        Args:
            model_name (str): Hugging Face model name for lightweight processing.
            device (str): 'cuda' for GPU, 'cpu' otherwise.
        """
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.memory = memory
        # # Load lightweight model
        # self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device)

        self.model = ChatOllama(
            model=model_name,
            base_url=OLLAMA_SERVER_URL,  # Connect to remote server
            temperature=0.7)


        # Available tools
        self.tools = {
            "classification": classification.ChestXRayClassificationTool(),
            "detection": detection.ChestXRayDetectionTool('/mnt/nvme_disk2/User_data/ss57076k/medchat/models/detection.pt'),
            "segmentation": segmentation.ChestXRaySegmentationTool(),
            "heatmap": heatmap.HeatmapGenerationTool('/mnt/nvme_disk2/User_data/ss57076k/medchat/models/best_active_vs_latent.pt')
        }

        # For potential future use: store file paths if needed.
        self.original_file_path = None  
        self.workflow = SimpleWorkflow(self)  # Add a simple workflow for streaming responses

    def _infer_task(self, query: str) -> str:
    # If query contains keywords indicating abnormality detection, choose detection
        detection_keywords = ["detect", "abnormal", "anomaly", "lesion", "nodule"]
        classification_keywords = ["classify", "normal", "disease", "healthy"]
        if any(keyword in query.lower() for keyword in detection_keywords):
            return "detection"
        if any(word in query.lower() for word in classification_keywords):
            return "classification"
        
        # Otherwise, let the model decide
        prompt = f"User wants to analyze an X-ray. Choose the best tool: classification, detection, segmentation, heatmap. Query: {query}"
        # predicted_text = self.model.invoke([prompt]).content
        predicted_text = self.model.invoke([{"role": "user", "content": prompt}]).content
        for tool_name in self.tools:
            if tool_name in predicted_text.lower():
                return tool_name
        return "classification"  # Default to detection if uncertain

    class_labels = {
    0: "Lung Nodules",
    1: "Consolidation",
    2: "Pleural Effusion",
    3: "Opacity",
    4: "Rib Fractures",
    5: "Pneumothorax",
    6: "Cardiomegaly"
    }
    def run_tool(self, query: str, image_path: str) -> Dict[str, Any]:
        """
        Run the selected tool based on query and return results.

        Args:
            query (str): User query (e.g., "Detect TB in this X-ray").
            image_path (str): Path to X-ray image.

        Returns:
            Dict[str, Any]: Processed tool output.
        """
        selected_tool = self._infer_task(query)
        print(f"🔍 Selected tool: {selected_tool}")

        tool = self.tools[selected_tool]
        result = tool.run(image_path)
        # return {"tool_used": selected_tool, "result": result}
            # 🟢 Format Classification Output for Readability
        if selected_tool == "classification":
            predictions = result.get("predictions", {})
            formatted_result = "".join(
                [f"- {disease}: {prob:.2%}" for disease, prob in predictions.items()]
            )

            return {
                "tool_used": selected_tool,
                "result": f"🩺 **Classification Results:**{formatted_result}"
            }

        # 🟢 Format Detection Output for Readability
        # 🟢 Format Detection Output for Readability
        elif selected_tool == "detection":
            detections = result.get("detections", [])
            
            if not detections:
                return {
                    "tool_used": selected_tool,
                    "result": "⚠️ No abnormalities detected in the X-ray."
                }
            
            formatted_detections = "".join([
                f"🔹 **Condition:** `{self.class_labels.get(int(det['class']), 'Unknown')}`"
                f"   🟢 **Confidence:** `{det['confidence']:.2%}`"
                f"   📍 **Bounding Box:** `{det['bbox']}`"
                for det in detections
            ])

            return {
                "tool_used": selected_tool,
                "result": f"🔎 **Detection Results:**{formatted_detections} 📸 **Output Image:** `{result.get('output_image_path', 'N/A')}`"
            }

        return {"tool_used": selected_tool, "result": str(result)}



class SimpleWorkflow:
    """
    A simple workflow that mimics streaming responses for the MedChat agent.
    """
    def __init__(self, agent: MedChat):
        self.agent = agent
        self.memory = self.agent.memory  # Use LangChain memory

    def stream(self, input_dict: Dict[str, Any], config: Dict[str, Any]):
        messages = input_dict.get("messages", [])
        query = ""
        image_path = ""

        # Extract user query & image path from messages
        for m in messages:
            content = m.get("content")
            if isinstance(content, str):
                if content.startswith("image_path: "):
                    image_path = content.replace("image_path: ", "").strip()
                else:
                    query = content
            elif isinstance(content, list):
                for item in content:
                    if item.get("type") == "text":
                        query = item.get("text", "")

        # **🔹 Load conversation history from memory**
        chat_history = self.memory.load_memory_variables({})["chat_history"]
        print(f"📜 Loaded chat history: {chat_history}")

        # **🔹 Save the latest user message in memory**
        self.memory.save_context({"input": query}, {"output": "Processing..."})

        # **If no image, just respond with LLM**
        if not image_path or not os.path.exists(image_path):
            print(f"📨 Sending message to LLM with history: {chat_history}")
            
            response = self.agent.model.invoke(
                chat_history + str([{"role": "user", "content": query}]),stream=True
            )
            
            print(f"🔄 Received LLM response: {response.content}")

            # **Save LLM response in memory**
            self.memory.save_context({"input": query}, {"output": response.content})

            yield {"response": response.content}
            return

        # **If an image is present, run the tool**
        result = self.agent.run_tool(query, image_path)

        # **Store tool response in memory**
        self.memory.save_context({"input": query}, {"output": str(result)})

        yield {"response": str(result)}
