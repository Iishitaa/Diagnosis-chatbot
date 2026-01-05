import gradio as gr
import time
import shutil
import base64
import torch
import os
from pathlib import Path
from typing import AsyncGenerator, List, Optional, Tuple
from datetime import datetime
import json

torch.cuda.set_device(2)
class ChatInterface:
    """
    A chat interface for interacting with MedChat AI through Gradio.

    Handles:
    - File uploads
    - Message processing
    - Chat history
    - Tool execution
    """

    def __init__(self, agent):
        self.agent = agent
        #self.tools_dict = tools_dict
        
        # Create user-specific directories
        self.base_dir = Path.home() / 'medchat'
        self.upload_dir = self.base_dir / 'uploads'
        self.temp_dir = self.base_dir / 'temp'
        self.history_dir = self.base_dir / 'history'
        self.history_dir.mkdir(exist_ok=True)
        self.current_session = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.history_file = self.history_dir / f"chat_{self.current_session}.json"
        
        # Create directories with proper permissions
        for directory in [self.base_dir, self.upload_dir, self.temp_dir]:
            directory.mkdir(exist_ok=True, parents=True)
            directory.chmod(0o700)  # User read/write/execute only
        
        # Set Gradio environment variables
        os.environ["GRADIO_TEMP_DIR"] = str(self.temp_dir)
        os.environ["GRADIO_CACHE_DIR"] = str(self.base_dir / 'cache')
        
        self.current_thread_id = None
        self.original_file_path = None
        self.display_file_path = None
    
    def save_history(self, history: List[List[str]]):
        """Save chat history to JSON file."""
        history_data = {
            "session_id": self.current_session,
            "timestamp": datetime.now().isoformat(),
            "messages": history
        }
        with open(self.history_file, 'w', encoding='utf-8') as f:
            json.dump(history_data, f, ensure_ascii=False, indent=2)

    def load_history(self) -> List[List[str]]:
        """Load chat history from file."""
        if self.history_file.exists():
            with open(self.history_file, encoding='utf-8') as f:
                data = json.load(f)
                return data["messages"]
        return []

    def handle_upload(self, file_path: str) -> str:
        """
        Handles file uploads and stores them for processing.

        Args:
            file_path (str): Path to the uploaded file.

        Returns:
            str: Display path for UI.
        """
        if not file_path:
            return None

        source = Path(file_path)
        timestamp = int(time.time())

        saved_path = self.upload_dir / f"upload_{timestamp}{source.suffix}"
        shutil.copy2(file_path, saved_path)
        self.original_file_path = str(saved_path)

        self.display_file_path = str(saved_path)  # Use the same for now
        return self.display_file_path


    def add_message(self, message: str, display_image: str, history: List[List[str]]) -> Tuple[List[List[str]], gr.Textbox]:
        """
        Adds a new user message to chat history in the format [user_message, bot_response].
        """
        image_path = self.original_file_path or display_image
        if image_path:
            # Represent the image upload as a message (or simply indicate that an image was provided)
            history.append([f"Image: {image_path}", ""])
        if message:
            history.append([message, ""])
        return history, gr.Textbox(value=message, interactive=False)


  


   
    async def process_message(
        self, message: str, display_image: Optional[str], chat_history: List[List[str]]
    ) -> AsyncGenerator[Tuple[List[List[str]], Optional[str], str], None]:
        """Process message with streaming response."""
        
        print(f"📨 Received user message: {message}")  # Debugging print
        chat_history = chat_history or []
        
        if not self.current_thread_id:
            self.current_thread_id = str(time.time())

        # messages = self._prepare_messages(message, display_image)
        messages, _ = self._prepare_messages(message, display_image)
        current_response = []
        tool_image_path = None  # To store tool-generated image paths

        try:
            # Add user message
            chat_history.append([message, ""])
            # yield chat_history, self.display_file_path, ""
            yield chat_history, self.display_file_path, ""

            # Debugging: Check what is being sent to the model
            print(f"📨 Sending message to LLM: {messages}")

            # Stream response token by token
            for event in self.agent.workflow.stream(
                {"messages": messages},
                {"configurable": {"thread_id": self.current_thread_id}}
            ):
                print(f"🔄 Streaming event: {event}")  # Debugging print
                
                if "token" in event:
                    current_response.append(event["token"])
                    chat_history[-1][1] = "".join(current_response)
                    print("hi hello")
                    # yield chat_history, self.display_file_path, ""
                    yield chat_history, tool_image_path if tool_image_path else self.display_file_path, ""

                elif "response" in event:  # Ensure full response is processed
                    chat_history[-1][1] = event["response"]
                    # yield chat_history, self.display_file_path, ""
                    print("hi helloo")
                    yield chat_history, tool_image_path if tool_image_path else self.display_file_path, ""

                elif "tool_result" in event:
                    self._handle_tool_result(event["tool_result"], chat_history)
                    print("hi hellooo")
                    # yield chat_history, self.display_file_path if self.display_file_path else None, ""
                    #tool_image_path = self.display_file_path if self.display_file_path else None
                    if tool_image_path:
                        self.display_file_path = tool_image_path
                    yield chat_history, tool_image_path, ""

            # Save history after complete response
            self.save_history(chat_history)

        except Exception as e:
            print(f"❌ Error processing message: {str(e)}")  # Debugging print
            chat_history.append(["Error", f"❌ {str(e)}"])
            self.save_history(chat_history)
            yield chat_history, self.display_file_path, ""




    def _handle_tool_result(self, tool_result: dict, chat_history: List[List[str]]) -> None:
        """Handle tool execution results."""
        tool_name = tool_result["tool"]
        tool_output = tool_result["result"]

        if tool_output:
            chat_history.append([f"🛠️ Tool: {tool_name}", str(tool_output)])

        tool_image_path = tool_output.get("output_image_path",None)
        if tool_image_path:
            self.display_file_path = tool_image_path  # ✅ Store the processed image path
            chat_history.append([f"🖼️ Image from {tool_name}", tool_image_path])

        return tool_image_path    


    def _prepare_messages(self, message: str, display_image: Optional[str]) -> List[dict]:
        """Prepare messages for the agent including images if present."""
        messages = []
        image_path = self.display_file_path or self.original_file_path or display_image

        if image_path:
            messages.append({"role": "user", "content": f"image_path: {image_path}"})
            with open(image_path, "rb") as img_file:
                img_base64 = base64.b64encode(img_file.read()).decode("utf-8")
                img_base64_str = f"data:image/jpeg;base64,{img_base64}"  # Save for return
            messages.append({
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"}}]
            })

            # ✅ Attach image as a multimodal message
            messages.append({
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": img_base64_str}}],
            })

        if message:
            messages.append({"role": "user", "content": [{"type": "text", "text": message}]})

        return messages, display_image

   

        # if "image_path" in tool_output:
        #     self.display_file_path = tool_output["image_path"]
        #     chat_history.append([f"🖼️ Image from {tool_name}", self.display_file_path,])
        # return self.display_file_path
    
my_theme = gr.Theme.from_hub("d8ahazard/material_design_rd")
def create_demo(agent):
    """
    Creates the Gradio interface for MedChat.

    Args:
        agent: The MedChat AI agent.

    Returns:
        gr.Blocks: Gradio UI.
    """
    interface = ChatInterface(agent)
    
    with gr.Blocks(theme=my_theme) as demo:
        with gr.Row():
            with gr.Column(scale=3):
                gr.Markdown("# 🏥 MedChat(मेडचैट) - एक्स-रे विश्लेषण के लिए एआई सहायक")
                chatbot = gr.Chatbot([], height=800, container=True, label="MedChat AI by Shiva and Divam")
                # gr.ChatInterface(save_history: True, type="messages", chatbot=chatbot)

                with gr.Row():
                    txt = gr.Textbox(show_label=False, placeholder="Ask about the X-ray...")

            with gr.Column(scale=3):
                image_display = gr.Image(label="Uploaded X-ray", type="filepath", height=700, container=True)
            


                with gr.Row():
                    upload_button = gr.UploadButton("📎 Upload X-Ray", file_types=["image"])

                with gr.Row():
                    clear_btn = gr.Button("Clear Chat")
                    new_thread_btn = gr.Button("New Thread")

        def clear_chat():
            interface.original_file_path = None
            interface.display_file_path = None
            return [], None

        def new_thread():
            interface.current_thread_id = str(time.time())
            return [], interface.display_file_path

        def handle_file_upload(file):
            return interface.handle_upload(file.name)



        chat_msg = txt.submit(interface.add_message, inputs=[txt, image_display, chatbot], outputs=[chatbot, txt])

        bot_msg = chat_msg.then(
            interface.process_message,
            inputs=[txt, image_display, chatbot],
            outputs=[chatbot, txt],
        )

        bot_msg.then(lambda: gr.Textbox(interactive=True), None, [txt])

        # 🟢 Always show the processed image in chat response
        bot_msg.then(
            lambda chat_history, img_path: 
                (chat_history + [[f"🖼️ Processed Image:", img_path]], img_path) if img_path 
                else (chat_history, None),
            inputs=[chatbot, image_display], 
            outputs=[chatbot, image_display]  # ✅ Ensure both chatbot and image updates
        )

        upload_button.upload(handle_file_upload, inputs=upload_button, outputs=image_display)

        clear_btn.click(clear_chat, outputs=[chatbot, image_display])
        new_thread_btn.click(new_thread, outputs=[chatbot, image_display])


        


    return demo
