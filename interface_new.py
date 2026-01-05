import gradio as gr
import time
import shutil
import os
from pathlib import Path
from typing import List, Tuple
from datetime import datetime
import json

class ChatInterface:
    """Handles Gradio chat UI, message processing, and file uploads."""

    def __init__(self, agent):
        self.agent = agent
        self.upload_dir = Path("temp")
        self.upload_dir.mkdir(exist_ok=True)
        self.current_thread_id = None
        self.original_file_path = None
        self.display_file_path = None

    def handle_upload(self, file_path: str) -> str:
        """Handle new file upload and set appropriate paths."""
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
        """Add a new user message to chat history."""
        image_path = self.original_file_path or display_image
        if image_path:
            history.append([f"🖼️ Uploaded Image:", image_path])
        if message:
            history.append([message, ""])
        return history, gr.Textbox(value=message, interactive=False)

    def process_message(self, message: str, display_image: str, chat_history: List[List[str]]) -> Tuple[List[List[str]], Optional[str], str]:
        """Process user input and generate AI response."""
        chat_history.append([message, "Processing..."])

        result = self.agent.run(message)
        output_image = result.get("output_image")  # ✅ Get image path from detection tool

        if output_image:
            chat_history.append([f"✅ Detection Result:", output_image])  # ✅ Add detected image
        else:
            chat_history.append([f"✅ AI Response:", result.get("response", "No output")])

        return chat_history, output_image, ""

def create_demo(agent):
    """Create a Gradio UI for MedChat."""
    interface = ChatInterface(agent)

    with gr.Blocks() as demo:
        with gr.Row():
            with gr.Column(scale=3):
                gr.Markdown("# 🏥 MedChat - AI for Chest X-ray Analysis")
                chatbot = gr.Chatbot([], height=800, container=True, label="MedChat AI")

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
        bot_msg = chat_msg.then(interface.process_message, inputs=[txt, image_display, chatbot], outputs=[chatbot, image_display, txt])
        bot_msg.then(lambda: gr.Textbox(interactive=True), None, [txt])
        
        upload_button.upload(handle_file_upload, inputs=upload_button, outputs=image_display)
        clear_btn.click(clear_chat, outputs=[chatbot, image_display])
        new_thread_btn.click(new_thread, outputs=[chatbot, image_display])

    return demo
