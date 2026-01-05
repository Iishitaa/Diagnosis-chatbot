import warnings
import gradio as gr
from agent_med import MedChat
from interface import create_demo
import os
from huggingface_hub import login
warnings.filterwarnings("ignore")
import torch

torch.cuda.set_device(2)

def main():
    """
    Main entry point for MedChat application.
    Initializes the MedChat agent and starts the Gradio interface.
    """
    print("🚀 Starting MedChat...")

    # Login to Hugging Face Hub
    # Login to Hugging Face
    token = os.getenv("HUGGINGFACE_TOKEN")
    if token:
        login(token)

    # Initialize MedChat agent
    agent = MedChat(model_name="llama3.3:70b-instruct-q6_K", device="cuda:2")

    # Launch Gradio interface
    demo = create_demo(agent)
    demo.launch(server_name="0.0.0.0", server_port=8589, share=True)


if __name__ == "__main__":
    main()
