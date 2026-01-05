# medchat/__init__.py

#from agent_med import MedChat
import torch
from .tools import (
    ChestXRayClassificationTool,
    ChestXRayDetectionTool,
    #ChestXRaySegmentationTool,
    #ChestXRayHeatmapTool
)
torch.cuda.set_device(2)

# Package metadata
__version__ = "0.1.0"
__author__ = "Shiva"

# Export public interface
__all__ = [
    #"MedChat",
    "ChestXRayClassificationTool",
    "ChestXRayDetectionTool", 
    #"ChestXRaySegmentationTool",
    #"ChestXRayHeatmapTool"
]