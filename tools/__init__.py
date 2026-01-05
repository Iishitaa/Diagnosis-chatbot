from .classification import ChestXRayClassificationTool
from .detection import ChestXRayDetectionTool
from .segmentation import ChestXRaySegmentationTool
from .heatmap import HeatmapGenerationTool
import torch
torch.cuda.set_device(2)

# Register all tools in a dictionary for easy access
all_tools = {
    "ClassificationTool": lambda: ChestXRayClassificationTool(),
    "DetectionTool": lambda: ChestXRayDetectionTool(),
    "SegmentationTool": lambda: ChestXRaySegmentationTool(),
    "HeatmapGenerationTool": lambda: HeatmapGenerationTool(model_path="/mnt/nvme_disk2/User_data/ss57076k/medchat/yolo11n.pt"),
    "utils": lambda: None,
}

__all__ = ["ClassificationTool", "DetectionTool", "SegmentationTool", "HeatmapGenerationTool", "all_tools"]
