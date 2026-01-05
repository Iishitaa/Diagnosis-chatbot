import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from PIL import Image
from torchvision import transforms
from easy_explain import YOLOv8LRP
from ultralytics import YOLO
from pathlib import Path
from typing import Dict, Any, Type
from pydantic import BaseModel, Field
from langchain_core.tools import BaseTool


class HeatmapGenerationInput(BaseModel):
    """Input schema for generating heatmaps on X-ray images."""

    image_path: str = Field(..., description="Path to the chest X-ray image file")


class HeatmapGenerationTool(BaseTool):
    """Tool for generating LRP heatmaps for explainability using YOLOv8."""

    name: str = "heatmap_generation"
    description: str = (
        "Generates Layer-wise Relevance Propagation (LRP) heatmaps using YOLOv8. "
        "Highlights important regions in chest X-rays based on model predictions."
    )
    args_schema: Type[BaseModel] = HeatmapGenerationInput

    model: Any = None
    device: str = "cuda"
    output_dir: Path = Path("heatmap_output")

    def __init__(self, model_path: str, device: str = "cuda", output_dir: str = None):
        """Initialize the heatmap generation tool with the YOLOv8 model."""
        super().__init__()

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.output_dir = Path(output_dir) if output_dir else self.output_dir
        self.output_dir.mkdir(exist_ok=True)

        # Load YOLOv8 model
        self.model = YOLO(model_path).to(self.device)
        # self.lrp = YOLOv8LRP(self.model, device=self.device)

        # Define image transformation
        # self.transform = transforms.Compose([
        #     transforms.Resize((640, 640)),
        #     transforms.ToTensor(),
        # ])

    def _run(self, image_path: str) -> Dict[str, Any]:
        """Generate and save a heatmap for a given X-ray image."""
        image_path = Path(image_path)
        image = Image.open(str(image_path)).convert("RGB")
        self.transform = transforms.Compose([
            transforms.Resize((640, 640)),
            transforms.ToTensor(),
        ])
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        self.lrp = YOLOv8LRP(self.model, device=self.device)
        # Generate LRP heatmap
        with torch.no_grad():
            explanation = self.lrp.explain(image_tensor.squeeze(0))

        # Normalize the heatmap
        heatmap = explanation.cpu().detach().numpy().squeeze()
        normalized_heatmap = (heatmap - np.min(heatmap)) / (np.max(heatmap) - np.min(heatmap))

        # Smooth the heatmap
        smoothed_heatmap = gaussian_filter(normalized_heatmap, sigma=5)

        # Save the heatmap output
        image_name = image_path.stem
        image_output_dir = self.output_dir / image_name
        image_output_dir.mkdir(exist_ok=True)

        heatmap_path = image_output_dir / "heatmap.png"
        overlay_path = image_output_dir / "heatmap_overlay.png"

        # Save the raw heatmap
        plt.figure(figsize=(8, 8))
        plt.imshow(smoothed_heatmap, cmap="jet", interpolation="gaussian")
        plt.colorbar(label="Relevance Intensity")
        plt.title("LRP Heatmap on X-ray")
        plt.axis("off")
        plt.savefig(heatmap_path, bbox_inches="tight", dpi=300)
        plt.close()

        # Overlay heatmap on the original image
        plt.figure(figsize=(8, 8))
        original_image = np.array(image.resize((640, 640)))
        plt.imshow(original_image, alpha=0.75)
        plt.imshow(smoothed_heatmap, cmap="jet", alpha=0.5, interpolation="gaussian")
        plt.colorbar(label="Relevance Intensity")
        plt.title("Heatmap Overlay on X-ray")
        plt.axis("off")
        plt.savefig(overlay_path, bbox_inches="tight", dpi=300)
        plt.close()

        return {
            "image_path": str(image_path),
            "heatmap_path": str(heatmap_path),
            "overlay_path": str(overlay_path),
        }
