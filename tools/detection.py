import os
from ultralytics import RTDETR
from pathlib import Path
from typing import Dict, Any, List, Type
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field
import torch
torch.cuda.set_device(2)


class ChestXRayDetectionInput(BaseModel):
    """Input schema for the Chest X-Ray Detection Tool."""

    image_path: str = Field(..., description="Path to the chest X-ray image file")


class ChestXRayDetectionTool(BaseTool):
    """Tool for detecting abnormalities in chest X-ray images using RT-DETR."""

    name: str = "chest_xray_detection"
    description: str = (
        "Detects abnormalities in chest X-ray images using the RT-DETR model. "
        "Takes an image file path as input and returns detected objects with bounding boxes."
        '''class_labels = {
    0: "Lung Nodules",
    1: "Consolidation",
    2: "Pleural Effusion",
    3: "Opacity",
    4: "Rib Fractures",
    5: "Pneumothorax",
    6: "Cardiomegaly"
    }'''
    )
    # args_schema = ChestXRayDetectionInput
    args_schema: Type[BaseModel] = ChestXRayDetectionInput  # Add type annotation here

    model: Any = None
    output_dir: Path = Path("rtdetr_output")

    def __init__(self, model_path: str, output_dir: str = None):
        """Initialize the detection tool with the model."""
        super().__init__()

        self.output_dir = Path(output_dir) if output_dir else self.output_dir
        self.output_dir.mkdir(exist_ok=True)

        # Load the trained RT-DETR model
        self.model = RTDETR(model_path)
        self.model = self.model.cuda(2)  # Use GPU for inference

    def _run(self, image_path: str) -> Dict[str, Any]:
        """Run detection on an X-ray image."""
        image_path = Path(image_path)

        # Extract image name for organized storage
        image_name = image_path.stem
        image_output_dir = self.output_dir / image_name
        image_output_dir.mkdir(exist_ok=True)

        # Run inference
        results = self.model(str(image_path), augment=True)

        detection_data: List[Dict[str, Any]] = []
        output_image_paths = []  # Store generated images
        for i, result in enumerate(results):
            output_image_path = image_output_dir / f"detection_{i}.png"
            output_image_paths.append(str(output_image_path))
            output_txt_path = image_output_dir / f"detection_{i}.txt"

            # Save annotated detection image
            result.save(filename=str(output_image_path))

            # Save detection details
            with open(output_txt_path, "w") as f:
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()  # Bounding box coordinates
                    conf = box.conf[0].item()  # Confidence score
                    cls = box.cls[0].item()  # Class label
                    detection_data.append(
                        {"class": cls, "confidence": conf, "bbox": (x1, y1, x2, y2)}
                    )
                    f.write(f"Class: {cls}, Confidence: {conf:.2f}, BBox: ({x1}, {y1}, {x2}, {y2})\n")

        return {
            "image_path": str(image_path),
            "output_image_path": str(output_image_path),
            "detections": detection_data,
        }
