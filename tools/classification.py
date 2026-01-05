import torch
import torchxrayvision as xrv
import skimage.io
import skimage.transform
import numpy as np
from pathlib import Path
from typing import Dict, Any, Type
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field
torch.cuda.set_device(2)


class ChestXRayClassificationInput(BaseModel):
    """Input schema for the Chest X-Ray Classification Tool."""
    
    image_path: str = Field(..., description="Path to the chest X-ray image file")


class ChestXRayClassificationTool(BaseTool):
    """Tool for classifying chest X-ray images into 18 pathologies using DenseNet121."""

    name: str = "chest_xray_classification"
    description: str = (
        "Classifies chest X-ray images into 18 different pathologies using a DenseNet121 model. "
        "Takes an image file path as input and returns a dictionary of disease probabilities."
    )
    # args_schema = ChestXRayClassificationInput
    args_schema: Type[BaseModel] = ChestXRayClassificationInput  # ✅ Fix: Add explicit type annotation


    model: Any = None
    device: str = "cuda:2" if torch.cuda.is_available() else "cpu"

    def __init__(self, device: str = None):
        """Initialize the classification tool with the model."""
        super().__init__()
        self.device = device or self.device

        # Load pre-trained DenseNet121 model
        self.model = xrv.models.DenseNet(weights="densenet121-res224-all")
        self.model = self.model.to(self.device)
        self.model.eval()

    def _preprocess_image(self, image_path: str) -> torch.Tensor:
        """Load and preprocess an X-ray image."""
        img = skimage.io.imread(image_path)
        
        # Convert to grayscale if needed
        if len(img.shape) > 2:
            img = img[:, :, 0]
        
        # Normalize and resize image
        img = xrv.datasets.normalize(img, 255)
        img = skimage.transform.resize(img, (224, 224), mode="reflect", anti_aliasing=True)
        
        # Convert to tensor and add batch dimension
        img = torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0)  # Shape: (1, 1, 224, 224)
        return img.to(self.device)

    def _run(self, image_path: str) -> Dict[str, Any]:
        """Run the classification on an X-ray image."""
        img = self._preprocess_image(image_path)

        with torch.no_grad():
            preds = self.model(img)  # Get raw logits
            probs = torch.sigmoid(preds).cpu().numpy().flatten()  # Convert to probabilities
        
        # Map predictions to disease names
        results = {name: float(probs[i]) for i, name in enumerate(self.model.pathologies)}
        
        return {"image_path": image_path, "predictions": results}
