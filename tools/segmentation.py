import os
import torch
import torchvision.transforms as transforms
import torchxrayvision as xrv
import skimage.io
import skimage.transform
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Any, List, Optional,Type
from pydantic import BaseModel, Field
from langchain_core.tools import BaseTool


class ChestXRaySegmentationInput(BaseModel):
    """Input schema for the Chest X-Ray Segmentation Tool."""

    image_path: str = Field(..., description="Path to the chest X-ray image file")


class ChestXRaySegmentationTool(BaseTool):
    """Tool for segmenting anatomical structures like lungs, heart, diaphram, spine, clevical etc. in chest X-ray images using PSPNet."""

    name: str = "chest_xray_segmentation"
    description: str = (
        "Segments anatomical structures like lungs, heart, diaphram, spine, clevical etc. in chest X-ray images using PSPNet. "
        "Returns masks for different regions like lungs, heart, and diaphragm."
    )
    args_schema: Type[BaseModel] = ChestXRaySegmentationInput

    model: Any = None
    device: str = "cuda"
    output_dir: Path = Path("pspnet_output")

    def __init__(self, device: str = "cuda", output_dir: str = None):
        """Initialize the segmentation tool with the PSPNet model."""
        super().__init__()

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.output_dir = Path(output_dir) if output_dir else self.output_dir
        self.output_dir.mkdir(exist_ok=True)

        # Load the PSPNet model from torchxrayvision
        self.model = xrv.baseline_models.chestx_det.PSPNet().to(self.device)
        self.model.eval()

        # Image transformations
        # self.transform = transforms.Compose(
        #     [xrv.datasets.XRayCenterCrop(), xrv.datasets.XRayResizer(512)]
        # )

#         # Define segmentation labels
#         self.organ_map = {i: name for i, name in enumerate(self.model.targets)}



    def _run(self, image_path: str) -> Dict[str, Any]:
        """Run segmentation on a chest X-ray image."""
        image_path = Path(image_path)

        # Load and process image
        original_img = skimage.io.imread(str(image_path))
        original_img = xrv.datasets.normalize(original_img, 255)  # Normalize to [-1024, 1024]

        # Handle grayscale or color images
        if original_img.ndim == 2:  # Grayscale
            img = original_img[None, ...]  # Add channel dimension
        else:  # Color
            img = original_img.mean(2)[None, ...]  # Convert to grayscale

        self.transform = transforms.Compose(
            [xrv.datasets.XRayCenterCrop(), xrv.datasets.XRayResizer(512)]
        )
        img = self.transform(img)
        img = torch.from_numpy(img).to(self.device).unsqueeze(0)  # Convert to tensor

        # Run segmentation model
        with torch.no_grad():
            pred_masks = self.model(img)  # Segmentation mask predictions
        pred_masks = torch.sigmoid(pred_masks)  # Apply sigmoid for probability maps
        pred_masks = (pred_masks > 0.5).float()  # Binarize masks

        # Extract segmentation output directory
        image_name = image_path.stem
        image_output_dir = self.output_dir / image_name
        image_output_dir.mkdir(exist_ok=True)

        segmentation_results = []

        plt.figure(figsize=(26, 5))
        plt.subplot(1, len(self.organ_map) + 1, 1)
        plt.imshow(original_img, cmap='gray')
        plt.title("Original X-ray")

        for idx, organ_name in self.organ_map.items():
            mask = pred_masks[0, idx].cpu().numpy()

            # Resize mask back to original image size
            mask = skimage.transform.resize(
                mask, original_img.shape, order=0, preserve_range=True, anti_aliasing=False
            )

            # Save segmentation mask
            mask_output_path = image_output_dir / f"{organ_name}_mask.png"
            skimage.io.imsave(str(mask_output_path), (mask * 255).astype(np.uint8))

            # Compute bounding box
            rows, cols = np.where(mask > 0.5)
            if len(rows) > 0:
                bbox = [int(min(rows)), int(min(cols)), int(max(rows)), int(max(cols))]
                confidence = float(np.mean(mask))
                segmentation_results.append(
                    {"organ": organ_name, "confidence": confidence, "bbox": bbox, "mask_path": str(mask_output_path)}
                )

                # Display the mask
                plt.subplot(1, len(self.organ_map) + 1, idx + 2)
                plt.imshow(mask, cmap='jet', alpha=0.6)
                plt.title(organ_name)
                plt.axis("off")

        # Save and display combined visualization
        vis_output_path = image_output_dir / "segmentation_overview.png"
        plt.tight_layout()
        plt.savefig(vis_output_path, bbox_inches="tight", dpi=300)
        plt.close()

        return {
            "image_path": str(image_path),
            "segmentation_overview": str(vis_output_path),
            "segmentation_results": segmentation_results
        }
