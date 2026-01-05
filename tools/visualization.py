from typing import Dict, Optional, Type
from pathlib import Path
from pydantic import BaseModel, Field
from langchain.tools import BaseTool
from PIL import Image

class ImageDisplayInput(BaseModel):
    """Input schema for the Image Display Tool."""
    output_image_path: Optional[str] = Field(None, description="Path to the processed output image.")
    original_image_path: str = Field(..., description="Path to the original image (used if no processed image is available).")

class ImageDisplayTool(BaseTool):
    """Tool to select and return the best image to display in Gradio."""
    
    name: str = "image_display"
    description: str = "Displays the processed output image if available; otherwise, falls back to the original image."
    args_schema: Type[BaseModel] = ImageDisplayInput

    def _run(self, output_image_path: Optional[str] = None, original_image_path: str = "") -> Dict[str, str]:
        """Returns the path of the best image to display."""
        selected_image = output_image_path if output_image_path and Path(output_image_path).is_file() else original_image_path

        if not Path(selected_image).is_file():
            return {"error": f"Image file not found: {selected_image}"}

        return {"image_path": selected_image}

    async def _arun(self, output_image_path: Optional[str] = None, original_image_path: str = "") -> Dict[str, str]:
        """Async version of _run."""
        return self._run(output_image_path, original_image_path)
