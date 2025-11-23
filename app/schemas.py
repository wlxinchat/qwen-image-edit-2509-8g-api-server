"""
Data schemas for API requests and responses
"""
from typing import Optional, List
from pydantic import BaseModel, Field


class ImageEditRequest(BaseModel):
    """Request model for image editing"""
    prompt: str = Field(..., description="Text instruction for image editing")
    image_url: Optional[str] = Field(None, description="URL of the image to edit")
    max_new_tokens: Optional[int] = Field(1024, description="Maximum tokens to generate")
    temperature: Optional[float] = Field(0.7, ge=0.0, le=2.0, description="Sampling temperature")
    top_p: Optional[float] = Field(0.9, ge=0.0, le=1.0, description="Top-p sampling parameter")

    class Config:
        json_schema_extra = {
            "example": {
                "prompt": "Please edit this image to make it brighter",
                "image_url": "https://example.com/image.jpg",
                "max_new_tokens": 1024,
                "temperature": 0.7,
                "top_p": 0.9
            }
        }


class ImageEditResponse(BaseModel):
    """Response model for image editing"""
    success: bool
    message: str
    result: Optional[str] = None
    error: Optional[str] = None

    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "message": "Image edited successfully",
                "result": "The image has been enhanced with increased brightness and improved contrast."
            }
        }


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    model_loaded: bool
    gpu_available: bool
    gpu_memory_allocated: Optional[float] = None
    gpu_memory_reserved: Optional[float] = None


class ModelInfo(BaseModel):
    """Model information"""
    model_name: str
    device: str
    max_pixels: int
    quantization: Optional[str] = None
