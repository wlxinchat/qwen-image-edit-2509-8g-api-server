"""
FastAPI application for Qwen Image Edit API
Optimized for 8GB GPU deployment
"""
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import torch
import base64

from app.config import settings
from app.schemas import (
    ImageEditRequest,
    ImageEditResponse,
    HealthResponse,
    ModelInfo
)
from app.model import model_instance

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    logger.info("Starting Qwen Image Edit API Server...")
    logger.info(f"Model: {settings.model_name}")
    logger.info(f"Device: {settings.device}")

    # Load model on startup
    try:
        model_instance.load_model()
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        raise

    yield

    # Cleanup on shutdown
    logger.info("Shutting down...")
    model_instance.clear_cache()


# Create FastAPI app
app = FastAPI(
    title=settings.api_title,
    version=settings.api_version,
    description="API server for Qwen Image Edit model (8GB GPU optimized)",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint"""
    return {
        "message": "Qwen Image Edit API Server",
        "version": settings.api_version,
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint"""
    gpu_available = torch.cuda.is_available()
    gpu_memory = model_instance.get_gpu_memory_info()

    return HealthResponse(
        status="healthy" if model_instance.is_loaded() else "unhealthy",
        model_loaded=model_instance.is_loaded(),
        gpu_available=gpu_available,
        gpu_memory_allocated=gpu_memory.get("allocated_gb"),
        gpu_memory_reserved=gpu_memory.get("reserved_gb")
    )


@app.get("/model/info", response_model=ModelInfo, tags=["Model"])
async def model_info():
    """Get model information"""
    quantization = "GPTQ-Int4" if "GPTQ" in settings.model_name else None

    return ModelInfo(
        model_name=settings.model_name,
        device=settings.device,
        max_pixels=settings.max_pixels,
        quantization=quantization
    )


@app.post("/v1/edit", response_model=ImageEditResponse, tags=["Image Edit"])
async def edit_image_url(request: ImageEditRequest):
    """
    Edit image using URL

    Args:
        request: Image edit request with prompt and image URL

    Returns:
        ImageEditResponse with the editing result
    """
    if not model_instance.is_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        logger.info(f"Received edit request with prompt: {request.prompt[:50]}...")

        result = await model_instance.edit_image(
            prompt=request.prompt,
            image_url=request.image_url,
            max_new_tokens=request.max_new_tokens or settings.max_new_tokens,
            temperature=request.temperature or settings.temperature,
            top_p=request.top_p or settings.top_p,
        )

        return ImageEditResponse(
            success=True,
            message="Image edited successfully",
            result=result
        )

    except Exception as e:
        logger.error(f"Image editing failed: {str(e)}")
        return ImageEditResponse(
            success=False,
            message="Image editing failed",
            error=str(e)
        )


@app.post("/v1/edit/upload", response_model=ImageEditResponse, tags=["Image Edit"])
async def edit_image_upload(
    file: UploadFile = File(..., description="Image file to edit"),
    prompt: str = Form(..., description="Text instruction for editing"),
    max_new_tokens: int = Form(1024, description="Maximum tokens to generate"),
    temperature: float = Form(0.7, description="Sampling temperature"),
    top_p: float = Form(0.9, description="Top-p sampling"),
):
    """
    Edit image using file upload

    Args:
        file: Uploaded image file
        prompt: Text instruction for image editing
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        top_p: Top-p sampling parameter

    Returns:
        ImageEditResponse with the editing result
    """
    if not model_instance.is_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        logger.info(f"Received upload edit request with prompt: {prompt[:50]}...")

        # Read and encode image
        image_data = await file.read()
        image_base64 = base64.b64encode(image_data).decode('utf-8')

        result = await model_instance.edit_image(
            prompt=prompt,
            image_base64=image_base64,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )

        return ImageEditResponse(
            success=True,
            message="Image edited successfully",
            result=result
        )

    except Exception as e:
        logger.error(f"Image editing failed: {str(e)}")
        return ImageEditResponse(
            success=False,
            message="Image editing failed",
            error=str(e)
        )


@app.post("/v1/clear-cache", tags=["Utils"])
async def clear_cache():
    """Clear GPU cache"""
    try:
        model_instance.clear_cache()
        return {"message": "Cache cleared successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
        workers=settings.max_workers
    )
