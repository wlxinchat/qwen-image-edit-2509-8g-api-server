"""
Model loading and inference for Qwen Image Edit
Optimized for 8GB GPU deployment
"""
import logging
from typing import Optional, Dict, Any
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from PIL import Image
import io
import base64
import httpx

from app.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QwenImageEditModel:
    """Qwen Image Edit Model wrapper for 8GB GPU"""

    def __init__(self):
        self.model = None
        self.processor = None
        self.device = settings.device
        self._model_loaded = False

    def load_model(self):
        """Load the Qwen model with optimizations for 8GB GPU"""
        try:
            logger.info(f"Loading model: {settings.model_name}")
            logger.info(f"Device: {self.device}")
            logger.info(f"Cache directory: {settings.model_cache_dir}")

            # Load model with quantization for 8GB GPU
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                settings.model_name,
                torch_dtype="auto",
                device_map="auto",
                cache_dir=settings.model_cache_dir,
                trust_remote_code=settings.trust_remote_code,
            )

            # Load processor
            self.processor = AutoProcessor.from_pretrained(
                settings.model_name,
                cache_dir=settings.model_cache_dir,
                trust_remote_code=settings.trust_remote_code,
            )

            self._model_loaded = True
            logger.info("Model loaded successfully")

            # Log GPU memory usage
            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated() / 1024**3
                reserved = torch.cuda.memory_reserved() / 1024**3
                logger.info(f"GPU Memory - Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB")

        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise

    def is_loaded(self) -> bool:
        """Check if model is loaded"""
        return self._model_loaded

    async def download_image(self, image_url: str) -> Image.Image:
        """Download image from URL"""
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.get(image_url)
                response.raise_for_status()
                image = Image.open(io.BytesIO(response.content))
                return image
        except Exception as e:
            logger.error(f"Failed to download image from {image_url}: {str(e)}")
            raise

    def process_image_base64(self, base64_str: str) -> Image.Image:
        """Process base64 encoded image"""
        try:
            image_data = base64.b64decode(base64_str)
            image = Image.open(io.BytesIO(image_data))
            return image
        except Exception as e:
            logger.error(f"Failed to process base64 image: {str(e)}")
            raise

    async def edit_image(
        self,
        prompt: str,
        image_url: Optional[str] = None,
        image_base64: Optional[str] = None,
        max_new_tokens: int = 1024,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        """
        Edit image based on text prompt

        Args:
            prompt: Text instruction for image editing
            image_url: URL of the image (optional)
            image_base64: Base64 encoded image (optional)
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling parameter

        Returns:
            Generated text response
        """
        if not self._model_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        try:
            # Prepare messages
            messages = [
                {
                    "role": "user",
                    "content": []
                }
            ]

            # Add image if provided
            if image_url:
                logger.info(f"Processing image from URL: {image_url}")
                messages[0]["content"].append({
                    "type": "image",
                    "image": image_url,
                })
            elif image_base64:
                logger.info("Processing base64 image")
                # For base64, we need to save temporarily or use data URI
                messages[0]["content"].append({
                    "type": "image",
                    "image": f"data:image/jpeg;base64,{image_base64}",
                })

            # Add text prompt
            messages[0]["content"].append({
                "type": "text",
                "text": prompt,
            })

            # Process inputs
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

            image_inputs, video_inputs = process_vision_info(messages)

            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )

            # Move to device
            inputs = inputs.to(self.device)

            # Generate
            logger.info("Generating response...")
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                )

            # Trim and decode
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]

            output_text = self.processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            )

            result = output_text[0] if output_text else ""
            logger.info(f"Generation completed. Output length: {len(result)}")

            return result

        except Exception as e:
            logger.error(f"Image editing failed: {str(e)}")
            raise

    def get_gpu_memory_info(self) -> Dict[str, float]:
        """Get GPU memory information"""
        if torch.cuda.is_available():
            return {
                "allocated_gb": torch.cuda.memory_allocated() / 1024**3,
                "reserved_gb": torch.cuda.memory_reserved() / 1024**3,
                "total_gb": torch.cuda.get_device_properties(0).total_memory / 1024**3,
            }
        return {}

    def clear_cache(self):
        """Clear CUDA cache"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.info("CUDA cache cleared")


# Global model instance
model_instance = QwenImageEditModel()
