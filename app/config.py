"""
Configuration management for the API server
"""
import os
from typing import Optional
from pydantic_settings import BaseSettings
import yaml


class Settings(BaseSettings):
    """Application settings"""

    # API Settings
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_title: str = "Qwen Image Edit API"
    api_version: str = "1.0.0"

    # Model Settings
    model_name: str = "Qwen/Qwen2-VL-7B-Instruct-GPTQ-Int4"
    model_cache_dir: Optional[str] = "./models"
    device: str = "cuda"
    max_pixels: int = 1024 * 28 * 28  # Max image resolution

    # Performance Settings
    max_workers: int = 1  # For 8GB GPU, use single worker
    torch_dtype: str = "auto"
    trust_remote_code: bool = True

    # Generation Settings
    max_new_tokens: int = 1024
    temperature: float = 0.7
    top_p: float = 0.9

    class Config:
        env_file = ".env"
        case_sensitive = False


def load_config(config_path: str = "config.yaml") -> Settings:
    """Load configuration from YAML file and environment variables"""
    settings = Settings()

    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            config_data = yaml.safe_load(f)
            if config_data:
                for key, value in config_data.items():
                    if hasattr(settings, key):
                        setattr(settings, key, value)

    return settings


# Global settings instance
settings = load_config()
