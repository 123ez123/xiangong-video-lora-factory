from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import SecretStr


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Video LoRA Factory"
    data_root: Path = Path("./data/jobs")
    max_upload_mb: int = 8192

    trainer_backend: str = "dryrun"
    diffsynth_root: Path = Path("/workspace/DiffSynth-Studio")
    base_model_id: str = "Qwen/Qwen-Image-2512"
    diffsynth_commit: str = "50e5efbc8c4170b72878e826ddc735f926408c2d"
    training_timeout_seconds: int = 1800
    dataset_num_workers: int = 0

    lora_rank: int = 32
    learning_rate: float = 1e-4
    num_epochs: int = 5
    dataset_repeat: int = 20
    max_pixels: int = 1_048_576
    crop_width: int = 1024
    crop_height: int = 1024
    crop_review_required: bool = True
    caption_backend: str = "template"
    caption_model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    caption_model_revision: str = "bfb8829e3c6c0ebad5da954181947bb9df50b0e0"
    caption_min_pixels: int = 200_704
    caption_max_pixels: int = 1_003_520
    # DeepSeek reasoning tokens and visible caption share this completion budget.
    caption_max_new_tokens: int = 2048
    caption_deepseek_model_id: str = "deepseek-flash"
    caption_deepseek_cache_revision: str = "v4.1-flash-2026-09-10"
    caption_image_detail: str = "original"
    caption_api_timeout_seconds: int = 120
    caption_review_required: bool = True
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_api_key: SecretStr = SecretStr("")

    scene_threshold: float = 2.8
    max_style_frames: int = 120
    max_character_frames: int = 80
    blur_threshold: float = 75.0
    subtitle_risk_threshold: float = 0.42
    subtitle_detector_backend: str = "heuristic"
    subtitle_detector_device: str = "cpu"
    subtitle_repair_backend: str = "none"
    auto_approve_character: bool = False

    cloud_provider: str = "none"
    xiangong_api_url: str = "https://api.xiangongyun.com"
    xiangong_api_token: SecretStr = SecretStr("")
    xiangong_instance_id: str = ""
    xiangong_ssh_key_path: Path = Path("")
    xiangong_project_root: str = "/root/xiangong_video_lora_v1"
    cloud_ready_timeout_seconds: int = 900
    cloud_auto_release_gpu: bool = True
    min_cloud_train_images: int = 10


settings = Settings()
settings.data_root.mkdir(parents=True, exist_ok=True)
