from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "CrackAndTrack"
    database_url: str = "sqlite:///./crackandtrack.db"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    model_path: str = ""
    model_name: str = "YOLO26s"
    yolov8n_model_path: str = ""
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.7
    duplicate_distance_meters: float = 75
    duplicate_time_hours: int = 168
    max_upload_mb: int = 50
    jwt_secret: str = "change-this-in-production"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
