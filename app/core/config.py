from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: str = "dev"
    app_name: str = "example-backend"
    cors_origins: str = "http://localhost:3000,http://localhost:5173"

    # Grading
    default_grading_system: str = "default_scale"

    database_url: str = "postgresql+psycopg://postgres:postgres@db:5432/exampleapp"

    # Auth / JWT
    jwt_secret: str = "dev-secret-change-me"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60 * 24  # 24h

    # Auth cookies (browser sessions)
    auth_cookie_name: str = "exampleapp_session"
    auth_cookie_secure: bool = False  # True in production (HTTPS)
    auth_cookie_samesite: str = "lax"  # lax|strict|none
    auth_cookie_domain: str = ""  # optional
    auth_return_token_in_body: bool = False  # keep True only if you really need it

    file_storage_provider: str = "local"  # local|azure|azure_blob
    local_file_storage_root: str = "./.local_storage"
    azure_storage_connection_string: str = ""
    # Optional alternative to connection string (useful with SAS tokens)
    azure_storage_account_url: str = ""
    azure_storage_sas_token: str = ""
    azure_storage_container: str = "exampleapp"

    ai_provider: str = "mock"  # mock|azure_openai
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""

    # Back-compat: historically this held the **deployment** name (for the classic
    # /openai/deployments/<deployment>/... endpoints). When using the newer
    azure_openai_deployment: str = ""
    azure_openai_model: str = ""

    # How to route requests:
    # - deployments: /openai/deployments (supported)
    # - auto: alias for deployments (backward compatible)
    azure_openai_mode: str = "deployments"

    # Extra verbose logging for Azure OpenAI requests
    azure_openai_debug: bool = False

    # Azure OpenAI request/response debug logging controls.
    # NOTE: These are read from the project's .env file (pydantic-settings).
    # They do NOT automatically populate os.environ, so provider code must
    # consult Settings when needed.
    azure_openai_log_truncate: bool = True
    azure_openai_log_max_chars: int = 3000
    azure_openai_log_include_system: bool = False
    azure_openai_log_include_user: bool = False

    # HTTP request/response logging (for frontend integration debugging)
    http_log_enabled: bool = False
    http_log_json_only: bool = True
    http_log_pretty: bool = False
    http_log_truncate: bool = True
    http_log_max_chars: int = 3000
    http_log_exclude_paths: str = "/docs,/redoc,/openapi.json"


    # Reasoning models (e.g., GPT-5) can spend a lot of the completion budget on internal reasoning.
    # Keep effort low/minimal so we still get a full JSON result.
    azure_openai_reasoning_effort: str = "minimal"  # minimal|low|medium|high

    # Token budget for the JSON output. Increase if the model truncates the response.
    # Optional. If unset, we don't send any max_tokens/max_completion_tokens limit to the API.
    # (The provider/model will still enforce its own context/output limits.)
    azure_openai_max_completion_tokens: int | None = None

    # Force JSON mode when supported (helps keep output machine-readable)
    azure_openai_json_mode: bool = True

    azure_openai_api_version: str = "2024-10-21"

    # Prompts
    prompt_builder: str = "default"  # default|...
    prompt_profile: str = ""  # optional override, e.g. "history", "ukrainian_language"

    # Deterministic (non-LLM) structure spans for stable UI highlighting
    ai_structure_short_max_words: int = 8
    ai_structure_medium_max_words: int = 16

    # Email / SMTP (optional; if SMTP_HOST is empty, emails will be logged instead of sent)
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_from: str = "no-reply@exampleapp.local"
    smtp_tls: bool = True
    smtp_ssl: bool = False

    # Password reset
    password_reset_code_ttl_minutes: int = 15
    password_reset_resend_cooldown_seconds: int = 60
    password_reset_max_attempts: int = 5
    password_reset_token_ttl_minutes: int = 30

settings = Settings()
