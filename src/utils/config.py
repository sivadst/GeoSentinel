from pathlib import Path

import yaml


class Config:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._load_config()
        return cls._instance

    def _load_config(self):
        config_path = Path(__file__).resolve().parent.parent.parent / "configs" / "config.yaml"
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found at {config_path}")

        with open(config_path) as f:
            self.settings = yaml.safe_load(f)

        # Ensure database directory exists
        raw_db_path = Path(self.settings.get("data", {}).get("db_path", "data/processed/geosentinel.duckdb"))
        if not raw_db_path.is_absolute():
            project_root = Path(__file__).resolve().parent.parent.parent
            resolved_db_path = project_root / raw_db_path
        else:
            resolved_db_path = raw_db_path

        resolved_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.settings.setdefault("data", {})["db_path"] = str(resolved_db_path)

    def get(self, key, default=None):
        return self.settings.get(key, default)

    @property
    def data(self):
        return self.settings.get("data", {})

    @property
    def model(self):
        return self.settings.get("model", {})

    @property
    def features(self):
        return self.settings.get("features", {})

    @property
    def api(self):
        return self.settings.get("api", {})

    @property
    def app(self):
        return self.settings.get("app", {})

settings = Config()
