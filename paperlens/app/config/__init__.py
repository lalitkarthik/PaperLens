from pathlib import Path

import yaml


CONFIG_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CONFIG_DIR.parents[2]


def config_path(filename: str) -> Path:
    return CONFIG_DIR / filename


def load_prompts() -> dict:
    with config_path("prompts.yaml").open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def runtime_path(name: str) -> Path:
    path = PROJECT_ROOT / name
    path.mkdir(parents=True, exist_ok=True)
    return path
