"""Laboratory specification files (training of the source-specific DRL scheduler)."""

from typing import Dict
from typing import Any


class Config(dict):

    def __init__(self, config_dict: Dict[str, Any] = None):
        super().__init__()
        if config_dict:
            for key, value in config_dict.items():
                self[key] = self._convert(value)

    def _convert(self, value):
        if isinstance(value, dict) and (not isinstance(value, Config)):
            return Config(value)
        elif isinstance(value, list):
            return [self._convert(item) for item in value]
        else:
            return value

    def __getattr__(self, item: str):
        try:
            return self[item]
        except KeyError:
            raise AttributeError(
                f"'Config' object has no attribute '{item}'. Available keys: {list(self.keys())}"
            )

    def __setattr__(self, key: str, value):
        self[key] = self._convert(value)

    def __delattr__(self, item: str):
        try:
            del self[item]
        except KeyError:
            raise AttributeError(f"'Config' object has no attribute '{item}'")

    def get(self, key: str, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def __repr__(self):
        return f"Config({super().__repr__()})"

    def __str__(self):
        return self._format_config()

    def _format_config(self, indent=0) -> str:
        lines = []
        for key, value in self.items():
            if isinstance(value, Config):
                lines.append(f"{'  ' * indent}{key}:")
                lines.append(value._format_config(indent + 1))
            else:
                lines.append(f"{'  ' * indent}{key}: {value}")
        return "\n".join(lines)
