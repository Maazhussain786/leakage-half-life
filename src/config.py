import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(path=None):
    with open(path or os.path.join(ROOT, "config.yaml")) as f:
        return yaml.safe_load(f)


def abspath(rel):
    """Resolve a path relative to image_module/."""
    return os.path.join(ROOT, *rel.split("/"))
