"""Choose a single Trinity model YAML. Only the default is specific to CiteMem."""

import ipaddress
import os
from pathlib import Path
from urllib.parse import urlsplit

from .provenance import ROOT


def model_yaml(explicit=None, *, judge=False):
    default = (
        ROOT
        / "configs"
        / ("judge_local_embedding.yaml" if judge else "model_local.yaml")
    )
    selected = (
        explicit
        if explicit is not None
        else os.environ.get("AGEMEM_MODEL_CONFIG", default)
    )
    if not str(selected).strip():
        raise ValueError("Model YAML path is empty")
    return Path(selected).expanduser().resolve()


def is_loopback(url):
    host = urlsplit(url).hostname
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False
