from pathlib import Path

import torch

from src.utils.paths import model_dir


def _resolve_model_path(model_path_or_name) -> Path:
    """纯文件名解析到 outputs/models/，含父目录或绝对路径则原样使用。"""
    path = Path(model_path_or_name)
    return path if (path.is_absolute() or path.parent != Path(".")) else model_dir() / path.name


def save_model(state_dict, model_path_or_name) -> Path:
    """保存模型权重字典并自动创建父目录。"""
    path = _resolve_model_path(model_path_or_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state_dict, path)
    return path


def load_model(model_path_or_name, map_location=None):
    """按文件名或指定路径加载已保存的权重对象。"""
    return torch.load(_resolve_model_path(model_path_or_name), map_location=map_location)
