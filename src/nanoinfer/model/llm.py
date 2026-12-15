"""
模型结构构建
"""
import torch


class LLM:
    def __init__(self, model_path=str, dtype: torch.dtype=torch.bfloat16, **kwargs) -> None:
        pass

        

    @property
    def is_primary(self) -> bool:
        return True

    def close(self) -> None:
        """释放LLM资源"""
        pass