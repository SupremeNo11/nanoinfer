"""
公共工具
"""

import argparse


def args_parser():
    """ 命令行参数解析

    Args:

        None (Nobe): None

    Returns:

        None: None

    Examples:

        >>>

    """ 

    parser = argparse.ArgumentParser(description="nanoinfer")
    parser.add_argument("--model", type=str, required=True,
                        help="目录中的模型路径或者hugging face中可用的模型名称")
    parser.add_argument("--prompt", type=str, action="append", default=None,
                        help="输入提示词，一个提示词对应一个batch")
    

    args = parser.parse_args()

    return args