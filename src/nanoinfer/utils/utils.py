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
    

    args = parser.parse_args()

    return args