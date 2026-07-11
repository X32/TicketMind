"""Document parsing layer.

Contract:
  输入：file_path（本地路径）
  输出：NormalizedDocument（title + blocks + metadata + toc）
  下游：chunking.parent_child 只依赖 NormalizedDocument，不直接 import 具体解析器。
"""
