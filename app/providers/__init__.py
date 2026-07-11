"""Provider 抽象层：LLM / Embedding / Reranker 的可切换实现。

设计要点：
  - 所有 provider 走抽象基类，业务代码不直接 import 具体实现；
  - dev/prod 切换通过 .env 完成，代码零改动；
  - 工厂（registry.py）做单例缓存，避免重复初始化 http client。
"""
