#!/usr/bin/env python3
"""
Graphiti MCP 服务器 - 通过模型上下文协议 (MCP) 暴露 Graphiti 功能
"""

import argparse
import asyncio
import logging
import os
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any, TypedDict, cast

from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from openai import AsyncAzureOpenAI
from pydantic import BaseModel, Field

# 使用相对导入避免模块路径问题
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from graphiti_core import Graphiti
from graphiti_core.edges import EntityEdge
from graphiti_core.embedder.azure_openai import AzureOpenAIEmbedderClient
from graphiti_core.embedder.client import EmbedderClient
from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
from graphiti_core.embedder.deepseek import DeepSeekEmbedder, DeepSeekEmbedderConfig
from graphiti_core.embedder.sentence_transformers import SentenceTransformersEmbedder
from graphiti_core.llm_client import LLMClient
from graphiti_core.llm_client.azure_openai_client import AzureOpenAILLMClient
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.openai_client import OpenAIClient
from graphiti_core.llm_client.deepseek_client import DeepSeekClient
from graphiti_core.nodes import EpisodeType, EpisodicNode
from graphiti_core.search.search_config_recipes import (
    NODE_HYBRID_SEARCH_NODE_DISTANCE,
    NODE_HYBRID_SEARCH_RRF,
)
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.utils.maintenance.graph_data_operations import clear_data
from graphiti_core.cross_encoder.deepseek_reranker_client import DeepSeekRerankerClient

load_dotenv()


DEFAULT_LLM_MODEL = 'gpt-4.1-mini'
SMALL_LLM_MODEL = 'gpt-4.1-nano'
DEFAULT_EMBEDDER_MODEL = 'text-embedding-3-small'

# Graphiti 并发操作的信号量限制
# 如果遇到 LLM 提供商的 429 速率限制错误，请减少此值
# 如果有高速率限制，请增加此值
SEMAPHORE_LIMIT = int(os.getenv('SEMAPHORE_LIMIT', 10))


class Requirement(BaseModel):
    """需求表示产品或服务必须满足的特定需求、功能或功能特性。

    始终确保在需求与其所属项目之间创建边，并在边上清楚地标明这是一个需求。

    识别和提取需求的说明：
    1. 寻找明确的需求或必要性声明（"我们需要 X"、"X 是必需的"、"X 必须有 Y"）
    2. 识别描述系统应该做什么的功能规范
    3. 注意非功能性需求，如性能、安全性或可用性标准
    4. 提取必须遵守的约束或限制
    5. 专注于清晰、具体和可衡量的需求，而不是模糊的愿望
    6. 如果提到优先级或重要性，请捕获（"关键"、"高优先级"等）
    7. 在明确说明时包含需求之间的任何依赖关系
    8. 保持需求的原始意图和范围
    9. 根据其领域或功能适当分类需求
    """

    project_name: str = Field(
        ...,
        description='需求所属项目的名称。',
    )
    description: str = Field(
        ...,
        description='需求的描述。仅使用上下文中提到的信息来编写此描述。',
    )


class Preference(BaseModel):
    """偏好表示用户对某事物的明确喜欢、不喜欢或偏好。

    识别和提取偏好的说明：
    1. 寻找明确的偏好声明，如"我喜欢/热爱/享受/偏好 X"或"我不喜欢/讨厌/不喜欢 X"
    2. 注意比较性声明（"我更喜欢 X 而不是 Y"）
    3. 考虑用户提到某些话题时的情感语调
    4. 仅提取明确表达的偏好，而不是假设
    5. 根据其领域（食物、音乐、品牌等）适当分类偏好
    6. 包含相关的限定词（例如，"喜欢辣食"而不是仅仅"喜欢食物"）
    7. 仅提取用户直接陈述的偏好，而不是他们提到的其他人的偏好
    8. 提供简洁但具体的描述，捕捉偏好的本质
    """

    category: str = Field(
        ...,
        description="偏好的类别。（例如：'品牌'、'食物'、'音乐'）",
    )
    description: str = Field(
        ...,
        description='偏好的简要描述。仅使用上下文中提到的信息来编写此描述。',
    )


class Procedure(BaseModel):
    """程序告知代理在特定情况下应采取什么行动或如何执行。程序通常由几个步骤组成。

    识别和提取程序的说明：
    1. 寻找顺序指令或步骤（"首先做 X，然后做 Y"）
    2. 识别明确的指令或命令（"当 Y 发生时总是做 X"）
    3. 注意条件语句（"如果 X 发生，那么做 Y"）
    4. 提取有明确起点和终点的程序
    5. 专注于可操作的指令而不是一般信息
    6. 保持步骤之间的原始顺序和依赖关系
    7. 包含程序的任何指定条件或触发器
    8. 捕获程序的任何既定目的或目标
    9. 在保持关键细节的同时总结复杂程序
    """

    description: str = Field(
        ...,
        description='程序的简要描述。仅使用上下文中提到的信息来编写此描述。',
    )


ENTITY_TYPES: dict[str, type[BaseModel]] = {
    'Requirement': Requirement,  # type: ignore
    'Preference': Preference,  # type: ignore
    'Procedure': Procedure,  # type: ignore
}


# API 响应的类型定义
class ErrorResponse(TypedDict):
    error: str


class SuccessResponse(TypedDict):
    message: str


class NodeResult(TypedDict):
    uuid: str
    name: str
    summary: str
    labels: list[str]
    group_id: str
    created_at: str
    attributes: dict[str, Any]


class NodeSearchResponse(TypedDict):
    message: str
    nodes: list[NodeResult]


class FactSearchResponse(TypedDict):
    message: str
    facts: list[dict[str, Any]]


class EpisodeSearchResponse(TypedDict):
    message: str
    episodes: list[dict[str, Any]]


class StatusResponse(TypedDict):
    status: str
    message: str


def create_azure_credential_token_provider() -> Callable[[], str]:
    """创建 Azure 凭据令牌提供者"""
    credential = DefaultAzureCredential()
    token_provider = get_bearer_token_provider(
        credential, 'https://cognitiveservices.azure.com/.default'
    )
    return token_provider


# 服务器配置类
# 配置系统具有层次结构：
# - GraphitiConfig 是顶级配置
#   - LLMConfig 处理所有 OpenAI/LLM 相关设置
#   - EmbedderConfig 管理嵌入设置
#   - Neo4jConfig 管理数据库连接详细信息
#   - 各种其他设置，如 group_id 和功能标志
# 配置值从以下位置加载：
# 1. 类定义中的默认值
# 2. 环境变量（通过 load_dotenv() 加载）
# 3. 命令行参数（覆盖环境变量）
class GraphitiLLMConfig(BaseModel):
    """LLM 客户端的配置。

    集中管理所有 LLM 特定的配置参数，包括 API 密钥和模型选择。
    """

    api_key: str | None = None
    model: str = DEFAULT_LLM_MODEL
    small_model: str = SMALL_LLM_MODEL
    temperature: float = 0.0
    azure_openai_endpoint: str | None = None
    azure_openai_deployment_name: str | None = None
    azure_openai_api_version: str | None = None
    azure_openai_use_managed_identity: bool = False
    # DeepSeek 特定配置
    base_url: str | None = None
    max_tokens: int | None = None

    @classmethod
    def from_env(cls) -> 'GraphitiLLMConfig':
        """从环境变量创建 LLM 配置。"""
        # 从环境变量获取模型，如果未设置或为空则使用默认值
        model_env = os.environ.get('MODEL_NAME', '')
        model = model_env if model_env.strip() else DEFAULT_LLM_MODEL

        # 从环境变量获取小模型，如果未设置或为空则使用默认值
        small_model_env = os.environ.get('SMALL_MODEL_NAME', '')
        small_model = small_model_env if small_model_env.strip() else SMALL_LLM_MODEL

        azure_openai_endpoint = os.environ.get('AZURE_OPENAI_ENDPOINT', None)
        azure_openai_api_version = os.environ.get('AZURE_OPENAI_API_VERSION', None)
        azure_openai_deployment_name = os.environ.get('AZURE_OPENAI_DEPLOYMENT_NAME', None)
        azure_openai_use_managed_identity = (
            os.environ.get('AZURE_OPENAI_USE_MANAGED_IDENTITY', 'false').lower() == 'true'
        )

        # DeepSeek 特定环境变量
        base_url = os.environ.get('DEEPSEEK_BASE_URL', None)
        max_tokens_env = os.environ.get('DEEPSEEK_MAX_TOKENS', None)
        max_tokens = None
        if max_tokens_env:
            try:
                max_tokens = int(max_tokens_env)
            except ValueError:
                max_tokens = None
        
        # 获取 API 密钥
        api_key = os.environ.get('OPENAI_API_KEY', None)
        
        # 支持 DEEPSEEK_API_KEY 环境变量
        deepseek_api_key = os.environ.get('DEEPSEEK_API_KEY', None)
        if deepseek_api_key and not api_key:
            api_key = deepseek_api_key

        if azure_openai_endpoint is None:
            # 设置 OpenAI API
            # 如果提供了空模型则记录日志
            if model_env == '':
                logger.debug(
                    f'MODEL_NAME 环境变量未设置，使用默认值: {DEFAULT_LLM_MODEL}'
                )
            elif not model_env.strip():
                logger.warning(
                    f'MODEL_NAME 环境变量为空，使用默认值: {DEFAULT_LLM_MODEL}'
                )

            return cls(
                api_key=os.environ.get('OPENAI_API_KEY'),
                model=model,
                small_model=small_model,
                temperature=float(os.environ.get('LLM_TEMPERATURE', '0.0')),
                base_url=base_url,
                max_tokens=max_tokens,
            )
        else:
            # 设置 Azure OpenAI API
            # 如果提供了空部署名称则记录日志
            if azure_openai_deployment_name is None:
                logger.error('AZURE_OPENAI_DEPLOYMENT_NAME 环境变量未设置')

                raise ValueError('AZURE_OPENAI_DEPLOYMENT_NAME 环境变量未设置')
            if not azure_openai_use_managed_identity:
                # API 密钥
                api_key = os.environ.get('OPENAI_API_KEY', None)
            else:
                # 托管身份
                api_key = None

            return cls(
                azure_openai_use_managed_identity=azure_openai_use_managed_identity,
                azure_openai_endpoint=azure_openai_endpoint,
                api_key=api_key,
                azure_openai_api_version=azure_openai_api_version,
                azure_openai_deployment_name=azure_openai_deployment_name,
                model=model,
                small_model=small_model,
                temperature=float(os.environ.get('LLM_TEMPERATURE', '0.0')),
                base_url=base_url,
                max_tokens=max_tokens,
            )

    @classmethod
    def from_cli_and_env(cls, args: argparse.Namespace) -> 'GraphitiLLMConfig':
        """从 CLI 参数创建 LLM 配置，回退到环境变量。"""
        # 从基于环境的配置开始
        config = cls.from_env()

        # CLI 参数在提供时覆盖环境变量
        if hasattr(args, 'model') and args.model:
            # 仅在 CLI 模型不为空时使用
            if args.model.strip():
                config.model = args.model
            else:
                # 记录提供了空模型名称并使用默认值
                logger.warning(f'提供了空模型名称，使用默认值: {DEFAULT_LLM_MODEL}')

        if hasattr(args, 'small_model') and args.small_model:
            if args.small_model.strip():
                config.small_model = args.small_model
            else:
                logger.warning(f'提供了空小模型名称，使用默认值: {SMALL_LLM_MODEL}')

        if hasattr(args, 'temperature') and args.temperature is not None:
            config.temperature = args.temperature

        return config

    def create_client(self) -> LLMClient:
        """基于此配置创建 LLM 客户端。

        返回:
            LLMClient 实例
        """
        
        # 检查这是否是 DeepSeek 模型
        if self.model.startswith('deepseek-') or (self.base_url and 'deepseek' in self.base_url.lower()):
            if not self.api_key:
                raise ValueError('使用 DeepSeek 模型时必须设置 API 密钥')
            
            # 如果提供了 DeepSeek base URL 则使用，否则使用默认值
            base_url = self.base_url or 'https://api.deepseek.com/v1'
            
            llm_client_config = LLMConfig(
                api_key=self.api_key,
                model=self.model,
                small_model=self.small_model,
                temperature=self.temperature,
                base_url=base_url,
                max_tokens=self.max_tokens or 2048
            )
            
            try:
                logger.info(f'正在创建DeepSeek客户端: {self.model} -> {base_url}')
                client = DeepSeekClient(config=llm_client_config)
                logger.info('DeepSeek客户端创建成功')
                return client
            except Exception as e:
                logger.error(f'创建DeepSeek客户端失败: {e}')
                raise ValueError(f'无法创建DeepSeek客户端: {e}') from e

        if self.azure_openai_endpoint is not None:
            # Azure OpenAI API 设置
            if self.azure_openai_use_managed_identity:
                # 使用托管身份进行身份验证
                token_provider = create_azure_credential_token_provider()
                return AzureOpenAILLMClient(
                    azure_client=AsyncAzureOpenAI(
                        azure_endpoint=self.azure_openai_endpoint,
                        azure_deployment=self.azure_openai_deployment_name,
                        api_version=self.azure_openai_api_version,
                        azure_ad_token_provider=token_provider,
                    ),
                    config=LLMConfig(
                        api_key=self.api_key,
                        model=self.model,
                        small_model=self.small_model,
                        temperature=self.temperature,
                    ),
                )
            elif self.api_key:
                # 使用 API 密钥进行身份验证
                return AzureOpenAILLMClient(
                    azure_client=AsyncAzureOpenAI(
                        azure_endpoint=self.azure_openai_endpoint,
                        azure_deployment=self.azure_openai_deployment_name,
                        api_version=self.azure_openai_api_version,
                        api_key=self.api_key,
                    ),
                    config=LLMConfig(
                        api_key=self.api_key,
                        model=self.model,
                        small_model=self.small_model,
                        temperature=self.temperature,
                    ),
                )
            else:
                raise ValueError('使用 Azure OpenAI API 时必须设置 OPENAI_API_KEY')

        if not self.api_key:
            raise ValueError('使用 OpenAI API 时必须设置 OPENAI_API_KEY')

        llm_client_config = LLMConfig(
            api_key=self.api_key, model=self.model, small_model=self.small_model
        )

        # 设置温度
        llm_client_config.temperature = self.temperature

        return OpenAIClient(config=llm_client_config)


class GraphitiEmbedderConfig(BaseModel):
    """嵌入器客户端的配置。

    集中管理所有与嵌入相关的配置参数。
    """

    model: str = DEFAULT_EMBEDDER_MODEL
    api_key: str | None = None
    azure_openai_endpoint: str | None = None
    azure_openai_deployment_name: str | None = None
    azure_openai_api_version: str | None = None
    azure_openai_use_managed_identity: bool = False
    # DeepSeek 特定配置
    base_url: str | None = None
    use_sentence_transformers: bool = False

    @classmethod
    def from_env(cls) -> 'GraphitiEmbedderConfig':
        """从环境变量创建嵌入器配置。"""

        # 从环境变量获取模型，如果未设置或为空则使用默认值
        model_env = os.environ.get('EMBEDDER_MODEL_NAME', '')
        model = model_env if model_env.strip() else DEFAULT_EMBEDDER_MODEL

        azure_openai_endpoint = os.environ.get('AZURE_OPENAI_EMBEDDING_ENDPOINT', None)
        azure_openai_api_version = os.environ.get('AZURE_OPENAI_EMBEDDING_API_VERSION', None)
        azure_openai_deployment_name = os.environ.get(
            'AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME', None
        )
        azure_openai_use_managed_identity = (
            os.environ.get('AZURE_OPENAI_USE_MANAGED_IDENTITY', 'false').lower() == 'true'
        )
        
        # DeepSeek 特定环境变量
        base_url = os.environ.get('DEEPSEEK_BASE_URL', None)
        use_sentence_transformers = (
            os.environ.get('USE_SENTENCE_TRANSFORMERS', 'false').lower() == 'true'
        )
        
        # 获取 API 密钥
        api_key = os.environ.get('OPENAI_API_KEY', None)
        
        # 支持 DEEPSEEK_API_KEY 环境变量
        deepseek_api_key = os.environ.get('DEEPSEEK_API_KEY', None)
        if deepseek_api_key and not api_key:
            api_key = deepseek_api_key
        
        if azure_openai_endpoint is not None:
            # 设置 Azure OpenAI API
            # 如果提供了空部署名称则记录日志
            azure_openai_deployment_name = os.environ.get(
                'AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME', None
            )
            if azure_openai_deployment_name is None:
                logger.error('AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME 环境变量未设置')

                raise ValueError(
                    'AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME 环境变量未设置'
                )

            if not azure_openai_use_managed_identity:
                # API 密钥
                api_key = os.environ.get('AZURE_OPENAI_EMBEDDING_API_KEY', None) or os.environ.get(
                    'OPENAI_API_KEY', None
                )
            else:
                # 托管身份
                api_key = None

            return cls(
                azure_openai_use_managed_identity=azure_openai_use_managed_identity,
                azure_openai_endpoint=azure_openai_endpoint,
                api_key=api_key,
                azure_openai_api_version=azure_openai_api_version,
                azure_openai_deployment_name=azure_openai_deployment_name,
                base_url=base_url,
                use_sentence_transformers=use_sentence_transformers,
            )
        else:
            return cls(
                model=model,
                api_key=os.environ.get('OPENAI_API_KEY'),
                base_url=base_url,
                use_sentence_transformers=use_sentence_transformers,
            )

    def create_client(self) -> EmbedderClient | None:
        # 检查是否应该为 DeepSeek 使用 SentenceTransformers
        if self.use_sentence_transformers:
            model_name = os.environ.get('SENTENCE_TRANSFORMERS_MODEL', 'all-MiniLM-L6-v2')
            logger.info(f'使用SentenceTransformers嵌入器: {model_name}')
            return SentenceTransformersEmbedder(model_name=model_name)
        
        # 检查这是否是 DeepSeek 嵌入模型
        if self.model.startswith('deepseek-') or (self.base_url and 'deepseek' in self.base_url.lower()):
            if not self.api_key:
                logger.warning('DeepSeek 嵌入器未设置 API 密钥，回退到 SentenceTransformers')
                return SentenceTransformersEmbedder(model_name='all-MiniLM-L6-v2')
            
            base_url = self.base_url or 'https://api.deepseek.com/v1'
            logger.info(f'正在创建DeepSeek嵌入器: {self.model} -> {base_url}')
            embedder_config = DeepSeekEmbedderConfig(
                api_key=self.api_key,
                base_url=base_url,
                embedding_model=self.model
            )
            return DeepSeekEmbedder(config=embedder_config)
        
        if self.azure_openai_endpoint is not None:
            # Azure OpenAI API 设置
            if self.azure_openai_use_managed_identity:
                # 使用托管身份进行身份验证
                token_provider = create_azure_credential_token_provider()
                return AzureOpenAIEmbedderClient(
                    azure_client=AsyncAzureOpenAI(
                        azure_endpoint=self.azure_openai_endpoint,
                        azure_deployment=self.azure_openai_deployment_name,
                        api_version=self.azure_openai_api_version,
                        azure_ad_token_provider=token_provider,
                    ),
                    model=self.model,
                )
            elif self.api_key:
                # 使用 API 密钥进行身份验证
                return AzureOpenAIEmbedderClient(
                    azure_client=AsyncAzureOpenAI(
                        azure_endpoint=self.azure_openai_endpoint,
                        azure_deployment=self.azure_openai_deployment_name,
                        api_version=self.azure_openai_api_version,
                        api_key=self.api_key,
                    ),
                    model=self.model,
                )
            else:
                logger.error('使用 Azure OpenAI API 时必须设置 OPENAI_API_KEY')
                return None
        else:
            # OpenAI API 设置
            if not self.api_key:
                return None

            embedder_config = OpenAIEmbedderConfig(api_key=self.api_key, embedding_model=self.model)

            return OpenAIEmbedder(config=embedder_config)


class Neo4jConfig(BaseModel):
    """Neo4j 数据库连接的配置。"""

    uri: str = 'bolt://localhost:7687'
    user: str = 'neo4j'
    password: str = 'password'

    @classmethod
    def from_env(cls) -> 'Neo4jConfig':
        """从环境变量创建 Neo4j 配置。"""
        return cls(
            uri=os.environ.get('NEO4J_URI', 'bolt://localhost:7687'),
            user=os.environ.get('NEO4J_USER', 'neo4j'),
            password=os.environ.get('NEO4J_PASSWORD', 'password'),
        )


class GraphitiConfig(BaseModel):
    """Graphiti 客户端的配置。

    集中管理 Graphiti 客户端的所有配置参数。
    """

    llm: GraphitiLLMConfig = Field(default_factory=GraphitiLLMConfig)
    embedder: GraphitiEmbedderConfig = Field(default_factory=GraphitiEmbedderConfig)
    neo4j: Neo4jConfig = Field(default_factory=Neo4jConfig)
    group_id: str | None = None
    use_custom_entities: bool = False
    destroy_graph: bool = False

    @classmethod
    def from_env(cls) -> 'GraphitiConfig':
        """从环境变量创建配置实例。"""
        return cls(
            llm=GraphitiLLMConfig.from_env(),
            embedder=GraphitiEmbedderConfig.from_env(),
            neo4j=Neo4jConfig.from_env(),
        )

    @classmethod
    def from_cli_and_env(cls, args: argparse.Namespace) -> 'GraphitiConfig':
        """从 CLI 参数创建配置，回退到环境变量。"""
        # 从环境配置开始
        config = cls.from_env()

        # 应用 CLI 覆盖
        if args.group_id:
            config.group_id = args.group_id
        else:
            config.group_id = 'default'

        config.use_custom_entities = args.use_custom_entities
        config.destroy_graph = args.destroy_graph

        # 使用 CLI 参数更新 LLM 配置
        config.llm = GraphitiLLMConfig.from_cli_and_env(args)

        return config


class MCPConfig(BaseModel):
    """MCP 服务器的配置。"""

    transport: str = 'sse'  # 默认为 SSE 传输

    @classmethod
    def from_cli(cls, args: argparse.Namespace) -> 'MCPConfig':
        """从 CLI 参数创建 MCP 配置。"""
        return cls(transport=args.transport)


# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    stream=sys.stderr,
)
logger = logging.getLogger(__name__)

# 创建全局配置实例 - 稍后将正确初始化
config = GraphitiConfig()

# MCP 服务器指令
GRAPHITI_MCP_INSTRUCTIONS = """
Graphiti 是一个基于知识图谱构建的 AI 代理记忆服务。Graphiti 在处理动态数据方面表现优异，
如用户交互、不断变化的企业数据和外部信息。

Graphiti 将信息转换为丰富的连接知识网络，允许您捕获概念、实体和信息之间的关系。
系统将数据组织为情节（内容片段）、节点（实体）和事实（实体之间的关系），创建一个动态的、
可查询的记忆存储，随着新信息的发展而发展。Graphiti 支持多种数据格式，包括结构化 JSON 数据，
实现与现有数据管道和系统的无缝集成。

事实包含时间元数据，允许您跟踪创建时间以及事实是否无效（被新信息取代）。

主要功能：
1. 使用 add_memory 工具将情节（文本、消息或 JSON）添加到知识图谱
2. 使用 search_nodes 通过自然语言查询搜索图中的节点（实体）
3. 使用 search_facts 查找相关事实（实体之间的关系）
4. 通过 UUID 检索特定的实体边或情节
5. 使用 delete_episode、delete_entity_edge 和 clear_graph 等工具管理知识图谱

服务器连接到数据库进行持久存储，并使用语言模型进行某些操作。
每条信息都按 group_id 组织，允许您维护独立的知识域。

添加信息时，提供描述性名称和详细内容以提高搜索质量。
搜索时，使用具体查询并考虑按 group_id 过滤以获得更相关的结果。

为了获得最佳性能，确保数据库配置正确且可访问，并为任何语言模型操作提供有效的 API 密钥。
"""

# MCP 服务器实例
mcp = FastMCP(
    'Graphiti Agent Memory',
    instructions=GRAPHITI_MCP_INSTRUCTIONS,
)

# 初始化 Graphiti 客户端
graphiti_client: Graphiti | None = None


async def initialize_graphiti():
    """使用配置的设置初始化 Graphiti 客户端。"""
    global graphiti_client, config

    try:
        # 如果可能，创建 LLM 客户端
        llm_client = config.llm.create_client()
        if not llm_client and config.use_custom_entities:
            # 如果启用了自定义实体，我们必须有一个 LLM 客户端
            raise ValueError('启用自定义实体时必须设置 OPENAI_API_KEY')

        # 验证 Neo4j 配置
        if not config.neo4j.uri or not config.neo4j.user or not config.neo4j.password:
            raise ValueError('必须设置 NEO4J_URI、NEO4J_USER 和 NEO4J_PASSWORD')

        embedder_client = config.embedder.create_client()
        
        # 如果使用 DeepSeek 模型，为 DeepSeek 创建交叉编码器
        cross_encoder = None
        if (llm_client and hasattr(llm_client, 'config') and 
            llm_client.config and hasattr(llm_client.config, 'model') and 
            llm_client.config.model and llm_client.config.model.startswith('deepseek-')):
            logger.info('正在创建DeepSeek交叉编码器')
            cross_encoder = DeepSeekRerankerClient(config=llm_client.config)

        # 初始化 Graphiti 客户端
        graphiti_client = Graphiti(
            uri=config.neo4j.uri,
            user=config.neo4j.user,
            password=config.neo4j.password,
            llm_client=llm_client,
            embedder=embedder_client,
            cross_encoder=cross_encoder,
            max_coroutines=SEMAPHORE_LIMIT,
        )

        # 如果请求，销毁图
        if config.destroy_graph:
            logger.info('正在销毁图...')
            await clear_data(graphiti_client.driver)

        # 使用 Graphiti 的索引初始化图数据库
        await graphiti_client.build_indices_and_constraints()
        logger.info('Graphiti 客户端初始化成功')

        # 记录配置详细信息以提高透明度
        if llm_client:
            logger.info(f'使用 OpenAI 模型: {config.llm.model}')
            logger.info(f'使用温度: {config.llm.temperature}')
        else:
            logger.info('未配置 LLM 客户端 - 实体提取将受到限制')

        logger.info(f'使用 group_id: {config.group_id}')
        logger.info(
            f'自定义实体提取: {"已启用" if config.use_custom_entities else "已禁用"}'
        )
        logger.info(f'使用并发限制: {SEMAPHORE_LIMIT}')

    except Exception as e:
        logger.error(f'初始化 Graphiti 失败: {str(e)}')
        raise


def format_fact_result(edge: EntityEdge) -> dict[str, Any]:
    """将实体边格式化为可读结果。

    由于 EntityEdge 是 Pydantic BaseModel，我们可以使用其内置的序列化功能。

    参数:
        edge: 要格式化的 EntityEdge

    返回:
        边的字典表示，包含序列化的日期和排除的嵌入
    """
    result = edge.model_dump(
        mode='json',
        exclude={
            'fact_embedding',
        },
    )
    result.get('attributes', {}).pop('fact_embedding', None)
    return result


# 存储每个 group_id 队列的字典
# 每个队列是要顺序处理的任务列表
episode_queues: dict[str, asyncio.Queue] = {}
# 跟踪每个 group_id 是否有工作线程运行的字典
queue_workers: dict[str, bool] = {}


async def process_episode_queue(group_id: str):
    """为特定的 group_id 顺序处理情节。

    此函数作为长期运行的任务，一次处理队列中的一个情节。
    """
    global queue_workers

    logger.info(f'为 group_id 启动情节队列工作线程: {group_id}')
    queue_workers[group_id] = True

    try:
        while True:
            # 从队列获取下一个情节处理函数
            # 如果队列为空，这将等待
            process_func = await episode_queues[group_id].get()

            try:
                # 处理情节
                await process_func()
            except Exception as e:
                logger.error(f'处理 group_id {group_id} 的队列情节时出错: {str(e)}')
            finally:
                # 无论成功/失败都标记任务完成
                episode_queues[group_id].task_done()
    except asyncio.CancelledError:
        logger.info(f'group_id {group_id} 的情节队列工作线程被取消')
    except Exception as e:
        logger.error(f'group_id {group_id} 的队列工作线程出现意外错误: {str(e)}')
    finally:
        queue_workers[group_id] = False
        logger.info(f'停止 group_id 的情节队列工作线程: {group_id}')


@mcp.tool()
async def add_memory(
    name: str,
    episode_body: str,
    group_id: str | None = None,
    source: str = 'text',
    source_description: str = '',
    uuid: str | None = None,
) -> SuccessResponse | ErrorResponse:
    """将情节添加到记忆中。这是向图添加信息的主要方式。

    此函数立即返回并在后台处理情节添加。
    同一 group_id 的情节按顺序处理以避免竞争条件。

    参数:
        name (str): 情节的名称
        episode_body (str): 要持久化到记忆中的情节内容。当 source='json' 时，这必须是
                           正确转义的 JSON 字符串，而不是原始 Python 字典。JSON 数据将
                           自动处理以提取实体和关系。
        group_id (str, optional): 此图的唯一 ID。如果未提供，使用 CLI 的默认 group_id
                                 或生成的 ID。
        source (str, optional): 源类型，必须是以下之一：
                               - 'text': 用于纯文本内容（默认）
                               - 'json': 用于结构化数据
                               - 'message': 用于对话式内容
        source_description (str, optional): 源的描述
        uuid (str, optional): 情节的可选 UUID

    示例:
        # 添加纯文本内容
        add_memory(
            name="公司新闻",
            episode_body="Acme Corp 今天宣布了新产品线。",
            source="text",
            source_description="新闻文章",
            group_id="some_arbitrary_string"
        )

        # 添加结构化 JSON 数据
        # 注意：episode_body 必须是正确转义的 JSON 字符串。注意三重反斜杠
        add_memory(
            name="客户档案",
            episode_body="{\\\"company\\\": {\\\"name\\\": \\\"Acme Technologies\\\"}, \\\"products\\\": [{\\\"id\\\": \\\"P001\\\", \\\"name\\\": \\\"CloudSync\\\"}, {\\\"id\\\": \\\"P002\\\", \\\"name\\\": \\\"DataMiner\\\"}]}",
            source="json",
            source_description="CRM 数据"
        )

        # 添加消息式内容
        add_memory(
            name="客户对话",
            episode_body="用户：你们的退货政策是什么？\n助手：您可以在 30 天内退货。",
            source="message",
            source_description="聊天记录",
            group_id="some_arbitrary_string"
        )

    注意事项:
        使用 source='json' 时：
        - JSON 必须是正确转义的字符串，而不是原始 Python 字典
        - JSON 将自动处理以提取实体和关系
        - 支持复杂的嵌套结构（数组、嵌套对象、混合数据类型），但保持嵌套最少
        - 将从适当的 JSON 属性创建实体
        - 将根据 JSON 结构建立实体之间的关系
    """
    global graphiti_client, episode_queues, queue_workers

    if graphiti_client is None:
        return ErrorResponse(error='Graphiti 客户端未初始化')

    try:
        # 将字符串源映射到 EpisodeType 枚举
        source_type = EpisodeType.text
        if source.lower() == 'message':
            source_type = EpisodeType.message
        elif source.lower() == 'json':
            source_type = EpisodeType.json

        # 使用提供的 group_id 或回退到配置的默认值
        effective_group_id = group_id if group_id is not None else config.group_id

        # 将 group_id 转换为 str 以满足类型检查器
        # Graphiti 客户端期望 group_id 为 str，而不是 Optional[str]
        group_id_str = str(effective_group_id) if effective_group_id is not None else ''

        # 我们已经在上面检查了 graphiti_client 不为 None
        # 此断言语句帮助类型检查器理解 graphiti_client 已定义
        assert graphiti_client is not None, 'graphiti_client 在这里不应该是 None'

        # 使用 cast 帮助类型检查器理解 graphiti_client 不为 None
        client = cast(Graphiti, graphiti_client)

        # 定义情节处理函数
        async def process_episode():
            try:
                logger.info(f"处理队列中的情节 '{name}'，group_id: {group_id_str}")
                # 如果启用了 use_custom_entities，使用所有实体类型，否则使用空字典
                entity_types = ENTITY_TYPES if config.use_custom_entities else {}

                await client.add_episode(
                    name=name,
                    episode_body=episode_body,
                    source=source_type,
                    source_description=source_description,
                    group_id=group_id_str,  # 使用 group_id 的字符串版本
                    uuid=uuid,
                    reference_time=datetime.now(timezone.utc),
                    entity_types=entity_types,
                )
                logger.info(f"情节 '{name}' 添加成功")

                logger.info(f"情节 '{name}' 处理成功")
            except Exception as e:
                error_msg = str(e)
                logger.error(
                    f"处理 group_id {group_id_str} 的情节 '{name}' 时出错: {error_msg}"
                )

        # 如果此 group_id 的队列不存在，则初始化队列
        if group_id_str not in episode_queues:
            episode_queues[group_id_str] = asyncio.Queue()

        # 将情节处理函数添加到队列
        await episode_queues[group_id_str].put(process_episode)

        # 如果此队列没有工作线程在运行，则启动一个
        if not queue_workers.get(group_id_str, False):
            asyncio.create_task(process_episode_queue(group_id_str))

        # 立即返回成功消息
        return SuccessResponse(
            message=f"情节 '{name}' 已排队等待处理（位置: {episode_queues[group_id_str].qsize()}）"
        )
    except Exception as e:
        error_msg = str(e)
        logger.error(f'排队情节任务时出错: {error_msg}')
        return ErrorResponse(error=f'排队情节任务时出错: {error_msg}')


@mcp.tool()
async def search_memory_nodes(
    query: str,
    group_ids: list[str] | None = None,
    max_nodes: int = 10,
    center_node_uuid: str | None = None,
    entity: str = '',  # cursor seems to break with None
) -> NodeSearchResponse | ErrorResponse:
    """搜索图记忆中的相关节点摘要。
    这些包含节点与其他节点所有关系的摘要。

    注意：entity 是用于过滤结果的单个实体类型（允许："Preference"、"Procedure"）。

    参数:
        query: 搜索查询
        group_ids: 用于过滤结果的可选组 ID 列表
        max_nodes: 返回的最大节点数（默认：10）
        center_node_uuid: 用于围绕其进行搜索的节点的可选 UUID
        entity: 用于过滤结果的可选单个实体类型（允许："Preference"、"Procedure"）
    """
    global graphiti_client

    if graphiti_client is None:
        return ErrorResponse(error='Graphiti 客户端未初始化')

    try:
        # 使用提供的 group_ids 或如果没有提供则回退到配置的默认值
        effective_group_ids = (
            group_ids if group_ids is not None else [config.group_id] if config.group_id else []
        )

        # 配置搜索
        if center_node_uuid is not None:
            search_config = NODE_HYBRID_SEARCH_NODE_DISTANCE.model_copy(deep=True)
        else:
            search_config = NODE_HYBRID_SEARCH_RRF.model_copy(deep=True)
        search_config.limit = max_nodes

        filters = SearchFilters()
        if entity != '':
            filters.node_labels = [entity]

        # 我们已经在上面检查了 graphiti_client 不为 None
        assert graphiti_client is not None

        # 使用 cast 帮助类型检查器理解 graphiti_client 不为 None
        client = cast(Graphiti, graphiti_client)

        # 使用 _search 方法执行搜索
        search_results = await client._search(
            query=query,
            config=search_config,
            group_ids=effective_group_ids,
            center_node_uuid=center_node_uuid,
            search_filter=filters,
        )

        if not search_results.nodes:
            return NodeSearchResponse(message='未找到相关节点', nodes=[])

        # 格式化节点结果
        formatted_nodes: list[NodeResult] = [
            {
                'uuid': node.uuid,
                'name': node.name,
                'summary': node.summary if hasattr(node, 'summary') else '',
                'labels': node.labels if hasattr(node, 'labels') else [],
                'group_id': node.group_id,
                'created_at': node.created_at.isoformat(),
                'attributes': node.attributes if hasattr(node, 'attributes') else {},
            }
            for node in search_results.nodes
        ]

        return NodeSearchResponse(message='节点检索成功', nodes=formatted_nodes)
    except Exception as e:
        error_msg = str(e)
        logger.error(f'搜索节点时出错: {error_msg}')
        return ErrorResponse(error=f'搜索节点时出错: {error_msg}')


@mcp.tool()
async def search_memory_facts(
    query: str,
    group_ids: list[str] | None = None,
    max_facts: int = 10,
    center_node_uuid: str | None = None,
) -> FactSearchResponse | ErrorResponse:
    """搜索图记忆中的相关事实。

    参数:
        query: 搜索查询
        group_ids: 用于过滤结果的可选组 ID 列表
        max_facts: 返回的最大事实数（默认：10）
        center_node_uuid: 用于围绕其进行搜索的节点的可选 UUID
    """
    global graphiti_client

    if graphiti_client is None:
        return ErrorResponse(error='Graphiti 客户端未初始化')

    try:
        # 验证 max_facts 参数
        if max_facts <= 0:
            return ErrorResponse(error='max_facts 必须是正整数')

        # 使用提供的 group_ids 或如果没有提供则回退到配置的默认值
        effective_group_ids = (
            group_ids if group_ids is not None else [config.group_id] if config.group_id else []
        )

        # 我们已经在上面检查了 graphiti_client 不为 None
        assert graphiti_client is not None

        # 使用 cast 帮助类型检查器理解 graphiti_client 不为 None
        client = cast(Graphiti, graphiti_client)

        relevant_edges = await client.search(
            group_ids=effective_group_ids,
            query=query,
            num_results=max_facts,
            center_node_uuid=center_node_uuid,
        )

        if not relevant_edges:
            return FactSearchResponse(message='未找到相关事实', facts=[])

        facts = [format_fact_result(edge) for edge in relevant_edges]
        return FactSearchResponse(message='事实检索成功', facts=facts)
    except Exception as e:
        error_msg = str(e)
        logger.error(f'搜索事实时出错: {error_msg}')
        return ErrorResponse(error=f'搜索事实时出错: {error_msg}')


@mcp.tool()
async def delete_entity_edge(uuid: str) -> SuccessResponse | ErrorResponse:
    """从图记忆中删除实体边。

    参数:
        uuid: 要删除的实体边的 UUID
    """
    global graphiti_client

    if graphiti_client is None:
        return ErrorResponse(error='Graphiti 客户端未初始化')

    try:
        # 我们已经在上面检查了 graphiti_client 不为 None
        assert graphiti_client is not None

        # 使用 cast 帮助类型检查器理解 graphiti_client 不为 None
        client = cast(Graphiti, graphiti_client)

        # 通过 UUID 获取实体边
        entity_edge = await EntityEdge.get_by_uuid(client.driver, uuid)
        # 使用其 delete 方法删除边
        await entity_edge.delete(client.driver)
        return SuccessResponse(message=f'UUID {uuid} 的实体边删除成功')
    except Exception as e:
        error_msg = str(e)
        logger.error(f'删除实体边时出错: {error_msg}')
        return ErrorResponse(error=f'删除实体边时出错: {error_msg}')


@mcp.tool()
async def delete_episode(uuid: str) -> SuccessResponse | ErrorResponse:
    """从图记忆中删除情节。

    参数:
        uuid: 要删除的情节 UUID
    """
    global graphiti_client

    if graphiti_client is None:
        return ErrorResponse(error='Graphiti 客户端未初始化')

    try:
        # 我们已经在上面检查了 graphiti_client 不为 None
        assert graphiti_client is not None

        # 使用 cast 帮助类型检查器理解 graphiti_client 不为 None
        client = cast(Graphiti, graphiti_client)

        # 通过 UUID 获取情节节点 - EpisodicNode 已在顶部导入
        episodic_node = await EpisodicNode.get_by_uuid(client.driver, uuid)
        # 使用其 delete 方法删除节点
        await episodic_node.delete(client.driver)
        return SuccessResponse(message=f'UUID {uuid} 的情节删除成功')
    except Exception as e:
        error_msg = str(e)
        logger.error(f'删除情节时出错: {error_msg}')
        return ErrorResponse(error=f'删除情节时出错: {error_msg}')


@mcp.tool()
async def get_entity_edge(uuid: str) -> dict[str, Any] | ErrorResponse:
    """通过 UUID 从图记忆中获取实体边。

    参数:
        uuid: 要检索的实体边的 UUID
    """
    global graphiti_client

    if graphiti_client is None:
        return ErrorResponse(error='Graphiti 客户端未初始化')

    try:
        # 我们已经在上面检查了 graphiti_client 不为 None
        assert graphiti_client is not None

        # 使用 cast 帮助类型检查器理解 graphiti_client 不为 None
        client = cast(Graphiti, graphiti_client)

        # 直接使用 EntityEdge 类方法获取实体边
        entity_edge = await EntityEdge.get_by_uuid(client.driver, uuid)

        # 使用 format_fact_result 函数序列化边
        # 直接返回 Python 字典 - MCP 将处理序列化
        return format_fact_result(entity_edge)
    except Exception as e:
        error_msg = str(e)
        logger.error(f'获取实体边时出错: {error_msg}')
        return ErrorResponse(error=f'获取实体边时出错: {error_msg}')


@mcp.tool()
async def get_episodes(
    group_id: str | None = None, last_n: int = 10
) -> list[dict[str, Any]] | EpisodeSearchResponse | ErrorResponse:
    """获取特定组的最新记忆情节。

    参数:
        group_id: 要从中检索情节的组 ID。如果未提供，使用默认 group_id。
        last_n: 要检索的最新情节数（默认：10）
    """
    global graphiti_client

    if graphiti_client is None:
        return ErrorResponse(error='Graphiti 客户端未初始化')

    try:
        # 使用提供的 group_id 或回退到配置的默认值
        effective_group_id = group_id if group_id is not None else config.group_id

        if not isinstance(effective_group_id, str):
            return ErrorResponse(error='Group ID 必须是字符串')

        # 我们已经在上面检查了 graphiti_client 不为 None
        assert graphiti_client is not None

        # 使用 cast 帮助类型检查器理解 graphiti_client 不为 None
        client = cast(Graphiti, graphiti_client)

        episodes = await client.retrieve_episodes(
            group_ids=[effective_group_id], last_n=last_n, reference_time=datetime.now(timezone.utc)
        )

        if not episodes:
            return EpisodeSearchResponse(
                message=f'组 {effective_group_id} 未找到情节', episodes=[]
            )

        # 使用 Pydantic 的 model_dump 方法进行 EpisodicNode 序列化
        formatted_episodes = [
            # 使用 mode='json' 处理日期时间序列化
            episode.model_dump(mode='json')
            for episode in episodes
        ]

        # 直接返回 Python 列表 - MCP 将处理序列化
        return formatted_episodes
    except Exception as e:
        error_msg = str(e)
        logger.error(f'获取情节时出错: {error_msg}')
        return ErrorResponse(error=f'获取情节时出错: {error_msg}')


@mcp.tool()
async def clear_graph() -> SuccessResponse | ErrorResponse:
    """清除图记忆中的所有数据并重建索引。"""
    global graphiti_client

    if graphiti_client is None:
        return ErrorResponse(error='Graphiti 客户端未初始化')

    try:
        # 我们已经在上面检查了 graphiti_client 不为 None
        assert graphiti_client is not None

        # 使用 cast 帮助类型检查器理解 graphiti_client 不为 None
        client = cast(Graphiti, graphiti_client)

        # clear_data 已在顶部导入
        await clear_data(client.driver)
        await client.build_indices_and_constraints()
        return SuccessResponse(message='图清除成功并重建索引')
    except Exception as e:
        error_msg = str(e)
        logger.error(f'清除图时出错: {error_msg}')
        return ErrorResponse(error=f'清除图时出错: {error_msg}')


@mcp.resource('http://graphiti/status')
async def get_status() -> StatusResponse:
    """获取 Graphiti MCP 服务器和 Neo4j 连接的状态。"""
    global graphiti_client

    if graphiti_client is None:
        return StatusResponse(status='error', message='Graphiti 客户端未初始化')

    try:
        # 我们已经在上面检查了 graphiti_client 不为 None
        assert graphiti_client is not None

        # 使用 cast 帮助类型检查器理解 graphiti_client 不为 None
        client = cast(Graphiti, graphiti_client)

        # 测试数据库连接
        await client.driver.client.verify_connectivity()  # type: ignore

        return StatusResponse(
            status='ok', message='Graphiti MCP 服务器正在运行并连接到 Neo4j'
        )
    except Exception as e:
        error_msg = str(e)
        logger.error(f'检查 Neo4j 连接时出错: {error_msg}')
        return StatusResponse(
            status='error',
            message=f'Graphiti MCP 服务器正在运行但 Neo4j 连接失败: {error_msg}',
        )


async def initialize_server() -> MCPConfig:
    """解析 CLI 参数并初始化 Graphiti 服务器配置。"""
    global config

    parser = argparse.ArgumentParser(
        description='运行 Graphiti MCP 服务器，可选择 LLM 客户端'
    )
    parser.add_argument(
        '--group-id',
        help='图的命名空间。这是一个用于组织相关数据的任意字符串。'
        '如果未提供，将生成随机 UUID。',
    )
    parser.add_argument(
        '--transport',
        choices=['sse', 'stdio'],
        default='sse',
        help='用于与客户端通信的传输方式。（默认：sse）',
    )
    parser.add_argument(
        '--model', help=f'与 LLM 客户端一起使用的模型名称。（默认：{DEFAULT_LLM_MODEL}）'
    )
    parser.add_argument(
        '--small-model',
        help=f'与 LLM 客户端一起使用的小模型名称。（默认：{SMALL_LLM_MODEL}）',
    )
    parser.add_argument(
        '--temperature',
        type=float,
        help='LLM 的温度设置（0.0-2.0）。较低的值使输出更确定性。（默认：0.7）',
    )
    parser.add_argument('--destroy-graph', action='store_true', help='销毁所有 Graphiti 图')
    parser.add_argument(
        '--use-custom-entities',
        action='store_true',
        help='使用预定义的 ENTITY_TYPES 启用实体提取',
    )
    parser.add_argument(
        '--host',
        default=os.environ.get('MCP_SERVER_HOST'),
        help='绑定 MCP 服务器的主机（默认：MCP_SERVER_HOST 环境变量）',
    )

    args = parser.parse_args()

    # 从 CLI 参数和环境变量构建配置
    config = GraphitiConfig.from_cli_and_env(args)

    # 记录组 ID 配置
    if args.group_id:
        logger.info(f'使用提供的 group_id: {config.group_id}')
    else:
        logger.info(f'生成随机 group_id: {config.group_id}')

    # 记录实体提取配置
    if config.use_custom_entities:
        logger.info('使用预定义的 ENTITY_TYPES 启用实体提取')
    else:
        logger.info('实体提取已禁用（不会使用自定义实体）')

    # 初始化 Graphiti
    await initialize_graphiti()

    if args.host:
        logger.info(f'设置 MCP 服务器主机为: {args.host}')
        # 从 CLI 或环境变量设置 MCP 服务器主机
        mcp.settings.host = args.host

    # 返回 MCP 配置
    return MCPConfig.from_cli(args)


async def run_mcp_server():
    """在当前事件循环中运行 MCP 服务器。"""
    # 初始化服务器
    mcp_config = await initialize_server()

    # 在同一事件循环中使用 stdio 传输运行服务器
    logger.info(f'启动 MCP 服务器，传输方式: {mcp_config.transport}')
    if mcp_config.transport == 'stdio':
        await mcp.run_stdio_async()
    elif mcp_config.transport == 'sse':
        logger.info(
            f'在 {mcp.settings.host}:{mcp.settings.port} 上使用 SSE 传输运行 MCP 服务器'
        )
        await mcp.run_sse_async()


def main():
    """运行 Graphiti MCP 服务器的主函数。"""
    try:
        # 在单个事件循环中运行所有内容
        asyncio.run(run_mcp_server())
    except Exception as e:
        logger.error(f'初始化 Graphiti MCP 服务器时出错: {str(e)}')
        raise


if __name__ == '__main__':
    main()
