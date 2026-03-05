import os
import re
import json
import time
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
from openai import OpenAI


@dataclass
class LLMConfig:
    provider: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    model: str = ""
    max_tokens: int = 8192
    temperature: float = 0.1
    max_retries: int = 3
    timeout: int = 60
    api_version: Optional[str] = None
    deployment_name: Optional[str] = None


class BaseLLMClient(ABC):
    def __init__(self, config: LLMConfig, debug_dir: str = "./llm_debug"):
        self.config = config
        self.debug_dir = debug_dir
        self.call_counter = 0
        
        if not os.path.exists(debug_dir):
            os.makedirs(debug_dir)
    
    def _save_debug_file(self, filename: str, content: str, source_id: str):
        filepath = os.path.join(self.debug_dir, f"{source_id}_{filename}")
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"调试文件已保存: {filepath}")
    
    def _repair_truncated_json(self, json_str: str) -> str:
        repaired = json_str
        
        if repaired.count('"') % 2 == 1:
            last_quote_pos = repaired.rfind('"')
            if last_quote_pos > 0:
                repaired = repaired[:last_quote_pos] + '"' + repaired[last_quote_pos+1:]
        
        open_braces = repaired.count('{') - repaired.count('}')
        open_brackets = repaired.count('[') - repaired.count(']')
        
        last_open_brace = repaired.rfind('{')
        last_open_bracket = repaired.rfind('[')
        last_struct_pos = max(last_open_brace, last_open_bracket)
        
        if last_struct_pos > 0:
            truncated_part = repaired[last_struct_pos:]
            if truncated_part.count('{') > truncated_part.count('}'):
                repaired = repaired[:last_struct_pos].rstrip(',\n\r\t ')
        
        for _ in range(open_brackets):
            repaired += ']'
        for _ in range(open_braces):
            repaired += '}'
        
        return repaired
    
    def _parse_json_response(self, content: str, source_id: str, attempt: int) -> Dict[str, Any]:
        json_match = re.search(r'```json\s*([\s\S]*?)\s*```', content)
        if json_match:
            content = json_match.group(1)
        elif '```' in content:
            content = re.sub(r'```\w*\n?', '', content)
        
        self._save_debug_file(f"cleaned_json_{self.call_counter}_attempt{attempt+1}.txt", content, source_id)
        
        return json.loads(content)
    
    @abstractmethod
    def call(self, prompt: str, source_id: str) -> Dict[str, Any]:
        pass
    
    def _get_empty_result(self, source_id: str) -> Dict[str, Any]:
        return {
            "entities": {
                "EquipmentCategory": [],
                "Equipment": [],
                "Component": [],
                "Fault": [],
                "FaultPhenomenon": [],
                "FaultReason": [],
                "MaintenanceAction": [],
                "SafetyNotice": [],
                "KnowledgeSource": []
            },
            "relations": []
        }


class OpenAICompatibleClient(BaseLLMClient):
    def __init__(self, config: LLMConfig, debug_dir: str = "./llm_debug"):
        super().__init__(config, debug_dir)
        
        api_key = config.api_key or ""
        if api_key.startswith("${") and api_key.endswith("}"):
            env_var = api_key[2:-1]
            api_key = os.getenv(env_var, "")
        
        if not api_key and config.provider != "ollama":
            raise ValueError(f"未找到 {config.provider} 的API密钥，请设置环境变量或传入api_key参数")
        
        self.client = OpenAI(
            api_key=api_key or "ollama",
            base_url=config.base_url
        )
    
    def call(self, prompt: str, source_id: str) -> Dict[str, Any]:
        self.call_counter += 1
        self._save_debug_file(f"prompt_{self.call_counter}.txt", prompt, source_id)
        
        for attempt in range(self.config.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.config.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens
                )
                
                raw_content = response.choices[0].message.content.strip()
                finish_reason = response.choices[0].finish_reason
                
                self._save_debug_file(f"raw_response_{self.call_counter}_attempt{attempt+1}.txt", raw_content, source_id)
                
                if finish_reason == "length":
                    print(f"警告: 响应被截断 (max_tokens不足)，尝试修复JSON...")
                    raw_content = self._repair_truncated_json(raw_content)
                    self._save_debug_file(f"repaired_json_{self.call_counter}_attempt{attempt+1}.txt", raw_content, source_id)
                
                result = self._parse_json_response(raw_content, source_id, attempt)
                self._save_debug_file(f"parsed_result_{self.call_counter}.json", json.dumps(result, ensure_ascii=False, indent=2), source_id)
                
                return result
                
            except json.JSONDecodeError as e:
                print(f"JSON解析失败 (尝试 {attempt + 1}/{self.config.max_retries}): {e}")
                self._save_debug_file(f"json_error_{self.call_counter}_attempt{attempt+1}.txt", 
                    f"错误: {e}\n\n原始内容:\n{raw_content if 'raw_content' in dir() else 'N/A'}", source_id)
                if attempt == self.config.max_retries - 1:
                    return self._get_empty_result(source_id)
            except Exception as e:
                print(f"API调用失败 (尝试 {attempt + 1}/{self.config.max_retries}): {e}")
                if attempt == self.config.max_retries - 1:
                    return self._get_empty_result(source_id)
                time.sleep(2)
        
        return self._get_empty_result(source_id)


class DeepseekClient(OpenAICompatibleClient):
    pass


class OpenAIClient(OpenAICompatibleClient):
    pass


class ZhipuClient(OpenAICompatibleClient):
    pass


class QwenClient(OpenAICompatibleClient):
    pass


class OllamaClient(OpenAICompatibleClient):
    pass


class AzureOpenAIClient(BaseLLMClient):
    def __init__(self, config: LLMConfig, debug_dir: str = "./llm_debug"):
        super().__init__(config, debug_dir)
        
        api_key = config.api_key or ""
        if api_key.startswith("${") and api_key.endswith("}"):
            env_var = api_key[2:-1]
            api_key = os.getenv(env_var, "")
        
        base_url = config.base_url or ""
        if base_url.startswith("${") and base_url.endswith("}"):
            env_var = base_url[2:-1]
            base_url = os.getenv(env_var, "")
        
        if not api_key:
            raise ValueError("未找到 Azure OpenAI 的API密钥")
        
        self.client = OpenAI(
            api_key=api_key,
            base_url=f"{base_url}/openai/deployments/{config.deployment_name}",
            default_query={"api-version": config.api_version or "2024-02-15-preview"}
        )
        self.deployment_name = config.deployment_name
    
    def call(self, prompt: str, source_id: str) -> Dict[str, Any]:
        self.call_counter += 1
        self._save_debug_file(f"prompt_{self.call_counter}.txt", prompt, source_id)
        
        for attempt in range(self.config.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.deployment_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens
                )
                
                raw_content = response.choices[0].message.content.strip()
                finish_reason = response.choices[0].finish_reason
                
                self._save_debug_file(f"raw_response_{self.call_counter}_attempt{attempt+1}.txt", raw_content, source_id)
                
                if finish_reason == "length":
                    print(f"警告: 响应被截断 (max_tokens不足)，尝试修复JSON...")
                    raw_content = self._repair_truncated_json(raw_content)
                    self._save_debug_file(f"repaired_json_{self.call_counter}_attempt{attempt+1}.txt", raw_content, source_id)
                
                result = self._parse_json_response(raw_content, source_id, attempt)
                self._save_debug_file(f"parsed_result_{self.call_counter}.json", json.dumps(result, ensure_ascii=False, indent=2), source_id)
                
                return result
                
            except json.JSONDecodeError as e:
                print(f"JSON解析失败 (尝试 {attempt + 1}/{self.config.max_retries}): {e}")
                if attempt == self.config.max_retries - 1:
                    return self._get_empty_result(source_id)
            except Exception as e:
                print(f"API调用失败 (尝试 {attempt + 1}/{self.config.max_retries}): {e}")
                if attempt == self.config.max_retries - 1:
                    return self._get_empty_result(source_id)
                time.sleep(2)
        
        return self._get_empty_result(source_id)


LLM_CLIENT_MAP = {
    "deepseek": DeepseekClient,
    "openai": OpenAIClient,
    "azure_openai": AzureOpenAIClient,
    "zhipu": ZhipuClient,
    "qwen": QwenClient,
    "ollama": OllamaClient,
}


def create_llm_client(provider: str, config: Dict[str, Any], debug_dir: str = "./llm_debug") -> BaseLLMClient:
    if provider not in LLM_CLIENT_MAP:
        raise ValueError(f"不支持的LLM提供商: {provider}。支持的提供商: {list(LLM_CLIENT_MAP.keys())}")
    
    llm_config = LLMConfig(
        provider=provider,
        api_key=config.get("api_key"),
        base_url=config.get("base_url"),
        model=config.get("model", ""),
        max_tokens=config.get("max_tokens", 8192),
        temperature=config.get("temperature", 0.1),
        max_retries=config.get("max_retries", 3),
        timeout=config.get("timeout", 60),
        api_version=config.get("api_version"),
        deployment_name=config.get("deployment_name"),
    )
    
    return LLM_CLIENT_MAP[provider](llm_config, debug_dir)
