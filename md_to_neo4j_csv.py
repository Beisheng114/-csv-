import os
import re
import csv
import json
import time
import glob
import yaml
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from tqdm import tqdm

from llm_client import create_llm_client, BaseLLMClient


@dataclass
class Config:
    llm_provider: str
    llm_config: Dict[str, Any]
    entity_id_prefixes: Dict[str, str]
    entity_attributes: Dict[str, List[str]]
    relation_types: List[Dict[str, str]]
    document_splitter: Dict[str, Any]
    processing: Dict[str, Any]
    output: Dict[str, Any]
    
    @classmethod
    def from_yaml(cls, config_path: str = "config.yaml") -> "Config":
        with open(config_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        
        llm_section = data.get("llm", {})
        provider = llm_section.get("current_provider", "deepseek")
        providers = llm_section.get("providers", {})
        llm_config = providers.get(provider, {})
        
        return cls(
            llm_provider=provider,
            llm_config=llm_config,
            entity_id_prefixes=data.get("entity_id_prefixes", {}),
            entity_attributes=data.get("entity_attributes", {}),
            relation_types=data.get("relation_types", []),
            document_splitter=data.get("document_splitter", {}),
            processing=data.get("processing", {}),
            output=data.get("output", {})
        )


@dataclass
class SemanticChunk:
    content: str
    start_pos: int
    end_pos: int
    headers: List[str]
    overlap_context: str = ""


class SemanticTextSplitter:
    def __init__(
        self,
        max_chunk_size: int = 3000,
        min_chunk_size: int = 500,
        overlap_size: int = 200,
        header_patterns: Optional[List[str]] = None
    ):
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.overlap_size = overlap_size
        self.header_patterns = header_patterns or [
            r'^#{1,6}\s+.+$',
            r'^第[一二三四五六七八九十]+[章节]\s+.+$',
            r'^[一二三四五六七八九十]+、.+$',
            r'^\d+\.\s+.+$',
        ]
    
    def _find_headers(self, content: str) -> List[Tuple[int, str, int]]:
        headers = []
        lines = content.split('\n')
        pos = 0
        
        for line in lines:
            for pattern in self.header_patterns:
                if re.match(pattern, line.strip()):
                    level = self._get_header_level(line.strip())
                    headers.append((pos, line.strip(), level))
                    break
            pos += len(line) + 1
        
        return headers
    
    def _get_header_level(self, header: str) -> int:
        if header.startswith('#'):
            return header.count('#')
        if re.match(r'^第[一二三四五六七八九十]+章', header):
            return 1
        if re.match(r'^第[一二三四五六七八九十]+节', header):
            return 2
        if re.match(r'^[一二三四五六七八九十]+、', header):
            return 3
        if re.match(r'^\d+\.', header):
            return 4
        return 5
    
    def _get_header_context(self, headers: List[Tuple[int, str, int]], pos: int) -> List[str]:
        context = []
        for h_pos, h_text, h_level in headers:
            if h_pos < pos:
                while len(context) >= h_level:
                    context.pop()
                context.append(h_text)
        return context
    
    def _split_by_headers(self, content: str, headers: List[Tuple[int, str, str]]) -> List[Tuple[str, List[str]]]:
        if not headers:
            return [(content, [])]
        
        sections = []
        for i, (pos, text, level) in enumerate(headers):
            start = pos
            end = headers[i + 1][0] if i + 1 < len(headers) else len(content)
            section_content = content[start:end].strip()
            context = self._get_header_context(headers, pos)
            sections.append((section_content, context))
        
        return sections
    
    def _merge_small_sections(self, sections: List[Tuple[str, List[str]]]) -> List[Tuple[str, List[str]]]:
        if not sections:
            return []
        
        merged = []
        current_content = ""
        current_headers = []
        
        for content, headers in sections:
            if len(current_content) + len(content) <= self.max_chunk_size:
                if not current_content:
                    current_headers = headers
                current_content += "\n\n" + content if current_content else content
            else:
                if current_content:
                    merged.append((current_content.strip(), current_headers))
                current_content = content
                current_headers = headers
        
        if current_content.strip():
            merged.append((current_content.strip(), current_headers))
        
        return merged
    
    def _add_overlap(self, content: str, prev_content: str = "") -> str:
        if not prev_content or self.overlap_size <= 0:
            return content
        
        overlap_text = prev_content[-self.overlap_size:]
        if overlap_text and not content.startswith(overlap_text):
            return overlap_text + "\n---\n" + content
        return content
    
    def split_text(self, content: str) -> List[SemanticChunk]:
        headers = self._find_headers(content)
        
        if not headers:
            return self._split_by_size(content)
        
        sections = self._split_by_headers(content, headers)
        merged_sections = self._merge_small_sections(sections)
        
        chunks = []
        prev_content = ""
        
        for i, (section_content, section_headers) in enumerate(merged_sections):
            if len(section_content) > self.max_chunk_size:
                sub_chunks = self._split_large_section(section_content, section_headers)
                for sub_content, sub_headers in sub_chunks:
                    overlap_context = self._get_overlap_text(prev_content)
                    chunks.append(SemanticChunk(
                        content=sub_content,
                        start_pos=0,
                        end_pos=len(sub_content),
                        headers=sub_headers,
                        overlap_context=overlap_context
                    ))
                    prev_content = sub_content
            else:
                overlap_context = self._get_overlap_text(prev_content)
                chunks.append(SemanticChunk(
                    content=section_content,
                    start_pos=0,
                    end_pos=len(section_content),
                    headers=section_headers,
                    overlap_context=overlap_context
                ))
                prev_content = section_content
        
        return chunks
    
    def _split_by_size(self, content: str) -> List[SemanticChunk]:
        chunks = []
        lines = content.split('\n')
        current_chunk = ""
        
        for line in lines:
            if len(current_chunk) + len(line) + 1 > self.max_chunk_size and current_chunk:
                overlap = self._get_overlap_text(current_chunk)
                chunks.append(SemanticChunk(
                    content=current_chunk.strip(),
                    start_pos=0,
                    end_pos=len(current_chunk),
                    headers=[],
                    overlap_context=overlap if chunks else ""
                ))
                current_chunk = line
            else:
                current_chunk += "\n" + line if current_chunk else line
        
        if current_chunk.strip():
            overlap = self._get_overlap_text(chunks[-1].content) if chunks else ""
            chunks.append(SemanticChunk(
                content=current_chunk.strip(),
                start_pos=0,
                end_pos=len(current_chunk),
                headers=[],
                overlap_context=overlap
            ))
        
        return chunks
    
    def _split_large_section(self, content: str, headers: List[str]) -> List[Tuple[str, List[str]]]:
        paragraphs = re.split(r'\n\s*\n', content)
        chunks = []
        current_chunk = ""
        
        for para in paragraphs:
            if len(current_chunk) + len(para) + 2 > self.max_chunk_size and current_chunk:
                chunks.append((current_chunk.strip(), headers))
                current_chunk = para
            else:
                current_chunk += "\n\n" + para if current_chunk else para
        
        if current_chunk.strip():
            chunks.append((current_chunk.strip(), headers))
        
        return chunks
    
    def _get_overlap_text(self, prev_content: str) -> str:
        if not prev_content or self.overlap_size <= 0:
            return ""
        
        sentences = re.split(r'[。！？\n]', prev_content[-self.overlap_size * 2:])
        if len(sentences) > 1:
            return '。'.join(sentences[1:]).strip()[:self.overlap_size]
        return prev_content[-self.overlap_size:]


@dataclass
class IDGenerator:
    counters: Dict[str, int] = field(default_factory=dict)
    prefixes: Dict[str, str] = field(default_factory=dict)
    
    def __init__(self, prefixes: Dict[str, str]):
        self.counters = {}
        self.prefixes = prefixes
    
    def generate_id(self, entity_type: str) -> str:
        prefix = self.prefixes.get(entity_type, "XX")
        if prefix not in self.counters:
            self.counters[prefix] = 0
        self.counters[prefix] += 1
        return f"{prefix}{self.counters[prefix]:06d}"


@dataclass
class EntityRecord:
    entity_type: str
    properties: Dict[str, Any]


@dataclass
class RelationRecord:
    from_entity: str
    from_id: str
    relation_type: str
    to_entity: str
    to_id: str


class KnowledgeGraphGenerator:
    def __init__(self, config_path: str = "config.yaml"):
        self.config = Config.from_yaml(config_path)
        self.llm_client = create_llm_client(
            self.config.llm_provider,
            self.config.llm_config,
            self.config.output.get("debug_dir", "./llm_debug")
        )
        self.id_generator = IDGenerator(self.config.entity_id_prefixes)
        self.splitter = SemanticTextSplitter(
            max_chunk_size=self.config.document_splitter.get("max_chunk_size", 3000),
            min_chunk_size=self.config.document_splitter.get("min_chunk_size", 500),
            overlap_size=self.config.document_splitter.get("overlap_size", 200),
            header_patterns=self.config.document_splitter.get("header_patterns")
        )
        
        self.entities: Dict[str, List[Dict[str, Any]]] = {k: [] for k in self.config.entity_attributes.keys()}
        self.relations: List[Dict[str, str]] = []
        self.entity_name_to_id: Dict[str, Dict[str, str]] = {k: {} for k in self.config.entity_attributes.keys()}
    
    def _build_extraction_prompt(self, md_content: str, source_id: str, chapter_info: Dict[str, str] = None) -> str:
        chapter_info = chapter_info or {}
        chapter = chapter_info.get("chapter", "")
        section = chapter_info.get("section", "")
        name = chapter_info.get("name", "")
        
        chapter_hint = ""
        if chapter or section or name:
            chapter_hint = f"""
【文档位置信息】
- 书籍名称: {name}
- 章节: {chapter}
- 节: {section}
"""
        
        return f'''你是一个xxxx知识图谱构建专家。请从以下Markdown文档中提取实体和关系信息。
{chapter_hint}
【文档内容】
{md_content}
【知识来源ID】
{source_id}

【实体类型定义】
”“”“”“””“”“


9. KnowledgeSource（知识来源）
   - source_id: 来源ID（使用提供的source_id）
   - name: 书籍或文档名称
   - type: 手册/标准/专家经验
   - chapter: 章节名称（如"第一章"）
   - section: 节名称（如"第一节"）
   - reliability: 可信度（高/中/低）

【关系类型】


【输出要求】
1. 严格按照JSON格式输出，不要添加任何其他文字
2. 如果文档中缺少某些实体类型，该类型返回空数组
3. ID字段（如equipment_id、component_id等）留空，由系统自动生成
4. 关系中的实体引用使用实体名称而非ID
5. KnowledgeSource的name、chapter、section请使用【文档位置信息】中提供的值

【输出JSON格式】
```json
{{
  "entities": {{
    "xxxxxx": [
      {{"name": "xxxx", "description": "xxxxxxxxxxx"}}
    ],
    "xxxxxx": [
      {{"name": "xxxx", "description": "xxxxxxxxxxx"}}
    ],"xxxxxx": [
      {{"name": "xxxx", "description": "xxxxxxxxxxx"}}
    ],"xxxxxx": [
      {{"name": "xxxx", "description": "xxxxxxxxxxx"}}
    ],
    "KnowledgeSource": [
      {{"name": "知识来源", "type": "手册", "chapter": "第一章", "section": "第一节", "reliability": "高"}}
    ]
  }},
  "relations": [
  ]
}}
```

请开始提取：'''
    
    def extract_entities(self, md_content: str, source_id: str, chapter_info: Dict[str, str] = None) -> Dict[str, Any]:
        prompt = self._build_extraction_prompt(md_content, source_id, chapter_info)
        return self.llm_client.call(prompt, source_id)
    
    def _process_entity(self, entity_type: str, entity_data: Dict[str, Any], source_id: str) -> str:
        entity_id = self.id_generator.generate_id(entity_type)
        
        id_field_map = {
            """
            自行添加
            """
        }
        
        id_field = id_field_map.get(entity_type, "id")
        if id_field != "source_id":
            entity_data[id_field] = entity_id
        
        entity_data["source_id"] = source_id
        
        name = entity_data.get("name") or entity_data.get("cause_name") or entity_data.get("description", "")
        if name:
            self.entity_name_to_id[entity_type][name] = entity_id
        
        self.entities[entity_type].append(entity_data)
        
        return entity_id
    
    def _process_relation(self, relation_data: Dict[str, str]):
        from_type = relation_data.get("from_type")
        from_name = relation_data.get("from_name")
        relation = relation_data.get("relation")
        to_type = relation_data.get("to_type")
        to_name = relation_data.get("to_name")
        
        from_id = self.entity_name_to_id.get(from_type, {}).get(from_name, "")
        to_id = self.entity_name_to_id.get(to_type, {}).get(to_name, "")
        
        if from_id and to_id:
            self.relations.append({
                "from_entity": from_type,
                "from_id": from_id,
                "relation_type": relation,
                "to_entity": to_type,
                "to_id": to_id
            })
    
    def process_chunk(self, chunk: SemanticChunk, source_id: str, chapter_info: Dict[str, str] = None):
        result = self.extract_entities(chunk.content, source_id, chapter_info)
        
        entities = result.get("entities", {})
        relations = result.get("relations", [])
        
        for entity_type, entity_list in entities.items():
            if entity_type in self.entities:
                for entity_data in entity_list:
                    self._process_entity(entity_type, entity_data, source_id)
        
        for relation_data in relations:
            self._process_relation(relation_data)
    
    def process_md_file(self, md_path: str, book_name: str = ""):
        with open(md_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        source_id = self.id_generator.generate_id("KnowledgeSource")
        
        chapter_info = {"name": book_name}
        
        chapter_match = re.search(r'^#\s+(.+)$', content, re.MULTILINE)
        if chapter_match:
            chapter_info["chapter"] = chapter_match.group(1).strip()
        
        section_match = re.search(r'^##\s+(.+)$', content, re.MULTILINE)
        if section_match:
            chapter_info["section"] = section_match.group(1).strip()
        
        chunks = self.splitter.split_text(content)
        
        print(f"处理文件: {md_path} (共 {len(chunks)} 个分块)")
        
        for i, chunk in enumerate(chunks):
            chunk_source_id = f"{source_id}_{i+1}"
            self.process_chunk(chunk, chunk_source_id, chapter_info)
            
            delay = self.config.processing.get("delay_between_requests", 2)
            if i < len(chunks) - 1:
                time.sleep(delay)
    
    def process_directory(self, directory: str, book_name: str = ""):
        md_files = glob.glob(os.path.join(directory, "**/*.md"), recursive=True)
        
        if not md_files:
            print(f"未找到Markdown文件: {directory}")
            return
        
        print(f"找到 {len(md_files)} 个Markdown文件")
        
        for md_file in tqdm(md_files, desc="处理文件"):
            self.process_md_file(md_file, book_name)
    
    def save_to_csv(self, output_dir: str = None):
        output_dir = output_dir or self.config.output.get("directory", "./kg_output")
        
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        for entity_type, entity_list in self.entities.items():
            if not entity_list:
                continue
            
            attributes = self.config.entity_attributes.get(entity_type, [])
            if not attributes:
                continue
            
            filename = f"{entity_type.lower()}s.csv"
            filepath = os.path.join(output_dir, filename)
            
            with open(filepath, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=attributes, extrasaction='ignore')
                writer.writeheader()
                writer.writerows(entity_list)
            
            print(f"保存实体: {filepath} ({len(entity_list)} 条记录)")
        
        if self.relations:
            relations_file = os.path.join(output_dir, "relationships.csv")
            with open(relations_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=["from_entity", "from_id", "relation_type", "to_entity", "to_id"])
                writer.writeheader()
                writer.writerows(self.relations)
            print(f"保存关系: {relations_file} ({len(self.relations)} 条记录)")
        
        self._generate_neo4j_import_script(output_dir)
    
    def _generate_neo4j_import_script(self, output_dir: str):
        script_path = os.path.join(output_dir, "neo4j_import.cypher")
        
        with open(script_path, 'w', encoding='utf-8') as f:
            f.write("// Neo4j 导入脚本\n")
            f.write("// 使用方法: 在Neo4j Browser中执行此脚本\n\n")
            
            for entity_type, entity_list in self.entities.items():
                if not entity_list:
                    continue
                
                attributes = self.config.entity_attributes.get(entity_type, [])
                if not attributes:
                    continue
                
                filename = f"{entity_type.lower()}s.csv"
                
                f.write(f"// 导入 {entity_type}\n")
                f.write(f"LOAD CSV WITH HEADERS FROM 'file:///{filename}' AS row\n")
                f.write(f"CREATE (:{entity_type} {{\n")
                
                props = []
                for attr in attributes:
                    props.append(f"  {attr}: row.{attr}")
                f.write(",\n".join(props))
                f.write("\n});\n\n")
            
            f.write("// 创建关系\n")
            f.write("LOAD CSV WITH HEADERS FROM 'file:///relationships.csv' AS row\n")
            f.write("MATCH (from {id: row.from_id})\n")
            f.write("MATCH (to {id: row.to_id})\n")
            f.write("CREATE (from)-[:RELATES_TO]->(to);\n")
        
        print(f"生成Neo4j导入脚本: {script_path}")
    
    def get_statistics(self) -> Dict[str, int]:
        stats = {
            "total_entities": sum(len(v) for v in self.entities.values()),
            "total_relations": len(self.relations),
        }
        for entity_type, entity_list in self.entities.items():
            stats[f"{entity_type}_count"] = len(entity_list)
        return stats


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="知识图谱生成器")
    parser.add_argument("--config", "-c", default="config.yaml", help="配置文件路径")
    parser.add_argument("--input", "-i", required=True, help="输入文件或目录路径")
    parser.add_argument("--output", "-o", help="输出目录")
    parser.add_argument("--book-name", "-b", default="", help="书籍名称")
    parser.add_argument("--provider", "-p", help="临时指定LLM提供商")
    
    args = parser.parse_args()
    
    generator = KnowledgeGraphGenerator(args.config)
    
    if args.provider:
        print(f"切换LLM提供商: {args.provider}")
        generator.config.llm_provider = args.provider
        generator.llm_client = create_llm_client(
            args.provider,
            generator.config.llm_config,
            generator.config.output.get("debug_dir", "./llm_debug")
        )
    
    if os.path.isfile(args.input):
        generator.process_md_file(args.input, args.book_name)
    elif os.path.isdir(args.input):
        generator.process_directory(args.input, args.book_name)
    else:
        print(f"输入路径不存在: {args.input}")
        return
    
    generator.save_to_csv(args.output)
    
    stats = generator.get_statistics()
    print("\n处理统计:")
    for key, value in stats.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
