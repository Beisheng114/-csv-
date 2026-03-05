import os
import re
import argparse
import yaml
from typing import Dict, Any, Optional
from docx import Document

from llm_client import create_llm_client
from md_to_neo4j_csv import KnowledgeGraphGenerator, Config


def sanitize_filename(name: str) -> str:
    name = re.sub(r'[\r\n\t]', '', name)
    name = re.sub(r'[\\/:*?"<>|]', '_', name)
    name = re.sub(r'\s+', ' ', name)
    return name.strip()


class DocumentProcessor:
    def __init__(self, config_path: str = "config.yaml"):
        self.config = Config.from_yaml(config_path)
        self.config_path = config_path
    
    def read_docx_content(self, docx_path: str) -> str:
        doc = Document(docx_path)
        full_text = []
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                full_text.append(paragraph.text.strip())
        return '\n'.join(full_text)
    
    def split_document_to_md(
        self, 
        document_content: str, 
        output_base_dir: str = "split_word",
        split_examples: bool = True
    ) -> Dict[str, int]:
        chapter_pattern = r'(第[一二三四五六七八九十百]+章\s+[^\n]+)'
        section_pattern = r'(第[一二三四五六七八九十百]+节\s+(?!的)[^\n]+)'
        subheading_pattern = r'([一二三四五六七八九十百]+、[^\n]+|（[一二三四五六七八九十百]+）[^\n]+|\([一二三四五六七八九十百]+\)[^\n]+|\d+\.\s*[^\n]{2,30})'
        example_pattern = r'(例[一二三四五六七八九十百\d]+[：:\s][^\n]+)'
        case_pattern = r'(案例[一二三四五六七八九十百\d]+[：:\s][^\n]+)'
        
        chapters = re.split(chapter_pattern, document_content)
        
        if not os.path.exists(output_base_dir):
            os.makedirs(output_base_dir)
        
        total_chapters = 0
        total_sections = 0
        total_examples = 0
        
        for i in range(1, len(chapters), 2):
            chapter_title = chapters[i].strip()
            chapter_content = chapters[i+1].strip() if i+1 < len(chapters) else ""
            
            chapter_name = sanitize_filename(chapter_title)
            
            chapter_dir = os.path.join(output_base_dir, chapter_name)
            if not os.path.exists(chapter_dir):
                os.makedirs(chapter_dir)
            
            sections = re.split(section_pattern, chapter_content)
            
            if len(sections) > 1:
                for j in range(1, len(sections), 2):
                    section_title = sections[j].strip()
                    section_content = sections[j+1].strip() if j+1 < len(sections) else ""
                    
                    section_name = sanitize_filename(section_title)
                    
                    if split_examples:
                        examples = re.split(f'({example_pattern}|{case_pattern})', section_content)
                        
                        has_examples = len(examples) > 1 and any(
                            re.match(f'{example_pattern}|{case_pattern}', ex.strip()) 
                            for ex in examples if ex.strip()
                        )
                        
                        if has_examples:
                            main_content = ""
                            example_contents = []
                            current_example_title = None
                            current_example_content = ""
                            
                            for ex_part in examples:
                                if ex_part is None:
                                    continue
                                ex_part = ex_part.strip()
                                if not ex_part:
                                    continue
                                
                                if re.match(f'{example_pattern}|{case_pattern}', ex_part):
                                    if current_example_title and current_example_content:
                                        example_contents.append((current_example_title, current_example_content))
                                    current_example_title = ex_part
                                    current_example_content = ""
                                else:
                                    if current_example_title:
                                        current_example_content += ex_part + "\n\n"
                                    else:
                                        main_content += ex_part + "\n\n"
                            
                            if current_example_title and current_example_content:
                                example_contents.append((current_example_title, current_example_content))
                            
                            if main_content.strip():
                                section_filename = f"{section_name}.md"
                                section_filepath = os.path.join(chapter_dir, section_filename)
                                
                                md_content = f"# {chapter_title}\n\n"
                                md_content += f"## {section_title}\n\n"
                                md_content += f"{main_content}\n\n"
                                
                                with open(section_filepath, 'w', encoding='utf-8') as f:
                                    f.write(md_content)
                                
                                total_sections += 1
                                print(f"  生成节: {section_filename}")
                            
                            for ex_idx, (ex_title, ex_content) in enumerate(example_contents, 1):
                                ex_name = sanitize_filename(ex_title)
                                ex_filename = f"{section_name}_{ex_name}.md"
                                ex_filepath = os.path.join(chapter_dir, ex_filename)
                                
                                md_content = f"# {chapter_title}\n\n"
                                md_content += f"## {section_title}\n\n"
                                md_content += f"### {ex_title}\n\n"
                                md_content += ex_content
                                
                                with open(ex_filepath, 'w', encoding='utf-8') as f:
                                    f.write(md_content)
                                
                                total_examples += 1
                                print(f"    生成例子: {ex_filename}")
                            
                            if not main_content.strip():
                                total_sections += 1
                        else:
                            self._write_section_md(
                                chapter_dir, chapter_title, section_title, 
                                section_content, section_name, subheading_pattern
                            )
                            total_sections += 1
                            print(f"  生成节: {section_name}.md")
                    else:
                        self._write_section_md(
                            chapter_dir, chapter_title, section_title, 
                            section_content, section_name, subheading_pattern
                        )
                        total_sections += 1
                        print(f"  生成节: {section_name}.md")
                
                total_chapters += 1
                print(f"完成章节: {chapter_name} (共 {(len(sections)-1)//2} 节)\n")
            else:
                section_filename = f"{chapter_name}.md"
                section_filepath = os.path.join(chapter_dir, section_filename)
                
                md_content = f"# {chapter_title}\n\n"
                md_content += f"{chapter_content}\n\n"
                
                with open(section_filepath, 'w', encoding='utf-8') as f:
                    f.write(md_content)
                
                total_chapters += 1
                total_sections += 1
                print(f"完成章节: {chapter_name} (无分节，生成单文件)\n")
        
        print(f"=" * 50)
        print(f"分割完成！")
        print(f"  章节: {total_chapters} 个")
        print(f"  节文件: {total_sections} 个")
        print(f"  例子文件: {total_examples} 个")
        print(f"  输出目录: {output_base_dir}")
        
        return {
            "chapters": total_chapters, 
            "sections": total_sections, 
            "examples": total_examples
        }
    
    def _write_section_md(
        self, 
        chapter_dir: str, 
        chapter_title: str, 
        section_title: str,
        section_content: str,
        section_name: str,
        subheading_pattern: str
    ):
        section_filename = f"{section_name}.md"
        section_filepath = os.path.join(chapter_dir, section_filename)
        
        md_content = f"# {chapter_title}\n\n"
        md_content += f"## {section_title}\n\n"
        
        subheadings = re.split(subheading_pattern, section_content)
        
        if len(subheadings) > 1:
            for k in range(1, len(subheadings), 2):
                subheading_title = subheadings[k].strip()
                subheading_content = subheadings[k+1].strip() if k+1 < len(subheadings) else ""
                
                md_content += f"### {subheading_title}\n\n"
                md_content += f"{subheading_content}\n\n"
        else:
            md_content += f"{section_content}\n\n"
        
        with open(section_filepath, 'w', encoding='utf-8') as f:
            f.write(md_content)
    
    def process_docx_to_split_md(
        self, 
        docx_path: str, 
        output_base_dir: str = "split_word",
        split_examples: bool = True
    ) -> Dict[str, int]:
        print(f"正在读取文件: {docx_path}")
        document_content = self.read_docx_content(docx_path)
        
        print(f"正在分割章节...\n")
        return self.split_document_to_md(document_content, output_base_dir, split_examples)
    
    def process_docx_to_kg(
        self,
        docx_path: str,
        output_dir: str = None,
        book_name: str = "",
        split_examples: bool = True,
        provider: str = None
    ):
        temp_dir = "./temp_split_md"
        
        print(f"步骤1: 分割Word文档...")
        self.process_docx_to_split_md(docx_path, temp_dir, split_examples)
        
        print(f"\n步骤2: 生成知识图谱...")
        generator = KnowledgeGraphGenerator(self.config_path)
        
        if provider:
            print(f"使用LLM提供商: {provider}")
            generator.config.llm_provider = provider
            generator.llm_client = create_llm_client(
                provider,
                generator.config.llm_config,
                generator.config.output.get("debug_dir", "./llm_debug")
            )
        
        generator.process_directory(temp_dir, book_name)
        generator.save_to_csv(output_dir)
        
        stats = generator.get_statistics()
        print("\n处理统计:")
        for key, value in stats.items():
            print(f"  {key}: {value}")
        
        return stats
    
    def process_md_to_kg(
        self,
        md_path: str,
        output_dir: str = None,
        book_name: str = "",
        provider: str = None
    ):
        print(f"处理Markdown文件/目录: {md_path}")
        
        generator = KnowledgeGraphGenerator(self.config_path)
        
        if provider:
            print(f"使用LLM提供商: {provider}")
            generator.config.llm_provider = provider
            generator.llm_client = create_llm_client(
                provider,
                generator.config.llm_config,
                generator.config.output.get("debug_dir", "./llm_debug")
            )
        
        if os.path.isfile(md_path):
            generator.process_md_file(md_path, book_name)
        elif os.path.isdir(md_path):
            generator.process_directory(md_path, book_name)
        else:
            print(f"输入路径不存在: {md_path}")
            return None
        
        generator.save_to_csv(output_dir)
        
        stats = generator.get_statistics()
        print("\n处理统计:")
        for key, value in stats.items():
            print(f"  {key}: {value}")
        
        return stats


def list_providers():
    from llm_client import LLM_CLIENT_MAP
    print("支持的LLM提供商:")
    for provider in LLM_CLIENT_MAP.keys():
        print(f"  - {provider}")
    print("\n请在config.yaml中配置对应的API密钥环境变量")


def main():
    parser = argparse.ArgumentParser(
        description="船舶维修知识图谱生成工具 - 统一入口",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 查看支持的LLM提供商
  python run.py --list-providers

  # 分割Word文档为Markdown
  python run.py split --input document.docx --output ./split_word

  # 从Markdown生成知识图谱
  python run.py kg --input ./split_word --provider deepseek

  # 完整流程: Word -> 分割 -> 知识图谱
  python run.py full --input document.docx --book-name "船舶维修手册" --provider openai

  # 使用不同的LLM提供商
  python run.py kg --input ./split_word --provider qwen
  python run.py kg --input ./split_word --provider ollama
        """
    )
    
    parser.add_argument("--config", "-c", default="config.yaml", help="配置文件路径")
    
    subparsers = parser.add_subparsers(dest="command", help="子命令")
    
    list_parser = subparsers.add_parser("list-providers", help="列出支持的LLM提供商")
    
    split_parser = subparsers.add_parser("split", help="分割Word文档为Markdown")
    split_parser.add_argument("--input", "-i", required=True, help="Word文档路径")
    split_parser.add_argument("--output", "-o", default="./split_word", help="输出目录")
    split_parser.add_argument("--no-split-examples", action="store_true", help="不单独分割例子")
    
    kg_parser = subparsers.add_parser("kg", help="从Markdown生成知识图谱")
    kg_parser.add_argument("--input", "-i", required=True, help="Markdown文件或目录路径")
    kg_parser.add_argument("--output", "-o", help="输出目录")
    kg_parser.add_argument("--book-name", "-b", default="", help="书籍名称")
    kg_parser.add_argument("--provider", "-p", help="LLM提供商 (覆盖配置文件)")
    
    full_parser = subparsers.add_parser("full", help="完整流程: Word -> 分割 -> 知识图谱")
    full_parser.add_argument("--input", "-i", required=True, help="Word文档路径")
    full_parser.add_argument("--output", "-o", help="输出目录")
    full_parser.add_argument("--book-name", "-b", default="", help="书籍名称")
    full_parser.add_argument("--provider", "-p", help="LLM提供商 (覆盖配置文件)")
    full_parser.add_argument("--no-split-examples", action="store_true", help="不单独分割例子")
    
    args = parser.parse_args()
    
    if args.command == "list-providers" or args.command is None:
        list_providers()
        return
    
    processor = DocumentProcessor(args.config)
    
    if args.command == "split":
        processor.process_docx_to_split_md(
            args.input, 
            args.output, 
            split_examples=not args.no_split_examples
        )
    
    elif args.command == "kg":
        processor.process_md_to_kg(
            args.input,
            args.output,
            args.book_name,
            args.provider
        )
    
    elif args.command == "full":
        processor.process_docx_to_kg(
            args.input,
            args.output,
            args.book_name,
            split_examples=not args.no_split_examples,
            provider=args.provider
        )


if __name__ == "__main__":
    main()
