import re
import os
from docx import Document

def read_docx_content(docx_path):
    doc = Document(docx_path)
    full_text = []
    for paragraph in doc.paragraphs:
        if paragraph.text.strip():
            full_text.append(paragraph.text.strip())
    return '\n'.join(full_text)

def sanitize_filename(name: str) -> str:
    name = re.sub(r'[\r\n\t]', '', name)
    name = re.sub(r'[\\/:*?"<>|]', '_', name)
    name = re.sub(r'\s+', ' ', name)
    return name.strip()

def extract_examples(content: str) -> list:
    """
    提取文档中的例子
    支持格式: 例一、例二、例1、例2、案例一、案例二等
    """
    example_patterns = [
        r'(例[一二三四五六七八九十百]+[：:\s][^\n]+)',
        r'(例\d+[：:\s][^\n]+)',
        r'(案例[一二三四五六七八九十百]+[：:\s][^\n]+)',
        r'(案例\d+[：:\s][^\n]+)',
    ]
    
    combined_pattern = '|'.join(example_patterns)
    examples = re.split(f'({combined_pattern})', content)
    
    return examples

def split_document_to_md(document_content, output_base_dir="split_word"):
    """
    按章节分割文档，每章一个文件夹，每节一个MD文件，例子独立分割
    输出结构:
    ./split_word/
    ├── 第一章 章节名称/
    │   ├── 第一节 节名称.md
    │   ├── 第一节 节名称_例一.md
    │   ├── 第二节 节名称.md
    │   └── ...
    """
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
                        
                        subheadings = re.split(subheading_pattern, main_content)
                        
                        if len(subheadings) > 1:
                            for k in range(1, len(subheadings), 2):
                                subheading_title = subheadings[k].strip()
                                subheading_content = subheadings[k+1].strip() if k+1 < len(subheadings) else ""
                                
                                md_content += f"### {subheading_title}\n\n"
                                md_content += f"{subheading_content}\n\n"
                        else:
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
                    
                    total_sections += 1
                    print(f"  生成节: {section_filename}")
            
            total_chapters += 1
            print(f"完成章节: {chapter_name} (共 {(len(sections)-1)//2} 节)\n")
        else:
            section_filename = f"{chapter_name}.md"
            section_filepath = os.path.join(chapter_dir, section_filename)
            
            md_content = f"# {chapter_title}\n\n"
            
            subheadings = re.split(subheading_pattern, chapter_content)
            
            if len(subheadings) > 1:
                for k in range(1, len(subheadings), 2):
                    subheading_title = subheadings[k].strip()
                    subheading_content = subheadings[k+1].strip() if k+1 < len(subheadings) else ""
                    
                    md_content += f"### {subheading_title}\n\n"
                    md_content += f"{subheading_content}\n\n"
            else:
                md_content += f"{chapter_content}\n\n"
            
            with open(section_filepath, 'w', encoding='utf-8') as f:
                f.write(md_content)
            
            total_chapters += 1
            total_sections += 1
            print(f"完成章节: {chapter_name} (无分节，生成单文件)\n")
    
    print(f"=" * 50)
    print(f"处理完成！")
    print(f"  章节: {total_chapters} 个")
    print(f"  节文件: {total_sections} 个")
    print(f"  例子文件: {total_examples} 个")
    print(f"  输出目录: {output_base_dir}")
    
    return {"chapters": total_chapters, "sections": total_sections, "examples": total_examples}

def process_docx_to_split_md(docx_path, output_base_dir="split_word"):
    """
    处理docx文件并按章节分割输出为md文件
    :param docx_path: docx文件路径
    :param output_base_dir: 输出根目录，默认为 split_word
    """
    print(f"正在读取文件: {docx_path}")
    document_content = read_docx_content(docx_path)
    
    print(f"正在分割章节...\n")
    return split_document_to_md(document_content, output_base_dir)

if __name__ == "__main__":
    docx_file = "./data/船舶电气设备维修指南.docx"
    output_dir = "./split_word"
    
    if os.path.exists(docx_file):
        result = process_docx_to_split_md(docx_file, output_dir)
    else:
        print(f"文件不存在: {docx_file}")
        print("请将docx文件路径替换为实际文件路径")
