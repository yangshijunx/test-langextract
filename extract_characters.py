"""Extract characters and their aliases from Chinese novels.

This script uses langextract with a custom OpenAI-compatible provider
to extract character names and their aliases from novel text files.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import langextract as lx
from langextract.data import ExampleData, Extraction

# Import custom provider
from custom_provider import (
    OpenAICompatibleLanguageModel,
    create_default_provider,
    create_deepseek_provider,
    create_kimi_provider,
    create_qwen_provider,
)

# Enable debug logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Define extraction prompt for Chinese novels
CHARACTER_PROMPT = """从小说文本中提取所有角色及其别名。

提取规则：
1. 按照文本中出现的顺序提取角色
2. 使用原文中的确切名称，不要改写或总结
3. 不要重复提取同一角色
4. 为每个角色添加有意义的属性

角色类别说明：
- 主要角色：小说的主要人物
- 次要角色：配角或偶尔出现的人物
- 提及角色：仅在对话或叙述中提到但未出场的人物

别名说明：
- 包括昵称、称号、官职、尊称等
- 必须是原文中明确使用的称呼

属性说明：
- gender: 性别（男/女/未知）
- title: 称号或身份（如：总裁、医生、老师等）
- aliases: 别名列表（用分号分隔）
- description: 简短描述（根据文本推断）
"""

# Example for character extraction
# Note: Each extraction_text should appear only once in the example text
CHARACTER_EXAMPLES = [
    ExampleData(
        text="""结婚的第六年，江临川娇养了一个漂亮娇怯的女大学生。

汀汀似笑非笑地扭头看他，"如烟…她的腿受了伤，还到处乱跑。"

乔如烟穿着一身白裙，就这么清新又独立地站了出来。""",
        extractions=[
            Extraction(
                extraction_class="主要角色",
                extraction_text="江临川",
                attributes={
                    "gender": "男",
                    "title": "丈夫/总裁",
                    "aliases": "江总;老公",
                    "description": "男主角，已婚"
                }
            ),
            Extraction(
                extraction_class="主要角色",
                extraction_text="汀汀",
                attributes={
                    "gender": "女",
                    "title": "妻子/编剧",
                    "aliases": "我;太太",
                    "description": "女主角，职业编剧"
                }
            ),
            Extraction(
                extraction_class="主要角色",
                extraction_text="乔如烟",
                attributes={
                    "gender": "女",
                    "title": "女大学生/舞者",
                    "aliases": "如烟;那个女人",
                    "description": "女大学生，舞者"
                }
            ),
        ]
    ),
]


def create_provider(
    provider_name: str = "default",
    model_id: str | None = None,
    api_key: str | None = None,
) -> OpenAICompatibleLanguageModel:
    """Create a custom provider instance.

    Args:
        provider_name: Provider name ("default", "deepseek", "kimi", "qwen", or "custom").
        model_id: Model ID to use.
        api_key: API key for authentication.

    Returns:
        Configured provider instance.
    """
    # Default provider - uses configured llm.xk-devops.com endpoint
    if provider_name == "default":
        return create_default_provider(model_id=model_id, api_key=api_key)

    # Get API key from environment if not provided
    if api_key is None:
        env_key_map = {
            "deepseek": "DEEPSEEK_API_KEY",
            "kimi": "KIMI_API_KEY",
            "qwen": "QWEN_API_KEY",
        }
        api_key = os.getenv(env_key_map.get(provider_name, "OPENAI_API_KEY"))

    if api_key is None:
        raise ValueError(
            f"API key not provided. Set {env_key_map.get(provider_name, 'OPENAI_API_KEY')} "
            "environment variable or pass api_key parameter."
        )

    # Create provider based on name
    if provider_name == "deepseek":
        model_id = model_id or "deepseek-chat"
        return create_deepseek_provider(model_id=model_id, api_key=api_key)
    elif provider_name == "kimi":
        model_id = model_id or "moonshot-v1-8k"
        return create_kimi_provider(model_id=model_id, api_key=api_key)
    elif provider_name == "qwen":
        model_id = model_id or "qwen-plus"
        return create_qwen_provider(model_id=model_id, api_key=api_key)
    else:
        # Custom provider
        if model_id is None:
            raise ValueError("model_id is required for custom provider")
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        return OpenAICompatibleLanguageModel(
            model_id=model_id,
            base_url=base_url,
            api_key=api_key,
        )


def extract_from_novel(
    text: str,
    provider: OpenAICompatibleLanguageModel,
    extraction_passes: int = 2,
) -> dict[str, Any]:
    """Extract characters from a novel text.

    Args:
        text: The novel text to process.
        provider: The language model provider to use.
        extraction_passes: Number of extraction passes for better recall.

    Returns:
        Dictionary with extraction results.
    """
    logger.info(f"[Extract] Starting extraction: text_len={len(text)}, passes={extraction_passes}")
    logger.info(f"[Extract] Provider: model={provider._model}, base_url={provider._base_url}")

    result = lx.extract(
        text_or_documents=text,
        prompt_description=CHARACTER_PROMPT,
        examples=CHARACTER_EXAMPLES,
        model=provider,
        extraction_passes=extraction_passes,
        max_workers=10,
        max_char_buffer=2000,
        fence_output=True,  # Enable fence output for JSON in markdown code blocks
        use_schema_constraints=False,
    )

    logger.info(f"[Extract] Completed: {len(result.extractions)} extractions")
    return result


def process_novel_file(
    file_path: str | Path,
    provider: OpenAICompatibleLanguageModel,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Process a single novel file.

    Args:
        file_path: Path to the novel file.
        provider: The language model provider to use.
        output_dir: Directory to save results. Defaults to current directory.

    Returns:
        Dictionary with extraction results.
    """
    file_path = Path(file_path)
    print(f"\n{'='*60}")
    print(f"Processing: {file_path.name}")
    print(f"{'='*60}")

    # Read novel text
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()

    print(f"Text length: {len(text)} characters")

    # Extract characters
    result = extract_from_novel(text, provider)

    # Print summary
    print(f"\nExtractions: {len(result.extractions)}")

    # Group by character class
    characters_by_class: dict[str, list[Extraction]] = {}
    for ext in result.extractions:
        cls = ext.extraction_class
        if cls not in characters_by_class:
            characters_by_class[cls] = []
        characters_by_class[cls].append(ext)

    for cls, extractions in characters_by_class.items():
        print(f"\n{cls}: {len(extractions)}")
        for ext in extractions[:10]:  # Show first 10
            print(f"  - {ext.extraction_text}")
            if ext.attributes.get("aliases"):
                print(f"    别名: {ext.attributes['aliases']}")
        if len(extractions) > 10:
            print(f"  ... 还有 {len(extractions) - 10} 个")

    # Save results
    if output_dir is None:
        output_dir = Path(__file__).parent / "results"
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    # Save as JSONL for visualization
    jsonl_filename = f"{file_path.stem}_characters.jsonl"
    lx.io.save_annotated_documents([result], output_name=jsonl_filename, output_dir=str(output_dir))
    output_file = output_dir / jsonl_filename
    print(f"\nResults saved to: {output_file}")

    # Save as JSON for easier reading
    json_file = output_dir / f"{file_path.stem}_characters.json"
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(result.to_dict(), f, ensure_ascii=False, indent=2)
    print(f"JSON saved to: {json_file}")

    return result.to_dict()


def process_xiaoshuo_directory(
    xiaoshuo_dir: str | Path,
    provider_name: str = "deepseek",
    model_id: str | None = None,
    api_key: str | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Process all novel files in the xiaoshuo directory.

    Args:
        xiaoshuo_dir: Path to the xiaoshuo directory.
        provider_name: Name of the provider to use.
        model_id: Model ID to use.
        api_key: API key for authentication.
        output_dir: Directory to save results.

    Returns:
        Dictionary mapping file names to extraction results.
    """
    xiaoshuo_dir = Path(xiaoshuo_dir)
    if not xiaoshuo_dir.exists():
        raise FileNotFoundError(f"Directory not found: {xiaoshuo_dir}")

    # Create provider
    provider = create_provider(provider_name, model_id, api_key)
    print(f"Using provider: {provider_name}")
    print(f"Model: {provider._model}")

    # Process all .txt files
    results = {}
    for file_path in sorted(xiaoshuo_dir.glob("*.txt")):
        try:
            result = process_novel_file(file_path, provider, output_dir)
            results[file_path.name] = result
        except Exception as e:
            print(f"Error processing {file_path.name}: {e}")
            import traceback
            traceback.print_exc()

    return results


def generate_html_visualization(
    results_dir: str | Path,
    output_file: str | Path = "visualization.html",
) -> None:
    """Generate HTML visualization from extraction results.

    Args:
        results_dir: Directory containing JSONL result files.
        output_file: Path for the output HTML file.
    """
    results_dir = Path(results_dir)
    output_file = Path(output_file)

    # Find all JSONL files
    jsonl_files = list(results_dir.glob("*_characters.jsonl"))

    if not jsonl_files:
        print(f"No JSONL files found in {results_dir}")
        return

    print(f"\nGenerating visualization from {len(jsonl_files)} files...")

    # Generate visualization
    html_content = lx.visualize(str(jsonl_files[0]))

    with open(output_file, 'w', encoding='utf-8') as f:
        if hasattr(html_content, 'data'):
            f.write(html_content.data)
        else:
            f.write(html_content)

    print(f"Visualization saved to: {output_file}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Extract characters from Chinese novels using custom LLM provider"
    )
    parser.add_argument(
        "--xiaoshuo-dir",
        type=str,
        default="xiaoshuo",
        help="Path to xiaoshuo directory (default: xiaoshuo)",
    )
    parser.add_argument(
        "--provider",
        type=str,
        choices=["default", "deepseek", "kimi", "qwen", "custom"],
        default="default",
        help="LLM provider to use (default: default - uses llm.xk-devops.com)",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        help="Model ID to use (provider-specific default if not specified)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        help="API key (reads from environment if not specified)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Output directory for results (default: results)",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Generate HTML visualization after extraction",
    )

    args = parser.parse_args()

    # Process all novels
    results = process_xiaoshuo_directory(
        xiaoshuo_dir=args.xiaoshuo_dir,
        provider_name=args.provider,
        model_id=args.model_id,
        api_key=args.api_key,
        output_dir=args.output_dir,
    )

    # Generate visualization if requested
    if args.visualize:
        generate_html_visualization(args.output_dir)

    print(f"\n{'='*60}")
    print("Summary")
    print(f"{'='*60}")
    for filename, result in results.items():
        print(f"{filename}: {len(result.get('extractions', []))} extractions")
