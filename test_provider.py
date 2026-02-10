"""Quick test script for the custom provider and character extraction."""

from custom_provider import (
    OpenAICompatibleLanguageModel,
    create_deepseek_provider,
    create_kimi_provider,
    create_qwen_provider,
)
from langextract.providers import router
from extract_characters import CHARACTER_PROMPT, CHARACTER_EXAMPLES

print("="*60)
print("Custom Provider Test")
print("="*60)

# 1. Check registered providers
print("\n1. Registered Providers:")
for patterns, priority in router.list_providers():
    if any('deepseek' in p or 'kimi' in p or 'qwen' in p for p in patterns):
        print(f"   Priority {priority}: {patterns}")

# 2. Test provider creation
print("\n2. Provider Creation Test:")
print("   - DeepSeek provider: ", end="")
try:
    # This will fail without API key, but we can test instantiation
    provider = create_deepseek_provider(api_key="test-key")
    print(f"✓ Created (model: {provider._model})")
except Exception as e:
    print(f"✗ {e}")

print("   - Kimi provider: ", end="")
try:
    provider = create_kimi_provider(api_key="test-key")
    print(f"✓ Created (model: {provider._model})")
except Exception as e:
    print(f"✗ {e}")

print("   - Qwen provider: ", end="")
try:
    provider = create_qwen_provider(api_key="test-key")
    print(f"✓ Created (model: {provider._model})")
except Exception as e:
    print(f"✗ {e}")

# 3. Check extraction examples
print("\n3. Extraction Examples:")
print(f"   - Prompt: {len(CHARACTER_PROMPT)} characters")
print(f"   - Examples: {len(CHARACTER_EXAMPLES)}")

for i, example in enumerate(CHARACTER_EXAMPLES, 1):
    print(f"   - Example {i}: {len(example.extractions)} extractions")
    for ext in example.extractions:
        print(f"     * {ext.extraction_class}: {ext.extraction_text}")

# 4. Show usage
print("\n4. Usage:")
print("""
   To extract characters from novels:

   1. Set your API key:
      export DEEPSEEK_API_KEY="your-api-key"

   2. Run extraction:
      python extract_characters.py \\
          --xiaoshuo-dir xiaoshuo \\
          --provider deepseek \\
          --output-dir results \\
          --visualize

   Available providers: deepseek, kimi, qwen, custom
""")

print("="*60)
print("Test completed!")
print("="*60)
