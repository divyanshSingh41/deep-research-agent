from .config import settings

print("Gemini configured:", bool(settings.gemini_api_key))
print("Groq configured:", bool(settings.groq_api_key))
print("OpenRouter configured:", bool(settings.openrouter_api_key))
print("Ollama URL:", settings.ollama_base_url)
print("Email configured:", bool(settings.email_address))
print("Tavily configured:", bool(settings.tavily_api_key))