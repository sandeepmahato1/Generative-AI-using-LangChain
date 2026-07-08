# import langchain

# print(langchain.__version__)

# import os
# print(os.getenv("OPENAI_API_KEY"))

from dotenv import load_dotenv
import os

load_dotenv()

print(os.getenv("HF_TOKEN"))
print(os.getenv("HUGGINGFACEHUB_API_TOKEN"))