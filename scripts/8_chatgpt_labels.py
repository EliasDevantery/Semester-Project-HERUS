import os
from dotenv import load_dotenv
from openai import OpenAI

# 1. Load the secret key from the .env file
load_dotenv()

# 2. Connect to OpenAI
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

print("Testing connection to OpenAI...")

# 3. Send a tiny test message
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Say 'Connection successful!' if you receive this."}]
)

print("ChatGPT says:", response.choices[0].message.content)