import ollama

print("Downloading model... This might take a moment.")

# This will block the script until the download is completely finished

ollama.pull('qwen3.6:latest')
print("Model qwen3.6:latest ready!")
ollama.pull('qwen3-embedding:8b')
print("Model qwen3-embedding:8b ready!")

#response = ollama.chat(model='llama3', messages=[
#    {'role': 'user', 'content': 'Why is the sky blue?'}
#])

#print(response['message']['content'])