# OpenAI models
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv
# Load the environment variables from the .env file
load_dotenv()

# Create a ChatOpenAI object
llm = ChatOpenAI(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY"))

# Prompt the model to predict the words following the text in question
prompt = 'Three reasons for using LangChain for LLM application development.'
response = llm.invoke(prompt)
print(response.content)

# Hugging Face models
from langchain_huggingface import HuggingFacePipeline

# Define the LLM from the Hugging Face model ID
llm = HuggingFacePipeline.from_model_id(
    model_id="crumb/nano-mistral",
    task="text-generation",
    pipeline_kwargs={"max_new_tokens": 20}
)

# Prompt the model to predict the words following the text in question
prompt = "Hugging Face is"

# Prompt the model to predict the words following the text in question
response = llm.invoke(prompt)
print(response)
