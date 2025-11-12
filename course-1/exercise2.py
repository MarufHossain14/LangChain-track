#Video two, Prompt templates
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFacePipeline
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
import os
from dotenv import load_dotenv
load_dotenv()

# Prompt template
template = "You are an artificial intelligence assistant, answer the question. {question}"
# Create a prompt template
prompt = PromptTemplate.from_template(
    template=template
)

# Create a ChatOpenAI object
llm = ChatOpenAI(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY"), max_completion_tokens=20)

# Prompt the model to answer the question
question = "How does LangChain make LLM application development easier?"
# Prompt the model to answer the question
response = llm.invoke(prompt.format(question=question))
# Print the response
print(response.content)

print("--------------------------------------------------\n\n")

# Prompt template
prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a geography expert that returns the colors present in a country's flag."),
        ("human", "France"),
        ("ai", "blue, white, red"),
        ("human", "{country}")
    ]
)

# Chain the prompt template and model, and prompt the model to answer the question
llm_chain = prompt_template | llm

# Prompt the model to answer the question
country = "China"
response = llm_chain.invoke({"country": country})
# Print the response
print(response.content)
