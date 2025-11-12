#exercise 3 - few shot prompt template

from langchain_core.prompts import PromptTemplate,FewShotPromptTemplate
from langchain_huggingface import HuggingFacePipeline
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
import os
from dotenv import load_dotenv
load_dotenv()

# Examples
examples = [
    {
        "question": "What is the capital of France?",
        "answer": "Paris"
    },
    {
        "question": "Who wrote 'To Kill a Mockingbird'?",
        "answer": "Harper Lee"
    },
    {
        "question": "What is the chemical symbol for water?",
        "answer": "H2O"
    }
]

# Prompt template for formatting answers
example_prompt = PromptTemplate.from_template("Question: {question}\n{answer}")

# Create a few-shot prompt template
prompt_template = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
    suffix="Question: {input}",
    input_variables=["input"],
)

# Prompt the model to answer the question
prompt = prompt_template.invoke({"input": "What is the largest planet in our solar system?"})
print(prompt.text)

# Create a ChatOpenAI object
llm = ChatOpenAI(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY"), max_completion_tokens=20)

# Chain the prompt template and model, and prompt the model to answer the question
llm_chain = prompt_template | llm
# Prompt the model to answer the question
response = llm_chain.invoke({"input": "What is the largest planet in our solar system?"})
# Print the response
print(response.content)
