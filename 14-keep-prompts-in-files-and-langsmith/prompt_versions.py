"""Chapter 14: move the RAG prompt out of the code: into a Jinja template, then a YAML file, then LangSmith's prompt registry.

  uv run python prompt_versions.py                  # all four steps
  uv run python prompt_versions.py --no-langsmith   # steps 1-3 only

The steps are the bootcamp notebook's (prompt_versioning.ipynb), in one script, plus a step that
puts the prompt in LangSmith first (the notebook expects it to be there already).
"""
import os, sys
from pathlib import Path

import yaml
from dotenv import load_dotenv
from jinja2 import Template
from langsmith import Client

HERE = Path(__file__).resolve().parent
load_dotenv(HERE.parent / ".env")

preprocessed_context = "- a \n- b"
question = "What is a?"


# 1. The prompt as an f-string inside the code (chapters 06-13)
def build_prompt(preprocessed_context, question):
    return f"""
You are a shopping assistant that can answer questions about the products in stock.

Context:
{preprocessed_context}

Question:
{question}
"""


# 2. The prompt as a Jinja template: {{ name }} marks the blanks, render() fills them
jinja_template = """
You are a shopping assistant that can answer questions about the products in stock.

Context:
{{ preprocessed_context }}

Question:
{{ question }}
"""


def build_prompt_jinja(preprocessed_context, question):
    return Template(jinja_template).render(preprocessed_context=preprocessed_context, question=question)


# 3. The template in a YAML file, with a name, a version and an author: change the prompt without touching code
def prompt_template_config(yaml_path, prompt_key):
    with open(yaml_path, "r") as file:
        config = yaml.safe_load(file)
    return Template(config["prompts"][prompt_key])


# 4. The template in LangSmith's prompt registry: every edit there is a new version, and code pulls the latest
PROMPT_NAME = "retrieval-generation"


def push_prompt_from_yaml(ls_client):
    # Not in the notebook: put the YAML prompt in LangSmith so step 4 has something to pull.
    # mustache uses the same {{ name }} blanks as Jinja, so the text stays the same.
    from langchain_core.prompts import ChatPromptTemplate
    with open(HERE / "prompts" / "retrieval_generation.yaml") as f:
        text = yaml.safe_load(f)["prompts"]["retrieval_generation"]
    prompt = ChatPromptTemplate.from_messages([("system", text)], template_format="mustache")
    return ls_client.push_prompt(PROMPT_NAME, object=prompt)


def prompt_template_registry(ls_client, prompt_name):
    template_content = ls_client.pull_prompt(prompt_name).messages[0].prompt.template
    return Template(template_content)


if __name__ == "__main__":
    print("1. f-string in the code:", build_prompt(preprocessed_context, question))
    print("2. Jinja template:", build_prompt_jinja("- some item", "My silly question."))
    t = prompt_template_config(HERE / "prompts" / "retrieval_generation.yaml", "retrieval_generation")
    print("3. From prompts/retrieval_generation.yaml:", t.render(preprocessed_context=preprocessed_context, question=question))
    if "--no-langsmith" not in sys.argv:
        ls_client = Client()
        url = push_prompt_from_yaml(ls_client)
        print(f"4a. Pushed the YAML prompt to LangSmith as '{PROMPT_NAME}': {url}")
        t = prompt_template_registry(ls_client, PROMPT_NAME)
        print("4b. Pulled it back from LangSmith and filled it:", t.render(preprocessed_context=preprocessed_context, question=question))
