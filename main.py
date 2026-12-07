
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()


def main():
    information = Path(__file__).with_name("information.txt").read_text(encoding="utf-8")

    summary_template = """
        given the information {information} above on a person
        Provide the following:
        1. A short summary
        2. Two interesting facts 
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=summary_template
    )

    llm = ChatOpenAI(
        model=os.environ["OPENAI_MODEL"],
        base_url=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8080/v1"),
        api_key=os.getenv("OPENAI_API_KEY", "not-needed"),
        temperature=float(os.getenv("OPENAI_TEMPERATURE", "0.1")),
    )

    chain = summary_prompt_template | llm
    response = chain.invoke({"information": information})
    print(response.content)

if __name__ == "__main__":
    main()
