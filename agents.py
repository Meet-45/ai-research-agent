from langchain.agents import create_agent
from langchain_mistralai import ChatMistralAI
from dotenv import load_dotenv
load_dotenv()

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tools import web_search,scrape_url

llm = ChatMistralAI(
    model = "mistral-small-latest",
    temperature=0
)

# agent1

def search_agent():
    return create_agent(
        model = llm,
        tools=[web_search]
    )

# agent2

def reader_agent():
    return create_agent(
        model = llm,
        tools=[scrape_url]
    )


# writer chain

writer_prompt = ChatPromptTemplate.from_messages([
    ("system","You are an expert research writer.Write clear ,structured and insightsful reports."),
    ("human",
        """
            Write a detailed research report on the below topic.
            Topic:{topic}

            Research Gathered:
            {research}

            Structure the report as:
            - Introduction
            - Key Findings (minimum 3 well explained points)
            - Conclusion
            - Source (list all URLs found in the research)

            Be detailed, factual and professional.
        """
    ),
])

writer_chain = writer_prompt | llm | StrOutputParser()

# critic chain

critics_prompt = ChatPromptTemplate.from_messages([
    ("system","You are a sharp and constructive research critic.Be honest and specific"),
    ("human",
        """
            Review the research report below and evaluate it strictly.

            Report:
            {report}

            Respond in this exact format:

            Score: X/10

            Strenghts:
            - ...
            - ...

            Areas to Improve:
            - ...
            - ...

            One line verdict:
            - ...
            - ...
        """
    ),
])


critics_chain = critics_prompt | llm | StrOutputParser()

 