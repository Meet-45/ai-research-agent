from agents import search_agent,reader_agent,writer_chain,critics_chain
from rich import print

def pipeline (topic : str) -> dict:
    state = {}

    # search agent working
    print("\n" + "="*45)
    print("step 1 - Search agent working ...")
    print("="*45)

    search_agent_pipeline = search_agent()
    search_result = search_agent_pipeline.invoke({
        "messages" : [("user", f"Find recent, reliable and detailed information about the {topic}")]
    })

    state["search_result"] = search_result['messages'][-1].content

    print("\n search result",state['search_result'])

    # reader agent working
    print("\n" + "="*45)
    print("step 2 - Reader agent is scraping top resources ...")
    print("="*45)

    reader_agent_pipeline = reader_agent()
    reader_result = reader_agent_pipeline.invoke({
        "messages" : [(
            "user",
            f"Based on the following search results about '{topic}',"
            f"pick the most relevant URL and scrape it for deeper content.\n\n"
            f"Search Results:\n{state['search_result'][:800]}"
        )]
    })

    state["scraped_content"] = reader_result['messages'][-1].content

    print("\nscraped content: \n",state['scraped_content'])


    # writer chain

    print("\n" + "="*45)
    print("step 3 - Writer is drafting the report ...")
    print("="*45)

    research_combined = (
        f"SEARCH RESULTS : \n {state['search_result']} \n\n"
        f"DETAILED SCRAPED CONTENT: \n {state['scraped_content']}"
    )

    state['report'] = writer_chain.invoke({
        "topic" : topic,
        "research": research_combined
    })

    print("\n Final Report\n",state['report'])

    #critic report
    
    print("\n" + "="*45)
    print("step 4 - Critic is reviewing the report ...")
    print("="*45)

    state['critic'] = critics_chain.invoke({
        "report" : state['report']
    })
    
    print("\n Critic Report\n",state['critic'])

    return state


if __name__ == "__main__":
    topic = input("\nEnter a research topic :")
    pipeline(topic)
