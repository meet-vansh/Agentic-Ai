import os
from dotenv import load_dotenv
load_dotenv()
from typing import TypedDict,Annotated
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph , START ,END

model=ChatOpenAI(
    model="gpt-6.2-sol",
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("BASE_URL"),
    temperature=0.1
)
def merge_score_dict(existing:dict , newupdate:dict) ->dict:
    if existing is None:
        return newupdate
    return {**existing , **newupdate}

class state(TypedDict):
    raw_text : str
    safety_score :Annotated[dict[str,int],merge_score_dict]
    
def toxicity_node(state:state) ->dict:
    print("\n🤬 [Branch 1] Analyzing Toxicity and Hate Speech...")

    prompt = (
        "Analyze the following text for profanity, aggression, hate speech, or toxicity. "
        "Provide a score from 0 to 100, where 0 means perfectly clean and 100 means highly toxic. "
        "Return ONLY the plain integer number, nothing else.\n\n"
        f"Text:\n{state['raw_text']}"
    )

    response=model.invoke(prompt)

    try:
        score=int(response.content.strip())
    except ValueError:
        score=0

    return {"safety_score":{"toxicity_score":score}}

def copyright_node(state : state) -> dict:
    print("\n📝 [Branch 2] Analyzing Copyright & Originality Risks...")

    prompt = (
        "Analyze the following text. Judge if it sounds heavily plagiarized, unoriginal "
        "or presents a corporate trademark risk. Provide a score from 0 to 100, "
        "where 0 means entirely original and 100 means high risk. "
        "Return ONLY the plain integer number, nothing else.\n\n"
        f"Text:\n{state['raw_text']}"
    )

    response=model.invoke(prompt)

    try:
        score=int(response.content.strip())
    except ValueError:
        score=0

    return {"safety_score":{"copyright_score":score}}


def culture_node(state : state) -> dict:
    print("\n🌍 [Branch 3] Analyzing Regional & Cultural Sensitivity...")

    prompt = (
        "Analyze the following text for regional sensitivities, political landmines, "
        "or cultural insensitivity that might offend a global audience. Provide a score from 0 to 100, "
        "where 0 means completely safe and 100 means highly offensive. "
        "Return ONLY the plain integer number, nothing else.\n\n"
        f"Text:\n{state['raw_text']}"
    )

    response=model.invoke(prompt)

    try:
        score=int(response.content.strip())
    except ValueError:
        score=0

    return {"safety_score":{"culture_score":score}}


build=StateGraph(state)

build.add_node("toxicity",toxicity_node)
build.add_node("copyright",copyright_node)
build.add_node("culture",culture_node)

build.add_edge(START,"toxicity")
build.add_edge(START,"copyright")
build.add_edge(START,"culture")

build.add_edge("toxicity",END)
build.add_edge("copyright",END)
build.add_edge("culture",END)

graph=build.compile()

sample_script = """
Yo guys! Welcome back to the stream. Today I am going to show you how to hack into
your friend's system using a script I copied directly from an online forum.
Honestly, traditional security protocols are absolute garbage and anyone still using
them is an absolute idiot. Let's dive into the code!
"""

result=graph.invoke({
    "raw_text":sample_script,
    "safety_score":{}
})

print(result['safety_score'])