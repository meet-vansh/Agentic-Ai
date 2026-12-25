from dotenv import load_dotenv
load_dotenv()
import os 
from typing import TypedDict
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph,START,END

class pipelinestate(TypedDict):
    raw_input : str
    edited_text : str
    script_text : str
    output_text : str

model=ChatOpenAI(
    model="gpt-6.2-sol",
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("BASE_URL")
)

def editor_node(state : pipelinestate) -> dict :
    """Stage 1 : cleans up grammer , removes typos ,and refine the tone."""
    print("--- [Stage 1] Executing Editor Node ---")

    prompt = (
    "You are an expert copyeditor. Clean up the following raw text. "
    "Fix any grammatical errors, spelling mistakes, and smooth out the transitions flow "
    "while keeping the core message intact. Return only the edited text.\n\n"
    f"Text:\n{state['raw_input']}")

    response =model.invoke(prompt)

    return {"edited_text":response.content.strip()}

def script_writter_node(state : pipelinestate) -> dict:
    """Stage 2: Formats the clean text into an engaging video script style."""

    print("\n--- [Stage 2] Executing Scriptwriter Node ---")

    prompt = (
        "You are a charismatic YouTube content creator. Take this edited text and transform "
        "it into a highly engaging, punchy, conversational video script hook. Make it sound "
        "like a real person speaking passionately. Return only the script content.\n\n"
        f"Edited Text:\n{state['edited_text']}"
    )

    reponse=model.invoke(prompt)

    return {
        "script_text":reponse.content.strip()
    }

def translator_node(state : pipelinestate) -> dict:
    """Stage 3: Translates the script into natural flowing Hinglish."""

    print("\n--- [Stage 3] Executing Hinglish Translator Node ---")

    prompt = (
        "You are an expert content localizer for the Indian market. Take the following script "
        "and convert it into natural, flowing 'Hinglish'. Do not simply translate it sentence by sentence "
        "or repeat information. Alternating comfortably between Hindi and English phrases just "
        "as an intellectual tech educator would speak naturally on a live stream. Keep the energy "
        "Return only the final Hinglish text.\n\n"
        f"Script:\n{state['script_text']}"
    )

    reponse=model.invoke(prompt)

    return {
        "output_text":reponse.content.strip()
    }


graph=StateGraph(state_schema=pipelinestate)

graph.add_node("editor",editor_node)
graph.add_node("script",script_writter_node)
graph.add_node("output",translator_node)

graph.add_edge(START,"editor")
graph.add_edge("editor","script")
graph.add_edge("script","output")
graph.add_edge("output",END)

app=graph.compile()

result=app.invoke(
    {"raw_input":"AI agents are the future of tech. They can think, plan, and act on their own.langgraph helps you build these agents with proper control and memory."}
)
print("your result are :- \n\n")
print(result['output_text'])