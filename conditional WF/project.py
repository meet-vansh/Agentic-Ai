
import os
from dotenv import load_dotenv
load_dotenv()

from typing import TypedDict, Annotated, Literal
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import ChatOpenAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

def build_retriver(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    document = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )

    chunk = splitter.split_documents(document)

    vectorstore = FAISS.from_documents(chunk, embedding=embeddings)

    return vectorstore.as_retriever(
        search_kwargs={"k": 4}
    )


acedemic_retriever = build_retriver(
    r"C:\Agentic Ai\conditional WF\academics_handbook.pdf"
)

fees_retriever = build_retriver(
    r"C:\Agentic Ai\conditional WF\fee_structure.pdf"
)

model = ChatOpenAI(
    model="gpt-6.2-sol",
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("BASE_URL"),
    temperature=0.4
)


class state(TypedDict):
    progrram: str
    messages: Annotated[list, add_messages]
    query_type: str
    retrieved_context: str


def classifier_node(state: state) -> dict:
    """Look at the latest message and decide which path to take"""

    last_message = state["messages"][-1].content

    prompt = (
        "Classify the following student query into exactly one category: "
        "'academic', 'fee', or 'general'.\n\n"
        "Use 'academic' for questions about attendance, exams, grading, credits, "
        "promotion, course structure, summer training, or degree requirements.\n"
        "Use 'fee' for questions about tuition, payment, refund, late charges, "
        "scholarships, or any money-related topic.\n"
        "Use 'general' for greetings, casual talk, or anything not related to "
        "the college rules or fee.\n\n"
        f"Query: {last_message}\n\n"
        "Return only one word: academic, fee, or general."
    )

    response = model.invoke(prompt)

    category = response.content.strip().lower()

    if "academic" in category:
        category = "academic"
    elif "fee" in category:
        category = "fee"
    else:
        category = "general"

    return {'query_type': category}


def academic_rag_node(state: state) -> dict:
    """Retrieves relevant chunks from the academics handbook."""

    query = state['messages'][-1].content
    docs = acedemic_retriever.invoke(query)

    context = "\n\n".join([doc.page_content for doc in docs])

    return {"retrieved_context": context}


def fees_rag_node(state: state) -> dict:
    """Retrieves relevant chunks from the fee structure PDF."""

    query = state['messages'][-1].content
    docs = fees_retriever.invoke(query)

    context = '\n\n'.join([doc.page_content for doc in docs])
    return {"retrieved_context": context}


def general_node(state: state) -> dict:
    """Answer directly using the LLM's own knowledge, no retrieval needed"""

    return {"retrieved_context": "NO_RETRIEVAL_NEEDED"}


def response_node(state: state) -> dict:
    """Generate the final answer personalized using the student's programme."""

    query = state["messages"][-1].content
    proggram = state.get('progrram', 'Unknown')
    context = state["retrieved_context"]

    if context == "NO_RETRIEVAL_NEEDED":
        prompt = (
            f"You are a friendly college assistant talking to a {proggram} student. "
            f"Answer this question using your own general knowledge:\n\n{query}"
        )
    else:
        prompt = (
            f"You are a college assistant helping a {proggram} student. "
            f"Use the following context from the official college documents to answer "
            f"the question accurately. If the context mentions specific figures for "
            f"different programmes, highlight the one relevant to {proggram} if possible.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            f"Give a clear, friendly, and precise answer."
        )

    response = model.invoke(prompt)

    return {"messages": [("ai", response.content.strip())]}


def route_query(state: state):
    if state["query_type"] == "academic":
        return "academic_rag"
    elif state['query_type'] == 'fee':
        return "fee_rag"
    else:
        return "general_rag"


graph = StateGraph(state)

graph.add_node("classifier", classifier_node)
graph.add_node("academic_rag", academic_rag_node)
graph.add_node("fee_rag", fees_rag_node)
graph.add_node("general_rag", general_node)
graph.add_node("response_rag", response_node)

graph.add_edge(START, "classifier")

graph.add_conditional_edges(
    "classifier",
    route_query
)

graph.add_edge("academic_rag", "response_rag")
graph.add_edge("fee_rag", "response_rag")
graph.add_edge("general_rag", "response_rag")
graph.add_edge("response_rag", END)

app = graph.compile()

print("Welcome to the College Assistant \n\n")
print("Which programme are you in ")
print("1. BCA")
print("2. BBA")
print("3. B.com (H)")

choice = input("\nEnter 1, 2 or 3 :")

proggram_map = {
    "1": "BCA",
    "2": "BBA",
    "3": "B.Com (H)"
}

student_proggram = proggram_map.get(choice, "BCA")

print(f"\nGreat! You're set as a {student_proggram} student.")

while True:
    user_query = input("You :")

    if user_query.lower() in ['exit', 'quit']:
        break

    result = app.invoke({
        "progrram": student_proggram,
        "messages": [("human", user_query)]
    })

    print(f"Assistant : {result['messages'][-1].content}")
