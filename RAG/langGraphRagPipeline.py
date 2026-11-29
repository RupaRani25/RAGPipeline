from langchain_openai import ChatOpenAI,OpenAIEmbeddings
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.core.tools import tool
from langgraph.graph import StateGraph, START
from typing import Annotated, TypedDict
from langgraph.graph.message import add_message
from langchain.core.messages import SystemMessage, HumanMessage, BaseMessage
from langgraph.prebuilt import ToolNode, tools_condition


load_dotenv()

llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0, max_retries=3)

loader = [PyPDFLoader("data/2023-06-01_The_Complete_Guide_to_Enterprise_AI.pdf")]
docs = loader.load()
length = len(docs)
print(f"Loaded {length} documents.")

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(docs)
length = len(chunks)
print(f"Split into {length} chunks.")

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = FAISS.from_documents(chunks, embeddings)

retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})

retriever.invoke("What is the main topic of the document?")



@tool
def rag_tool(query):
    """
    A tool that retrieves relevant information from a vector store based on a query.

    """
    results = retriever.invoke(query)
    context = [doc.page_content for doc in results]
    metadata = [doc.metadata for doc in results]

    return {"query": query,"context": context, "metadata": metadata}

tools=[rag_tool]
llm_with_tools = llm.bind_tools(tools)


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_message]

    def chat_node(state: "ChatState") -> StateGraph:
        """
        A state graph that represents a chat conversation.

        """
        messages = state["messages"]
        response = llm_with_tools.invoke(messages)
        return {"messages": messages + [response]}

tool_node = ToolNode(tools)

graph = StateGraph(ChatState)
graph.add_node('chat_node', chat_node)
graph.add_edge(START, 'chat_node')
graph.add_conditional_edges('chat_node', tools_condition)
graph.add_edge('tools', 'chat_node')

chatbot = graph.compile()

result = chatbot.invoke(
    {"messages": [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content="What is the main topic of the document?")
        ]
    }
)

print(result["messages"][-1].content)

