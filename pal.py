import os
import logging
from dotenv import load_dotenv

# -------------------------
# Modern LangChain Imports
# -------------------------
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

from langchain_core.prompts import PromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.memory import ConversationBufferMemory


# ------------------------------------
# Logging setup
# ------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ------------------------------------
# Load Environment (.env)
# ------------------------------------
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("❌ ERROR: OPENAI_API_KEY missing in your .env file")


# ------------------------------------
# Load dataset
# ------------------------------------
dataset_path = r"/mnt/c/Users/NAA/Desktop/Repos/chatbot/dataset.csv"
logger.info(f"Loading dataset from: {dataset_path}")

loader = CSVLoader(
    file_path=dataset_path,
    source_column="source",
    encoding="utf-8"
)
documents = loader.load()
logger.info(f"Loaded {len(documents)} documents from CSV.")


# ------------------------------------
# Chunking
# ------------------------------------
splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
docs = splitter.split_documents(documents)
logger.info(f"Split into {len(docs)} chunks.")


# ------------------------------------
# Embeddings (NEW)
# ------------------------------------
embeddings = OpenAIEmbeddings()


# ------------------------------------
# Vector Database (NEW Chroma API)
# ------------------------------------
db = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    persist_directory="./chroma_db"
)
logger.info("Stored embeddings in Chroma DB.")

db = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

retriever = db.as_retriever(search_kwargs={"k": 10})


# ------------------------------------
# LLM (NEW)
# ------------------------------------
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)


# ------------------------------------
# PROMPT (correct variables)
# ------------------------------------
prompt = PromptTemplate(
    template="""
You are a smart chatbot for a machine learning dataset hub.
Use the retrieved context to answer naturally and conversationally.
Do not mention the words “context provided”, “according to context”, or talk about the RAG process.
If the answer is unclear, explain the best you can.

Context:
{context}

Chat History:
{chat_history}

User Question:
{input}

Answer:
""",
    input_variables=["context", "chat_history", "input"]
)


# ------------------------------------
# Memory (modern)
# ------------------------------------
memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)


def history_to_text(history_messages):
    """Convert LangChain message objects into readable text."""
    lines = []
    for msg in history_messages:
        role = getattr(msg, "type", getattr(msg, "role", "USER")).upper()
        lines.append(f"{role}: {msg.content}")
    return "\n".join(lines)


# ------------------------------------
# Response handler (manual retrieval)
# ------------------------------------
def get_bot_response(user_input: str) -> str:
    try:
        logger.info(f"User input: {user_input}")

        # Load memory
        raw_history = memory.load_memory_variables({})["chat_history"]
        history_text = history_to_text(raw_history)

        # Manually retrieve documents
        docs = retriever.get_relevant_documents(user_input)
        context_text = "\n\n".join([d.page_content for d in docs])

        # Generate answer
        result = llm.invoke(
            prompt.format(
                context=context_text,
                chat_history=history_text,
                input=user_input
            )
        )

        answer = result.content

        # Save memory
        memory.save_context(
            {"input": user_input},
            {"output": answer}
        )

        return answer

    except Exception as e:
        logger.error(f"Error: {str(e)}")
        return "Sorry, something went wrong while processing your request."


# ------------------------------------
# Chat Loop
# ------------------------------------
if __name__ == "__main__":
    print("\n🤖 Chatbot is ready! Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ")

        if user_input.lower() in ["exit", "quit"]:
            print("Bot: Goodbye! 👋")
            break

        bot_response = get_bot_response(user_input)
        print("Bot:", bot_response)