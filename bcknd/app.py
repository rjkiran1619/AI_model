from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# Step 1: Load your notes
notes = [
    "Raj is learning automation testing.",
    "He wants to build CI/CD pipelines.",
    "He is exploring LLMs and RAG."
]

# Step 2: Create embeddings and store in ChromaDB
embeddings = OpenAIEmbeddings()
db = Chroma.from_texts(notes, embedding=embeddings)

# Step 3: Connect to LLM
llm = ChatOpenAI(model="gpt-4", temperature=0)

# Step 4: Ask a question
query = "What is Raj learning?"
docs = db.similarity_search(query)

context = "\n".join([doc.page_content for doc in docs])

response = llm.invoke(
    f"Use these notes:\n{context}\n\nAnswer this question: {query}"
)

print("Q:", query)
print("A:", response.content)