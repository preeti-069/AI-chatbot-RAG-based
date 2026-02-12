
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAI
from langchain.chains import RetrievalQA

# Set your OpenAI API Key
os.environ["OPENAI_API_KEY"] = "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"

# Load PDF
loader = PyPDFLoader("data/sample.pdf")
documents = loader.load()

# Split Text
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
chunks = splitter.split_documents(documents)

# Create Embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Create Vector DB
db = FAISS.from_documents(chunks, embeddings)

# Create Retriever
retriever = db.as_retriever(search_kwargs={"k": 3})

# Load LLM
llm = OpenAI(temperature=0)

# Create RAG Chaindocument_chain = create_stuff_documents_chain(llm)

qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever
)


# print("RAG Chatbot Ready (type exit to quit)")

# while True:
#     query = input("You: ")
#     if query.lower() == "exit":
#         break

#     result = qa.invoke({"input": query})
#     answer = qa.run(query)
#     print("Bot:", answer)


#     print("Bot:", answer)
# ================= SAMPLE QUESTIONS =================

sample_questions = [
    "What is Artificial Intelligence?",
    "Define Machine Learning.",
    "What is Deep Learning?",
    "Explain Neural Networks.",
    "What is supervised learning?",
    "What is unsupervised learning?",
    "What are applications of AI?",
    "What is the future of AI?"
]

print("\n====== RAG CHATBOT READY ======\n")

print("Sample Questions (You can copy or type your own):\n")

for i, q in enumerate(sample_questions, 1):
    print(f"{i}. {q}")

print("\nType your question below (or type 'exit' to quit)\n")


# ================= CHAT LOOP =================

while True:

    query = input("You: ")

    if query.lower() == "exit":
        print("Goodbye!")
        break

    answer = qa.run(query)

    print("\nBot:", answer)
    print("-" * 50)
