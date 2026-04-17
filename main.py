import os
import ollama
import pprint
from pypdf import PdfReader
from dotenv import load_dotenv
from chromadb import PersistentClient
from uuid import uuid4
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv('.env')

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")
GENERATOR_MODEL = os.getenv("GENERATOR_MODEL")

chroma_client = PersistentClient(path="./chroma")

# reader = PdfReader('./rag_test_document.pdf')
# pdf_content = ""

# for page in reader.pages:
#     pdf_content+=page.extract_text()

# text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=50, separators=[
#         "\n\n",
#         "\n",
#         " ",
#         ".",
#         ","])
# chunks = text_splitter.split_text(pdf_content)


# embedding = ollama.embed(model=EMBEDDING_MODEL, input=chunks)
# embeddings = embedding['embeddings']


# collection.add(
#     documents=chunks,
#     embeddings=embeddings,
#     ids=[str(uuid4()) for _ in chunks]
# )

collection = chroma_client.get_or_create_collection(name="context")


user_query = input("Enter query: ")

query_response = ollama.embed(model=EMBEDDING_MODEL, input=user_query)
query_embeddings = query_response['embeddings']

res = collection.query(query_embeddings=query_embeddings, n_results=6)


context = "\n\n".join(res['documents'][0])  # Join all retrieved chunks

prompt = f"""You are a helpful assistant. Answer the question based on the context provided.

Context:
{context}

Question: {user_query}

Answer:"""

generated = ollama.generate(model=GENERATOR_MODEL, think=False, prompt=prompt)

print(generated.response)