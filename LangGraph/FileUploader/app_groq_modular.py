# file: app_groq_free.py

import streamlit as st
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings.huggingface import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

st.title("📄 Free File Q&A with Groq LLM + HuggingFace Embeddings")

# Upload files
uploaded_files = st.file_uploader(
    "Upload your documents", 
    type=["txt", "pdf", "docx"], 
    accept_multiple_files=True
)

if uploaded_files:
    docs = []
    for file in uploaded_files:
        try:
            content = file.read().decode("utf-8", errors="ignore")
        except:
            content = ""
        docs.append(content)

    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_text("\n".join(docs))

    # Generate embeddings (HuggingFace)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_texts(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    st.success("✅ Files uploaded and embeddings generated.")

    # Input question
    question = st.text_input("Ask a question about your documents:")

    if question:
        # Groq LLM
        llm = ChatGroq(model="llama3-8b-8192", temperature=0)

        # System prompt
        system_prompt = (
            "Answer the question based on the given context. "
            "If unsure, say 'I don't know'. "
            "Keep the answer concise and under three sentences. "
            "Context: {context}"
        )

        # Prompt template
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}")
        ])

        # StuffDocumentsChain
        doc_chain = create_stuff_documents_chain(llm=llm, prompt=prompt)

        # Retrieve relevant docs
        relevant_docs = retriever.get_relevant_documents(question)

        # Get answer
        answer = doc_chain.run(relevant_docs, input=question)
        st.write("**Answer:**")
        st.write(answer)
