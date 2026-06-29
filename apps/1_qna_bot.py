from dotenv import load_dotenv
load_dotenv()

# from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFacePipeline

import streamlit as st

# model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")
llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-R1-0528",
    task="text-generation",
    max_new_tokens=512,
)

chat_model = ChatHuggingFace(llm=llm)

st.title("Q&A Bot")
st.markdown("Ask any question and get an answer from the AI model.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages: 
    role = message["role"]
    content = message["content"]
    st.chat_message(role).markdown(content)

query = st.chat_input("Ask anything here: ")
if query:
    st.session_state.messages.append({"role": "user", "content": query})
    st.chat_message("user").markdown(query)
    
    # result = model.invoke(query)
    result = chat_model.invoke(query)
    st.chat_message("assistant").markdown(result.content)
    st.session_state.messages.append({"role": "ai", "content": result.content})
