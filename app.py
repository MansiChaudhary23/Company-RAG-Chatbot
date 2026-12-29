import streamlit as st
from dotenv import load_dotenv

from src.chatbot import CompanyChatbot


load_dotenv()

VECTOR_FOLDER = "vector_store"


st.set_page_config(
    page_title="Company RAG Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 Company Knowledge Chatbot")

st.caption(
    "Ask questions based on company PDF documents."
)


# Initialize chatbot only once
@st.cache_resource
def load_chatbot():

    return CompanyChatbot(VECTOR_FOLDER)


try:

    chatbot = load_chatbot()

except Exception as e:

    st.error(
        "Unable to load chatbot. Please run ingest.py first."
    )

    st.exception(e)

    st.stop()


# Initialize conversation history
if "messages" not in st.session_state:

    st.session_state.messages = []


# Clear chat button
if st.button("Clear Chat"):

    st.session_state.messages = []

    st.rerun()


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("sources"):

            with st.expander("View Sources"):

                for source in message["sources"]:

                    doc = source["document"]

                    st.write(
                        f"📄 {doc['source']} | "
                        f"Page {doc['page']} | "
                        f"Similarity: {source['score']:.3f}"
                    )


# Chat input
question = st.chat_input(
    "Ask a question about company documents..."
)


if question:

    # Display user message
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)


    # Generate response
    with st.chat_message("assistant"):

        with st.spinner("Searching company documents..."):

            answer, sources = chatbot.generate_answer(
                question
            )

        st.markdown(answer)

        if sources:

            with st.expander("View Sources"):

                for source in sources:

                    doc = source["document"]

                    st.write(
                        f"📄 {doc['source']} | "
                        f"Page {doc['page']} | "
                        f"Similarity: {source['score']:.3f}"
                    )


    # Save assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })