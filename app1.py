
import validators
import streamlit as st

from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_classic.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import (
    YoutubeLoader,
    UnstructuredURLLoader
)

# Streamlit App
st.set_page_config(
    page_title="LangChain: Summarize Text from YT or Website"
)

st.title("LangChain: Summarize Text from YT or Website")
st.subheader("Summarize URL")

# Get Groq API key and URL
with st.sidebar:
    groq_api_key = st.text_input(
        "Groq API Key",
        type="password"
    )

generic_url = st.text_input(
    "URL",
    label_visibility="collapsed",
    placeholder="Enter YouTube or website URL here..."
)

# Summarization prompt
prompt_template = """
You are an expert content summarizer.

Summarize the following content in approximately 300 words.
Focus on the important information, key points and conclusions.
Do not ask the user to provide additional text.

Content:
{text}

Summary:
"""

prompt = PromptTemplate(
    template=prompt_template,
    input_variables=["text"]
)

# Summarization button
if st.button("Summarize the content from YT or Website"):

    # Validate inputs
    if not groq_api_key.strip() or not generic_url.strip():
        st.error("Please provide both the Groq API key and URL.")

    elif not validators.url(generic_url):
        st.error("Please enter a valid URL.")

    else:
        try:
            with st.spinner("Fetching content and generating summary..."):

                # Initialize LLM
                llm = ChatGroq(
                    model="openai/gpt-oss-120b",
                    groq_api_key=groq_api_key,
                    temperature=0
                )

                # Load YouTube or website content
                if "youtube.com" in generic_url or "youtu.be" in generic_url:

                    loader = YoutubeLoader.from_youtube_url(
                        generic_url,
                        add_video_info=False,
                        language=["en"]
                    )

                else:

                    loader = UnstructuredURLLoader(
                        urls=[generic_url],
                        ssl_verify=True,
                        headers={
                            "User-Agent": "Mozilla/5.0"
                        }
                    )

                docs = loader.load()

                # Check extracted content
                if not docs:
                    st.error("No content could be extracted from this URL.")

                elif not any(doc.page_content.strip() for doc in docs):
                    st.error("The URL did not return any readable content.")

                else:

                    # Display extracted content information
                    total_chars = sum(
                        len(doc.page_content) for doc in docs
                    )

                    st.info(
                        f"Successfully extracted {total_chars} characters "
                        f"from {len(docs)} document(s)."
                    )

                    # Create summarization chain
                    chain = load_summarize_chain(
                        llm,
                        chain_type="stuff",
                        prompt=prompt
                    )

                    # Invoke chain using modern LangChain syntax
                    response = chain.invoke({
                        "input_documents": docs
                    })

                    output_summary = response["output_text"]

                    # Display summary
                    st.success("Summary generated successfully!")
                    st.subheader("Summary")
                    st.write(output_summary)

        except Exception as e:
            st.error(f"Exception: {e}")
            st.exception(e)
