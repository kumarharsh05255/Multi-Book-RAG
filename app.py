
import requests
import streamlit as st

from config import BACKEND_URL


BOOKS_API_URL = f"{BACKEND_URL}/books"
ASK_API_URL = f"{BACKEND_URL}/ask_stream"

st.set_page_config(
    page_title="Book RAG Assistant",
    page_icon="📚",
    layout="centered",
)

st.title("📚 Book RAG Assistant")
st.caption("Upload books, explore their content, and ask questions.")


# Maintain chat history during the current Streamlit session.
if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------------------------
# Book management
# --------------------------------------------------

st.subheader("Manage Books")

uploaded_files = st.file_uploader(
    "Upload one or more PDF books",
    type=["pdf"],
    accept_multiple_files=True,
)

if uploaded_files and st.button("Upload Books"):
    successful_uploads = 0

    for uploaded_file in uploaded_files:
        with st.spinner(f"Processing {uploaded_file.name}..."):
            try:
                response = requests.post(
                    BOOKS_API_URL,
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            "application/pdf",
                        )
                    },
                    timeout=300,
                )

                response.raise_for_status()
                result = response.json()

                st.success(
                    f"{result['filename']} indexed successfully "
                    f"({result['chunks']} chunks)."
                )

                successful_uploads += 1

            except requests.RequestException as error:
                st.error(
                    f"Unable to upload {uploaded_file.name}: {error}"
                )

    if successful_uploads:
        st.rerun()


# Display indexed books and allow deletion.
try:
    response = requests.get(
        BOOKS_API_URL,
        timeout=30,
    )
    response.raise_for_status()

    books = response.json()["books"]

    if books:
        st.write("**Uploaded books**")

        for book in books:
            col1, col2 = st.columns([4, 1])

            with col1:
                st.write(f"📖 {book}")

            with col2:
                if st.button("Delete", key=f"delete_{book}"):
                    try:
                        delete_response = requests.delete(
                            f"{BOOKS_API_URL}/{requests.utils.quote(book, safe='')}",
                            timeout=30,
                        )

                        delete_response.raise_for_status()

                        st.success(f"Deleted {book}.")
                        st.rerun()

                    except requests.RequestException as error:
                        st.error(f"Unable to delete the book: {error}")

    else:
        st.info("No books uploaded yet. Upload a PDF to get started.")

except requests.RequestException as error:
    st.error(f"Unable to load uploaded books: {error}")


st.divider()


# --------------------------------------------------
# Chat interface
# --------------------------------------------------

st.subheader("Ask Your Books")

# Display previous messages.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


question = st.chat_input("Ask a question about your books...")

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question,
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        answer_placeholder = st.empty()
        answer = ""

        try:
            response = requests.post(
                ASK_API_URL,
                json={"question": question},
                stream=True,
                timeout=300,
            )

            response.raise_for_status()

            # Read and display the response as it arrives.
            for chunk in response.iter_content(
                chunk_size=None,
                decode_unicode=True,
            ):
                if chunk:
                    answer += chunk
                    answer_placeholder.markdown(answer)

            if not answer:
                answer = "The assistant returned an empty response."
                answer_placeholder.markdown(answer)

        except requests.RequestException as error:
            answer = (
                "Unable to connect to the backend.\n\n"
                f"Error: {error}"
            )
            answer_placeholder.markdown(answer)

        finally:
            if "response" in locals():
                response.close()

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
    })
