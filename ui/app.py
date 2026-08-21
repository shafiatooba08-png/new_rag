import streamlit as st
import requests
import sys
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.append(
    os.path.dirname(
        os.path.dirname(__file__)
    )
)


from stt.service import SpeechToTextService


API_URL = "http://127.0.0.1:8000"



st.set_page_config(
    page_title="RAG AI Assistant",
    page_icon="🤖",
    layout="centered"
)



st.title("🤖 RAG AI Assistant")

st.divider()



# =============================
# Initialize Session State
# =============================

if "messages" not in st.session_state:
    st.session_state.messages = []


if "answer" not in st.session_state:
    st.session_state.answer = ""


if "last_question" not in st.session_state:
    st.session_state.last_question = ""


if "voice_text" not in st.session_state:
    st.session_state.voice_text = ""


# FIX:
# Used for safely clearing input box
if "clear_input" not in st.session_state:
    st.session_state.clear_input = False




# =============================
# Display Chat History
# =============================

chat_container = st.container()


with chat_container:

    for message in st.session_state.messages:

        with st.chat_message(
            message["role"]
        ):

            st.write(
                message["content"]
            )




# =============================
# Custom Bottom Input Area
# =============================


st.divider()



# Clear input safely BEFORE widget creation

if st.session_state.clear_input:

    st.session_state.chat_box = ""

    st.session_state.clear_input = False




col1, col2 = st.columns(
    [8,1]
)



with col1:

    typed_question = st.text_input(

        "Ask your question...",

        key="chat_box",

        label_visibility="collapsed"

    )



with col2:

    mic_clicked = st.button(

        "🎤",

        key="mic_button",

        help="Speak"

    )




# =============================
# Speech To Text
# =============================


question = typed_question



if mic_clicked:


    with st.spinner(
        "Listening..."
    ):


        stt = SpeechToTextService()


        question = stt.listen()




# =============================
# Process RAG Question
# =============================


if question:


    st.session_state.last_question = question



    # Safe clear trigger

    st.session_state.clear_input = True



    # Save user message

    st.session_state.messages.append(

        {
            "role": "user",
            "content": question
        }

    )



    answer = ""



    try:


        response = requests.post(

            f"{API_URL}/chat/stream",

            json={

                "question": question,

                "session_id": "default"

            },

            stream=True,

            timeout=120

        )



        if response.status_code == 200:


            for chunk in response.iter_content(

                chunk_size=1024,

                decode_unicode=True

            ):


                if chunk:

                    answer += chunk



            st.session_state.answer = answer



            st.session_state.messages.append(

                {

                    "role": "assistant",

                    "content": answer

                }

            )



            st.rerun()



        else:


            st.error(

                "Failed to get response"

            )



    except requests.exceptions.ConnectionError:


        st.error(

            "Cannot connect to FastAPI server"

        )



    except requests.exceptions.ChunkedEncodingError as e:


        st.error(

            f"Streaming interrupted: {e}"

        )



    except Exception as e:


        st.error(

            f"Error: {e}"

        )
# =============================
# Text To Speech
# =============================


if st.session_state.answer:


    st.divider()



    col1, col2 = st.columns(
        [9,1]
    )



    with col2:


        speaker_clicked = st.button(

            "🔊",

            key="speaker_button",

            help="Listen"

        )



    if speaker_clicked:


        try:


            audio_response = requests.post(

                f"{API_URL}/tts/generate",

                json={

                    "text": st.session_state.answer

                }

            )



            if audio_response.status_code == 200:


                st.audio(

                    audio_response.content,

                    format="audio/wav"

                )



            else:


                st.error(

                    "TTS generation failed"

                )



        except Exception as e:


            st.error(

                f"TTS Error: {e}"

            )





# ==================================================
# Check New Email Replies
# ==================================================


st.divider()



st.subheader(
    "📩 Email Replies"
)




if st.button(

    "Check New Replies",

    use_container_width=True

):


    try:


        reply_response = requests.get(

            f"{API_URL}/email/check-replies"

        )



        if reply_response.status_code == 200:


            data = reply_response.json()



            replies = data.get(

                "data",

                []

            )



            if replies:



                for item in replies:



                    st.success(

                        "New Reply Received ✅"

                    )



                    st.write(

                        "From:",

                        item["reply"]["sender"]

                    )



                    st.write(

                        "Subject:",

                        item["reply"]["subject"]

                    )



                    st.write(

                        "Message:"

                    )



                    st.info(

                        item["reply"]["body"]

                    )



                    st.write(

                        "🤖 AI Acknowledgement:"

                    )



                    st.success(

                        item["acknowledgement"]

                    )



                    st.divider()



            else:


                st.info(

                    "No new replies found"

                )



        else:


            st.error(

                "Failed to check replies"

            )



    except Exception as e:


        st.error(

            f"Reply checking error: {e}"

        )