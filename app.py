
import streamlit as st

from predict import predict_emotion, LABELS


# -----------------------------------
# 1. Page configuration
# -----------------------------------

st.set_page_config(
    page_title="Emotion AI",
    page_icon="😊",
    layout="centered"
)


# -----------------------------------
# 2. Page title
# -----------------------------------

st.title("😊 Emotion AI")

st.subheader("Text Emotion Detection")

st.write(
    "Enter an English sentence and let the AI model "
    "predict the emotion behind it."
)


# -----------------------------------
# 3. User input
# -----------------------------------

user_text = st.text_area(
    "Enter your text:",
    placeholder="Example: I feel very happy today",
    height=130
)


# -----------------------------------
# 4. Prediction button
# -----------------------------------

if st.button("Analyze Emotion", use_container_width=True):

    if not user_text.strip():

        st.warning("Please enter a sentence first.")

    else:

        try:

            with st.spinner("Analyzing your text..."):

                emotion, confidence, probabilities = predict_emotion(
                    user_text
                )

            st.success("Prediction completed!")

            st.divider()

            st.subheader("Prediction Result")

            st.markdown(f"### Predicted Emotion: {emotion}")

            st.metric(
                label="Model Confidence",
                value=f"{confidence:.2f}%"
            )

            st.divider()

            st.subheader("Emotion Probabilities")

            for index, probability in enumerate(probabilities):

                emotion_name = LABELS[index]

                percentage = float(probability) * 100

                st.write(f"**{emotion_name}: {percentage:.2f}%**")

                st.progress(float(probability))

        except (ValueError, TypeError) as error:

            st.warning(str(error))

        except Exception:

            st.error(
                "An unexpected error occurred while analyzing the text."
            )


# -----------------------------------
# 5. Footer
# -----------------------------------

st.divider()

st.caption(
    "Emotion AI | Built with Python, TensorFlow and Streamlit"
)


# -----------------------------------
# 6. Run instructions
# -----------------------------------

# Activate environment:
# .\.venv\Scripts\Activate.ps1

# Run application:
# streamlit run app.py
