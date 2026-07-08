from dotenv import load_dotenv
import streamlit as st

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate

# Load environment variables
load_dotenv()

# Gemini Model
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.5
)

# Streamlit UI
st.set_page_config(page_title="Research Tool", page_icon="📚")

st.title("📚 Research Paper Summarizer")

paper_input = st.selectbox(
    "Select Research Paper",
    [
        "Attention Is All You Need",
        "BERT: Pre-training of Deep Bidirectional Transformers",
        "GPT-3: Language Models are Few-Shot Learners",
        "Diffusion Models Beat GANs on Image Synthesis"
    ]
)

style_input = st.selectbox(
    "Select Explanation Style",
    [
        "Beginner-Friendly",
        "Technical",
        "Code-Oriented",
        "Mathematical"
    ]
)

length_input = st.selectbox(
    "Select Explanation Length",
    [
        "Short (1-2 paragraphs)",
        "Medium (3-5 paragraphs)",
        "Long (detailed explanation)"
    ]
)

# Prompt Template
prompt = PromptTemplate(
    template="""
You are an expert AI Research Assistant.

Explain the following research paper:

Paper Name:
{paper_input}

Explanation Style:
{style_input}

Explanation Length:
{length_input}

Include:
1. Main idea
2. Problem solved
3. Key innovations
4. Advantages
5. Applications
6. Conclusion

Make the explanation easy to understand according to the selected style.
""",
    input_variables=[
        "paper_input",
        "style_input",
        "length_input"
    ]
)

# Button
if st.button("Summarize Paper"):

    with st.spinner("Generating Summary..."):

        chain = prompt | model

        response = chain.invoke({
            "paper_input": paper_input,
            "style_input": style_input,
            "length_input": length_input
        })

        st.success("Summary Generated Successfully!")
        st.write(response.content)