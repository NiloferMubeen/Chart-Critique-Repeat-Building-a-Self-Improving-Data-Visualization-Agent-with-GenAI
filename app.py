# Run with:  streamlit run app.py
import streamlit as st

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # draw charts without opening a window
import matplotlib.pyplot as plt
import seaborn as sns
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()                  # reads GROQ_API_KEY from the .env file

# The LLM (Groq + gpt-oss). temperature=0 gives steady, repeatable answers.
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)


def profile_data(df):
    # Turn the DataFrame into a short text description the LLM can read
    text = "Columns and data types:\n" + df.dtypes.to_string()
    text += "\n\nMissing values:\n" + df.isnull().sum().to_string()
    text += "\n\nFirst 5 rows:\n" + df.head().to_string()
    text += "\n\nSummary statistics:\n" + df.describe(include="all").to_string()
    return text


RULES = """You are a Python data visualization expert.
Rules for the code you write:
1. The data is already loaded in a pandas DataFrame called df. Do NOT read any file.
2. pandas (pd), matplotlib.pyplot (plt) and seaborn (sns) are already imported.
3. If a column holds dates, convert it with pd.to_datetime.
4. Draw ONE chart with a clear title, axis labels and a readable layout.
5. Save the chart with plt.savefig(save_path, bbox_inches="tight"). The variable save_path is already defined.
6. Do NOT use plt.show().
7. Return ONLY Python code. No explanations."""

# Prompt for the first chart (V1)
coder_prompt = ChatPromptTemplate.from_messages([
    ("system", RULES),
    ("human", "Data profile:\n{profile}\n\nQuestion: {question}"),
])
coder_chain = coder_prompt | llm | StrOutputParser()


def clean_code(reply):
    # LLMs often wrap code in ```python ... ```, so we remove those marks
    reply = reply.replace("```python", "").replace("```", "")
    return reply.strip()


# Prompt that asks the LLM to repair code that crashed
fix_prompt = ChatPromptTemplate.from_messages([
    ("system", RULES),
    ("human", "Data profile:\n{profile}\n\nThis code failed:\n{code}\n\nError message:\n{error}\n\nFix the code. Return the full corrected code only."),
])
fix_chain = fix_prompt | llm | StrOutputParser()


def run_code(code, df, save_path):
    # Run the AI code and save the chart. Returns (success, error_message)
    try:
        exec(code, {"df": df, "pd": pd, "plt": plt, "sns": sns, "save_path": save_path})
        plt.close("all")
        return True, ""
    except Exception as e:
        plt.close("all")
        return False, str(e)


def make_chart(code, df, save_path, profile):
    # Run the code. If it fails, ask the LLM to fix it (max 2 fixes).
    for attempt in range(3):
        ok, error = run_code(code, df, save_path)
        if ok:
            return code, ""
        if attempt < 2:
            code = clean_code(fix_chain.invoke({"profile": profile, "code": code, "error": error}))
    return code, error


critic_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a strict chart reviewer.
You get the user's question, the data profile and the Python code that made a chart.
Review the chart and reply in this format:
1. Clarity: score/10 - one short sentence
2. Accuracy: score/10 - one short sentence
3. Design: score/10 - one short sentence
4. Chart type: score/10 - one short sentence
5. Misleading risk: one thing that could mislead a reader
6. Fixes: a short numbered list of changes to make"""),
    ("human", "Question: {question}\n\nData profile:\n{profile}\n\nChart code:\n{code}"),
])
critic_chain = critic_prompt | llm | StrOutputParser()


# Prompt for the improved chart (V2)
improve_prompt = ChatPromptTemplate.from_messages([
    ("system", RULES + "\nYou will get the old code and a reviewer's feedback. Change only what the feedback mentions. Return the full updated code only."),
    ("human", "Data profile:\n{profile}\n\nQuestion: {question}\n\nOld code:\n{code}\n\nFeedback:\n{feedback}"),
])
improve_chain = improve_prompt | llm | StrOutputParser()


insights_prompt = ChatPromptTemplate.from_messages([
    ("system", """You explain charts to people who are not data experts.
Write 3 or 4 short, simple insights (bullet points) that answer the question.
Use only facts from the data profile. Do not invent numbers."""),
    ("human", "Question: {question}\n\nData profile:\n{profile}\n\nChart code:\n{code}"),
])
insights_chain = insights_prompt | llm | StrOutputParser()


def run_agent(df, question, out_dir="outputs"):
    os.makedirs(out_dir, exist_ok=True)
    profile = profile_data(df)
    result = {"v1_path": None, "v2_path": None, "feedback": "", "insights": "", "error": ""}

    # 1. Coder makes V1
    code_v1 = clean_code(coder_chain.invoke({"profile": profile, "question": question}))
    code_v1, error = make_chart(code_v1, df, f"{out_dir}/chart_v1.png", profile)
    if error:
        result["error"] = error
        return result
    result["v1_path"] = f"{out_dir}/chart_v1.png"

    # 2. Critic reviews V1
    result["feedback"] = critic_chain.invoke({"question": question, "profile": profile, "code": code_v1})

    # 3. Coder makes V2 using the feedback
    code_v2 = clean_code(improve_chain.invoke({
        "profile": profile, "question": question, "code": code_v1, "feedback": result["feedback"]}))
    code_v2, error = make_chart(code_v2, df, f"{out_dir}/chart_v2.png", profile)
    if error:
        final_code = code_v1           # V2 failed, so we keep V1
    else:
        result["v2_path"] = f"{out_dir}/chart_v2.png"
        final_code = code_v2

    # 4. Explain the final chart
    result["insights"] = insights_chain.invoke({"question": question, "profile": profile, "code": final_code})
    return result


# ---------------- Streamlit page ----------------
st.title("Chart, Critique, Repeat")
st.write("Upload a CSV, ask a question, and the AI will draw a chart, review it and improve it.")

file = st.file_uploader("Upload a CSV file", type="csv")

if file:
    df = pd.read_csv(file)
    st.dataframe(df.head())

    question = st.text_input("Ask a question", "Show monthly sales for each region")

    if st.button("Make chart"):
        with st.spinner("The agent is working..."):
            result = run_agent(df, question)

        if result["error"]:
            st.error("The chart could not be made: " + result["error"])
        else:
            col1, col2 = st.columns(2)
            col1.subheader("Chart V1")
            col1.image(result["v1_path"])
            if result["v2_path"]:
                col2.subheader("Chart V2 (improved)")
                col2.image(result["v2_path"])
            else:
                col2.warning("V2 failed to run, so only V1 is shown.")

            st.subheader("Critic feedback")
            st.write(result["feedback"])

            st.subheader("Insights")
            st.write(result["insights"])
