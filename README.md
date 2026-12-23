# Chart, Critique, Repeat

A self-improving data visualization agent built with GenAI. Give it a CSV file and a question in plain English. It draws a chart, reviews it, tries to improve it and explains the result.

## How it works

```mermaid
flowchart TD
    A[CSV + question] --> B[Profile the data]
    B --> C[Coder writes V1 code]
    C --> D[Run code: chart_v1.png]
    D --> E[Critic reviews the code]
    E --> F[Coder writes V2 code]
    F --> G[Run code: chart_v2.png]
    G --> H[Explain: 3-4 insights]
```

If the code crashes, the error is sent back to the model, with up to 2 fix attempts. If V2 still fails, V1 is kept. If V1 fails, the agent stops and reports the error.

## Tech stack

Python, Pandas, Matplotlib, Seaborn, LangChain, Groq (`openai/gpt-oss-120b`)

## Setup

1. Install the packages:

   ```bash
   pip install pandas matplotlib seaborn python-dotenv langchain-groq langchain-core notebook
   ```

2. Get a free API key from [console.groq.com](https://console.groq.com) and put it in a `.env` file:

   ```
   GROQ_API_KEY=your_key_here
   ```

3. Download the [practice data](https://drive.google.com/drive/folders/1neVipSVob_XAXyiHaw-ujF3eyoOUpzCe?usp=sharing) into a folder named `files`.

4. Open the notebook:

   ```bash
   jupyter notebook chart_critique_repeat.ipynb
   ```

   On Mac, Linux or Colab, change `files\\sales_data.csv` in the notebook to `files/sales_data.csv`.

## Usage

```python
result = run_agent(df, "Which region earns the most revenue?")
```

The result holds the two chart paths, the feedback, the insights and any error. Charts are saved in `outputs/`.

## Example: "Show monthly sales for each region"

| V1 | V2 |
| --- | --- |
| ![V1 chart](screenshots/chart_v1.png) | ![V2 chart](screenshots/chart_v2.png) |

In this run V2 was **worse** than V1: it added units sold, which made the chart cluttered and left the legend empty. A second version is not automatically a better one.

## Limitations

- The critic reads the code and data profile, not the chart image.
- Insights are based on the data profile only, which has no monthly or regional totals.
- AI-generated code runs with `exec` and is not sandboxed. Run it only on your own computer.

## Next steps

- Build the Streamlit app
- Test all 5 CSV files and record what fails
- Send the grouped totals to the insights step
