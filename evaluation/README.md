# Ragas Evaluation Setup

This directory contains the scripts and data for evaluating the RAG pipeline using the [Ragas](https://github.com/explodinggradients/ragas) framework.

## Structure

- `evaluate_rag.py`: The main script to run the evaluation.
- `sample_data.json`: A sample dataset in the format expected by the script.
- `evaluation_results.csv`: (Generated) The output of the evaluation containing scores for each sample.

## Usage

1.  **Prepare your data**:
    Create a JSON file (e.g., `my_pipeline_results.json`) with the following keys:
    - `question`: List of user queries.
    - `answer`: List of generated answers from your RAG app.
    - `contexts`: List of lists (chunks retrieved for each query).
    - `ground_truth`: List of expected correct answers.

    *Note: You can use `sample_data.json` as a template.*

2.  **Environment Variables**:
    Ensure your `.env` file in the project root contains a valid `OPENAI_API_KEY`. Ragas uses OpenAI models (GPT-4/3.5) as the "Judge" by default.

3.  **Run the Evaluation**:
    Execute the script from the project root:

    ```bash
    python evaluation/evaluate_rag.py
    ```

4.  **Analyze Results**:
    Check the console output for a summary score.
    Open `evaluation_results.csv` to see granular scores (Faithfulness, Relevance, Precision, Recall) for each question.

## Customization

To use different metrics or a different LLM (like Azure OpenAI), modify the `evaluate_rag.py` script.
