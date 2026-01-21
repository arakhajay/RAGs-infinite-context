import os
import json
import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# Ensure you have your environment variables set, especially OPENAI_API_KEY
from dotenv import load_dotenv
load_dotenv()

def load_data(file_path):
    """
    Loads data from a JSON file.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found: {file_path}")
    
    with open(file_path, 'r') as f:
        data = json.load(f)
    return data

def run_evaluation(data_path="sample_data.json", output_file="evaluation_results.csv"):
    print(f"Loading data from {data_path}...")
    try:
        data_samples = load_data(data_path)
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    dataset = Dataset.from_dict(data_samples)

    metrics = [
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall
    ]

    print("Initializing Ragas components...")
    # Explicitly define LLM and Embeddings to avoid ambiguity
    llm = ChatOpenAI(model="gpt-4o-mini")
    embeddings = OpenAIEmbeddings()

    print("Starting evaluation using Ragas...")
    
    try:
        results = evaluate(
            dataset=dataset, 
            metrics=metrics,
            llm=llm,
            embeddings=embeddings
        )

        print("\nEvaluation Results:")
        print(results)

        df = results.to_pandas()
        df.to_csv(output_file, index=False)
        print(f"\nDetailed results saved to {output_file}")
        
    except Exception as e:
        print(f"Error during Ragas evaluation: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # You can change the data_path to point to your actual RAG pipeline output
    run_evaluation(data_path="evaluation/sample_data.json")
