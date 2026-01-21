import asyncio
import json
import os
import sys

# Add project root to path so we can import src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.core.rlm_engine import run_rlm_query
from src.core.models import init_models

# Initialize models (needed for embeddings/LLM)
init_models()

async def capture_data():
    print("Starting Data Capture...")
    
    # Define Test Cases
    # These questions are based on the codebase logic we observed.
    test_cases = [
    {
        "question": "What is the central theme that unifies the Epic of Gilgamesh according to the introduction?",
        "ground_truth": "The epic is unified by the theme of the fear of death, expressed through Gilgamesh’s struggle for immortality—first through heroic deeds and lasting fame, and later through a futile quest for eternal life."
    },
    {
        "question": "Who is believed to have given the Babylonian epic its standard form, and when did he likely live?",
        "ground_truth": "The standard version of the epic is traditionally attributed to the scholar Sin-liqe-unninni, who likely lived between the thirteenth and eleventh centuries BC."
    },
    {
        "question": "What does the title 'He who saw the Deep' refer to?",
        "ground_truth": "‘He who saw the Deep’ is the ancient title of the standard Babylonian version of the epic, derived from its opening line and referring to Gilgamesh’s journey to the limits of human knowledge."
    },
    {
        "question": "How many tablets make up the standard Babylonian version of the Epic of Gilgamesh?",
        "ground_truth": "The standard Babylonian epic is composed of eleven tablets, with a twelfth tablet appended that is a translation of part of a Sumerian poem rather than a true continuation of the epic."
    },
    {
        "question": "Why is Tablet XII generally considered separate from the main epic narrative?",
        "ground_truth": "Tablet XII is a line-by-line Akkadian translation of a Sumerian poem and does not logically continue the story, having been attached later because it was related material."
    },
    {
        "question": "What role did King Ashurbanipal play in the preservation of the Epic of Gilgamesh?",
        "ground_truth": "King Ashurbanipal assembled vast royal libraries at Nineveh, where multiple copies of the epic were preserved, making them crucial to modern reconstruction of the text."
    },
    {
        "question": "What is the relationship between the Sumerian poems and the Babylonian Epic of Gilgamesh?",
        "ground_truth": "The Sumerian poems are independent narrative tales that predate the Babylonian epic and served as source material, but they do not form a unified epic themselves."
    },
    {
        "question": "Why is the Epic of Gilgamesh considered a 'damaged masterpiece'?",
        "ground_truth": "Large portions of the text are missing or fragmentary due to the broken condition of clay tablets, leaving gaps that remind readers the epic is incomplete and subject to future discoveries."
    },
    {
        "question": "What literary and cultural purposes did the Epic of Gilgamesh serve in ancient Mesopotamia?",
        "ground_truth": "The epic functioned as moral instruction on kingship, human responsibility, friendship, fame, and mortality, and was valued as guidance beneficial for royal administration."
    },
    {
        "question": "Why do new translations of the Epic of Gilgamesh continue to appear?",
        "ground_truth": "New translations arise because additional tablet fragments continue to be discovered, improving textual completeness and allowing more accurate reconstructions of the epic."
    },
    {
        "question": "What central hypothesis does Erich von Däniken propose in Chariots of the Gods?",
        "ground_truth": "The author proposes that extraterrestrial beings visited Earth in prehistoric times and were interpreted by early humans as gods, influencing human civilization and culture."
    },
    {
        "question": "Why does the author argue that traditional archaeology is insufficient?",
        "ground_truth": "He claims archaeology relies too heavily on fixed assumptions and should incorporate modern scientific disciplines such as physics, astronomy, and chemistry to reinterpret ancient evidence."
    },
    {
        "question": "What does the author suggest the Nazca Lines were used for?",
        "ground_truth": "The author suggests the Nazca Lines may have served as landing strips or signals for extraterrestrial spacecraft rather than roads or religious symbols."
    },
    {
        "question": "How does the book interpret ancient myths and religious texts?",
        "ground_truth": "Ancient myths and religious texts are interpreted as distorted historical accounts of encounters between humans and technologically advanced extraterrestrial visitors."
    },
    {
        "question": "What argument does the author make using the Piri Reis maps?",
        "ground_truth": "He argues that the accuracy of the Piri Reis maps implies they were derived from aerial or space-based observations, which he claims were impossible for ancient humans."
    },
    {
        "question": "How does von Däniken explain advanced astronomical knowledge in ancient cultures?",
        "ground_truth": "He claims such knowledge was either taught or directly provided by extraterrestrial visitors possessing superior scientific understanding."
    },
    {
        "question": "What is the author's interpretation of ancient technological artifacts such as batteries and metal alloys?",
        "ground_truth": "The author argues these artifacts indicate access to advanced technology that ancient civilizations could not have independently developed."
    },
    {
        "question": "What role does space travel play in the author’s reasoning?",
        "ground_truth": "Space travel is presented as the unifying explanation that connects ancient structures, myths, technological anomalies, and astronomical knowledge."
    },
    {
        "question": "How does the book describe humanity’s place in the universe?",
        "ground_truth": "Humanity is portrayed as a minor and relatively recent civilization within a vast universe potentially populated by older and more advanced intelligences."
    },
    {
        "question": "What future research approach does the author advocate?",
        "ground_truth": "He advocates for interdisciplinary scientific investigations to reassess ancient history with openness to extraterrestrial explanations."
    },
    {
        "question": "How does the author frame his claims in relation to scientific certainty?",
        "ground_truth": "He presents his ideas as speculative but argues they deserve serious consideration rather than dismissal by orthodox science."
    }

    ]


    captured_data = {
        "question": [],
        "answer": [],
        "contexts": [],
        "ground_truth": []
    }

    for case in test_cases:
        q = case["question"]
        print(f"Querying: {q}")
        
        # Run the RLM Pipeline
        # We use a dummy session_id "eval_session"
        result = await run_rlm_query(query=q, session_id="eval_session", chat_history=[])
        
        answer = result["answer"]
        context_str = result["context"]
        
        # Ragas expects contexts as a list of strings (chunks)
        # Our system returns a single big string, so we'll wrap it in a list [context_str]
        # Or split it if it has "--- Iteration" markers, but keeping it simple is fine.
        contexts = [context_str]

        print(f"Generated Answer: {answer[:100]}...")
        
        captured_data["question"].append(q)
        captured_data["answer"].append(answer)
        captured_data["contexts"].append(contexts)
        captured_data["ground_truth"].append(case["ground_truth"])

    # Save to JSON
    output_path = os.path.join(os.path.dirname(__file__), "live_test_data.json")
    with open(output_path, "w") as f:
        json.dump(captured_data, f, indent=4)
    
    print(f"Data captured and saved to {output_path}")
    return output_path

if __name__ == "__main__":
    # 1. Capture Data
    data_file = os.path.join(os.path.dirname(__file__), "live_test_data.json")
    if not os.path.exists(data_file):
        data_file = asyncio.run(capture_data())
    else:
        print(f"Using existing data file: {data_file}")
    
    # 2. Run Evaluation
    print("\nTriggering Ragas Evaluation...")
    
    # We can import the run_evaluation function from evaluate_rag.py
    # (Assuming it's in the same directory)
    from evaluate_rag import run_evaluation
    
    run_evaluation(data_path=data_file, output_file="evaluation/live_evaluation_results.csv")
