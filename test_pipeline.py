"""
End-to-end integration and smoke test for Speech-to-ISL pipeline.
"""
import sys
from src.inference.pipeline import SpeechToISLPipeline

def main():
    print("Testing Speech-to-ISL Full Pipeline...")
    pipeline = SpeechToISLPipeline()
    test_phrases = [
        "Where is the library?",
        "Can you tell me where the hospital is located?",
        "I need help finding my classroom.",
        "This is an urgent emergency, call a doctor now!",
        "Hello, thank you very much."
    ]

    for p in test_phrases:
        res = pipeline.process(p)
        raw = res["raw_input"]
        cat = res["semantic_category"]
        conf = res["model_confidence"] * 100
        glosses = " -> ".join(res["gloss_sequence"])
        print(f"Input:       {raw}")
        print(f"Category:    {cat} ({conf:.1f}%)")
        print(f"ISL Gloss:   {glosses}")
        print(f"Signs Count: {len(res['signs_timeline'])}")
        print("-" * 50)

    print("All pipeline tests completed successfully!")

if __name__ == "__main__":
    main()
