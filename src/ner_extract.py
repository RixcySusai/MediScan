from transformers import pipeline

# Medical NER extractor
def extract_entities(text):
    model_name = "d4data/biomedical-ner-all"  # trained for diseases, drugs, anatomy, etc.
    nlp = pipeline("ner", model=model_name, aggregation_strategy="simple")

    if not text.strip():
        return []

    results = nlp(text)
    return results
    

if __name__ == "__main__":
    # Example input text
    text = "The patient was diagnosed with diabetes mellitus and prescribed metformin 500mg daily."

    print("\n📄 Input text:")
    print(text)

    # Run NER
    entities = extract_entities(text)

    print("\n🧾 Extracted Entities:")
    for entity in entities:
        print(f"{entity['entity_group']} → {entity['word']} ({entity['score']:.2f})")
