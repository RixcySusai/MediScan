from transformers import pipeline

def summarize_text(text, max_length=200):
    model_name = "facebook/bart-large-cnn"
    summarizer = pipeline("summarization", model=model_name)

    # handle long text by chunking
    chunk_size = 1000
    chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
    
    summary = []
    for chunk in chunks:
        out = summarizer(chunk, max_length=max_length, min_length=30, do_sample=False)
        summary.append(out[0]['summary_text'])
    
    return " ".join(summary)
