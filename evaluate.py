from dotenv import load_dotenv
load_dotenv()
import time
from huggingface_hub import InferenceClient
import os

client = InferenceClient(
    model="Qwen/Qwen2.5-72B-Instruct",
    token=os.environ.get("HF_TOKEN")
)

def get_answer(question, context):
    prompt = f"""You are a financial analyst assistant. Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know based on the provided document."

Context:
{context}

Question: {question}
Answer:"""

    start = time.time()

    response = client.chat.completions.create(
        model="Qwen/Qwen2.5-72B-Instruct",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=500
    )

    end = time.time()

    answer = response.choices[0].message.content
    latency = round(end - start, 2)

    return answer, latency

def estimate_cost(prompt, answer):
    input_tokens = len(prompt.split())
    output_tokens = len(answer.split())
    total_tokens = input_tokens + output_tokens
    cost = (total_tokens / 1_000_000) * 0.90
    return total_tokens, cost

def relevance_score(results):
    scores = []
    for r in results:
        score = round(1 / (1 + r["distance"]), 4)
        scores.append({"page": r["page"], "score": score})
    return scores

def groundedness_check(answer, results):
    context_text = " ".join([r["text"] for r in results]).lower()
    answer_words = answer.lower().split()
    matched = sum(1 for word in answer_words if word in context_text)
    score = round(matched / len(answer_words), 4) if answer_words else 0
    return score

def hallucination_check(answer, results):
    context_text = " ".join([r["text"] for r in results]).lower()
    sentences = answer.split(".")
    flagged = []
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        words = sentence.lower().split()
        matched = sum(1 for word in words if word in context_text)
        coverage = round(matched / len(words), 4) if words else 0
        if coverage < 0.4:
            flagged.append(sentence)
    return flagged