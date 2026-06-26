import json
import datetime

log = []

def validate_input(query):
    if not query or not query.strip():
        return False, "Input is empty. Please ask a question."

    if len(query.strip()) < 5:
        return False, "Input is too short. Please ask a proper question."

    if len(query.strip()) > 500:
        return False, "Input is too long. Please keep your question under 500 characters."

    return True, "Valid"

def build_context(results, max_chars=1500):
    context = ""
    for r in results:
        chunk = f"[Page {r['page']}]\n{r['text']}\n\n"
        if len(context) + len(chunk) > max_chars:
            continue
        context += chunk
    return context

def log_query(question, answer, latency, total_tokens, cost, groundedness):
    entry = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "question": question,
        "answer": answer,
        "latency_seconds": latency,
        "total_tokens": total_tokens,
        "estimated_cost_usd": round(cost, 8),
        "groundedness_score": groundedness
    }
    log.append(entry)

    with open("logs/query_log.json", "w") as f:
        json.dump(log, f, indent=2)

    return entry