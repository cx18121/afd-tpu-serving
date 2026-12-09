import concurrent.futures, json, re, sys, urllib.request

model, port, limit, out_path = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
rows = []
for offset in range(0, limit, 100):
    url = f"https://datasets-server.huggingface.co/rows?dataset=openai%2Fgsm8k&config=main&split=test&offset={offset}&length={min(limit - offset, 100)}"
    page = json.load(urllib.request.urlopen(url, timeout=60))["rows"]
    rows += page
    if len(page) < min(limit - offset, 100):
        break

def extract_num(text):
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "")
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else ""

def eval_one(row):
    q = row["row"]["question"]
    gold = extract_num(row["row"]["answer"])
    body = {
        "model": model,
        "temperature": 0,
        "max_tokens": 512,
        "messages": [
            {"role": "system", "content": "Solve the math problem step by step and end with '#### <number>'."},
            {"role": "user", "content": q},
        ],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"http://localhost:{port}/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    reply = json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]["message"]["content"]
    pred = extract_num(reply)
    return pred == gold

with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
    hits = list(pool.map(eval_one, rows))
acc = sum(hits) / len(hits) if hits else 0.0
res = {"n": len(hits), "correct": sum(hits), "accuracy": round(acc, 4), "per_question": [int(h) for h in hits]}
json.dump(res, open(out_path, "w"), indent=2)
print(f"GSM8K_OK n={len(hits)} correct={sum(hits)} accuracy={acc:.4f}")
