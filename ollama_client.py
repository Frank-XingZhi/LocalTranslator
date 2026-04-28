import requests
import time

def chat_ollama(messages, model, config, temperature):
    url = config["api_url"]

    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": float(temperature),
            "num_predict": config.get("max_tokens", 4096)
        }
    }

    for attempt in range(config.get("max_retries", 3)):
        try:
            res = requests.post(url, json=payload, timeout=config.get("timeout", 300))
            res.raise_for_status()
            return res.json()["message"]["content"]
        except Exception as e:
            time.sleep(1)

    return None