import requests
import numpy as np
import os 

API_KEY = os.getenv("EURI_API_KEY")

def generate_embeddings(text , model="text-embedding-3-small"):
    url = "https://api.euron.one/api/v1/euri/embeddings"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }
    payload = {"input": text,"model": model}
    response = requests.post(url, headers=headers, json=payload)
    return np.array(response.json()['data'][0]['embedding'])