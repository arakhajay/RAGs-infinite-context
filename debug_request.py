import requests
import json

url = "http://localhost:8000/api/v1/chat"
payload = {
    "query": "Hello, my name is Ajay",
    "session_id": "test_debug",
    "history": []
}

try:
    print(f"Sending request to {url}...")
    response = requests.post(url, json=payload)
    print(f"Status Code: {response.status_code}")
    print(f"Response Text: {response.text}")
except Exception as e:
    print(f"Error: {e}")
