"""Quick test script for the API."""
import requests
import json

# Test prediction endpoint
test_text = "I feel anxious and cannot sleep."
print(f"Testing with text: '{test_text}'")
print("-" * 60)

response = requests.post(
    "http://127.0.0.1:8000/predict",
    json={"text": test_text}
)

print(f"Status Code: {response.status_code}")
print("\nResponse:")
print(json.dumps(response.json(), indent=2))

