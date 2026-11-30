import json

path = "./data/requests.json"
requests = [
    "The capital of Canada is",
    "The capital of France is",
    "The capital of UK is",
    "The capital of Australia is",
    "The capital of Austria is",
    "The capital of Italy is",
    "The capital of India is",
    "The capital of Pakistan is",
    "The capital of USA is",
    "The capital of China is",
    "The capital of Japan is",
    "The capital of South Korea is",
    "The capital of North Korea is",
    "The capital of Brazil is",
    "The capital of Argentina is",
    "The capital of Sweden is",
    "The capital of Mexico is",
    "The capital of Colombia is",
    "The capital of Morocco is",
    "The capital of Indonesia is",
    "The capital of Netherlands is",
    "The capital of Germany is",
    "The capital of Qatar is",
    "The capital of UAE is",
    "The capital of Norway is",
    "The capital of Greece is",
    "The capital of Afghanistan is",
    "The capital of Sri Lanka is",
    "The capital of South Africa is",
    "The capital of Senegal is",
]

with open(path, "w") as f:
    json.dump(requests, f)



