import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "mistral"

class RAGExplainer:
    """
    Retrieval-Augmented Explanation module.
    Generates farmer-friendly explanations based on:
    - Disease knowledge base
    - Model severity prediction
    - Decision support rules
    """

    def __init__(self, model=MODEL_NAME):
        self.model = model

    def explain(self, kb_entry: dict, username: str = "Farmer") -> str:
        """
        Generate a severity-aware explanation with personalization.
        
        Args:
            kb_entry (dict): The disease data and prediction details.
            username (str): The name of the user to address.
        """

        # ==============================
        # PROMPT (STRICT & CONTROLLED)
        # ==============================
        prompt = f"""
You are an agricultural assistant for farmers. Address the user as "{username}".
ONLY use the information provided below.
DO NOT add new treatments, chemicals, or advice.
DO NOT speculate beyond the given data.

Crop: {kb_entry['crop']}
Disease: {kb_entry['disease']}
Health Status: {kb_entry['health_status']}
Severity Level: {kb_entry['severity']}

Symptoms:
{kb_entry['symptoms']}

Cause:
{kb_entry['cause']}

Chemical Treatment:
{kb_entry['treatment_chemical']}

Organic Treatment:
{kb_entry['treatment_organic']}

Prevention:
{kb_entry['prevention']}

Additional Notes:
{kb_entry['notes']}

Explanation rules:
- Start by addressing {username} directly and politely.
- If severity is Severe, clearly warn {username} that immediate attention is required.
- If severity is Moderate, advise {username} to use timely treatment and close monitoring.
- If severity is Early, reassure {username} and emphasize prevention.
- Clearly state the severity level.
- Use simple, clear language suitable for farmers.
- Do NOT invent new solutions or chemicals.
- The best regard {username}

Explain the situation clearly to {username}.
"""

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False
        }

        # ==============================
        # LLM REQUEST
        # ==============================
        try:
            response = requests.post(
                OLLAMA_URL,
                json=payload,
                timeout=60
            )
            response.raise_for_status()
            return response.json()["response"]
        except Exception as e:
            return f"Error generating explanation for {username}: {str(e)}"