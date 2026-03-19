import pandas as pd

class TreatmentRecommender:
    def __init__(self, csv_path):
        self.df = pd.read_csv(csv_path)

    def recommend(self, disease_name, confidence):
        row = self.df[self.df["disease"] == disease_name]
        
        if row.empty:
            return {
                "status": "unknown",
                "message": "No treatment information available."
            }

        row = row.iloc[0]
        
        if confidence >= 0.85:
            severity = "Severe"
        elif confidence >= 0.70:
            severity = "Moderate"
        else:
            severity = "Early"
            
        result = {
            "status": "ok",
            "disease": disease_name,
            "crop": row["crop"],
            "health_status": row["health_status"],
            "confidence": round(confidence * 100, 2),
            "severity": severity,
            "symptoms": row["symptoms"],
            "cause": row["cause"],
            "treatment_chemical": row["treatment_chemical"],
            "treatment_organic": row["treatment_organic"],
            "prevention": row["prevention"],
            "notes": row["notes"]
        }
        
        if row["health_status"].lower() == "healthy":
            result["advice"] = "The plant is healthy. No treatment is required."
            return result
        
        if "viral" in row["cause"].lower():
            result["treatment_chemical"] = "Chemical treatment is ineffective for viral diseases."
            result["treatment_organic"] = "Remove infected plants to prevent spread."

        if severity == "Severe":
            result["urgency"] = "Immediate action is recommended to prevent crop loss."

        if row.empty:
            return {
                "status": "unknown",
                "message": "No treatment information available."
            }
        # Confidence warning
        if confidence < 0.6:
            result["warning"] = (
                "Low prediction confidence. Please consult an agricultural officer."
            )

        return result