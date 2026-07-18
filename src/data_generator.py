import pandas as pd
import random
from .config import DATASET_PATH

def generate_mock_data(num_samples: int = 1000) -> None:
    categories = ["Technical", "Billing", "Logistics", "Feedback"]
    priorities = ["Low", "Medium", "High"]
    
    technical_keywords = ["crash", "bug", "error", "screen broken", "won't turn on", "blue screen", "slow", "network down", "cannot connect"]
    billing_keywords = ["invoice", "charge", "refund", "credit card", "payment", "subscription", "double billed", "receipt", "fee"]
    logistics_keywords = ["shipping", "delivery", "tracking", "lost package", "address change", "where is my order", "arrived late", "wrong item"]
    feedback_keywords = ["great service", "terrible", "improve", "suggestion", "love it", "hate it", "ui is bad", "awesome product", "thanks"]
    
    data = []
    
    # Priority keywords
    prio_keywords = {
        "High": ["urgent", "asap", "immediate", "emergency", "critical", "unacceptable"],
        "Medium": ["soon", "important", "issue", "please check", "when possible"],
        "Low": ["no rush", "minor", "just wondering", "feedback", "suggestion"]
    }
    
    for i in range(num_samples):
        cat = random.choice(categories)
        
        # Assign priority realistically
        if cat == "Technical":
            prio = random.choices(priorities, weights=[0.2, 0.4, 0.4])[0]
            msg = f"I have a problem: {random.choice(technical_keywords)}. Please help! {random.choice(technical_keywords)}"
        elif cat == "Billing":
            prio = random.choices(priorities, weights=[0.1, 0.4, 0.5])[0]
            msg = f"Question about {random.choice(billing_keywords)}. I see a {random.choice(billing_keywords)}."
        elif cat == "Logistics":
            prio = random.choices(priorities, weights=[0.3, 0.5, 0.2])[0]
            msg = f"Regarding {random.choice(logistics_keywords)}. Can you check on my {random.choice(logistics_keywords)}?"
        else: # Feedback
            prio = "Low"
            msg = f"Just wanted to say {random.choice(feedback_keywords)}. {random.choice(feedback_keywords)}."
            
        # Inject priority keywords to make it learnable by the model
        p_word = random.choice(prio_keywords[prio])
        msg = f"{msg} This is {p_word}."
            
        data.append({
            "ticket_id": f"TKT-{1000+i}",
            "message": msg,
            "category": cat,
            "priority": prio
        })
        
    df = pd.DataFrame(data)
    df.to_csv(DATASET_PATH, index=False)
    print(f"Generated {num_samples} tickets at {DATASET_PATH}")

if __name__ == "__main__":
    generate_mock_data()
