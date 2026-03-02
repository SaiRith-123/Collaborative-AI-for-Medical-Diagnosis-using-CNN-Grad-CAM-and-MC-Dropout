import os

def doctor_review(ai_prediction, uncertainty):

    confidence = ai_prediction.max().item()
    uncertainty_score = uncertainty.mean().item()

    print("\n===== AI DIAGNOSTIC REPORT =====")
    print(f"Prediction Confidence: {confidence:.2f}")
    print(f"Uncertainty Score: {uncertainty_score:.4f}")

    # Escalation rule
    if confidence < 0.60 or uncertainty_score > 0.05:
        print("⚠ HIGH UNCERTAINTY — Mandatory Senior Radiologist Review Required.")

    decision = input("Doctor: Confirm (c) or Override (o)? ")

    if decision.lower() == 'o':
        new_label = input("Enter correct label (0=Benign, 1=Malignant): ")
        log_override(confidence, new_label)
        return int(new_label)

    return ai_prediction.argmax().item()


def log_override(confidence, new):
    os.makedirs("logs", exist_ok=True)

    with open("logs/override_log.txt", "a") as f:
        f.write(f"Confidence:{confidence}, Doctor:{new}\n")

def calculate_disagreement():
    try:
        with open("logs/override_log.txt", "r") as f:
            lines = f.readlines()
            print(f"\nTotal Overrides Recorded: {len(lines)}")
    except:
        print("No overrides yet.")