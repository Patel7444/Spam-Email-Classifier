import joblib

# Load the trained model
model = joblib.load(r"C:\Users\Arth patel\OneDrive\Attachments\Desktop\AI ML\spam email classifier\model\saved_model.pkl")

while True:
    print("\n---------------------------------------")
    text = input("Enter email message (or type 'exit' to stop): ")

    if text.lower() == "exit":
        print("Exiting spam classifier...")
        break

    # Predict
    result = model.predict([text])[0]

    # Output
    if result == 1:
        print("Result: 🚫 SPAM")
    else:
        print("Result: ✅ NOT SPAM")
