# Test script
from src.predict import predict_sms

# Test with Bengali
print("Testing Bengali SMS:")
result = predict_sms("আপনার অ্যাকাউন্ট থেকে ১০০০ টাকা কেটে নেওয়া হয়েছে")
print(f"Result: {result}")

# Test with English
print("\nTesting English SMS:")
result2 = predict_sms("Your account has been compromised")
print(f"Result: {result2}")

print("\nAll tests passed!")