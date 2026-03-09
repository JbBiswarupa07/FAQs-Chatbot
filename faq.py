import nltk
import string
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

faqs = {
    "What is your return policy?": "You can return products within 7 days.",
    "How can I track my order?": "You can track your order using the tracking ID sent to your email.",
    "Do you offer customer support?": "Yes, we offer 24/7 customer support.",
    "What payment methods are accepted?": "We accept credit card, debit card, and UPI payments."
}
stopwords = set(nltk.corpus.stopwords.words('english'))

def preprocess(text):
    text = text.lower()
    text = "".join([char for char in text if char not in string.punctuation])
    words = nltk.word_tokenize(text)
    words = [word for word in words if word not in stopwords]
    return " ".join(words)
def get_response(user_input):
    questions = list(faqs.keys())
    processed_questions = [preprocess(q) for q in questions]
    processed_input = preprocess(user_input)

    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(processed_questions + [processed_input])

    similarity = cosine_similarity(vectors[-1], vectors[:-1])
    best_match_index = np.argmax(similarity)

    if similarity[0][best_match_index] < 0.3:
        return "Sorry, I don't understand your question."
    else:
        return faqs[questions[best_match_index]]
print("FAQ Chatbot (type 'exit' to quit)\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("Bot:bye!")
        break

    response = get_response(user_input)
    print("Bot:", response)