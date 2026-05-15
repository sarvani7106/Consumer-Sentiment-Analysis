import pandas as pd
from textblob import TextBlob
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# Load dataset
data = pd.read_csv("reviews.csv")

# Function to classify sentiment
def get_sentiment(text):
    analysis = TextBlob(text)
    polarity = analysis.sentiment.polarity

    if polarity > 0:
        return "Positive"
    elif polarity < 0:
        return "Negative"
    else:
        return "Neutral"

# Apply sentiment analysis
data["Sentiment"] = data["review"].apply(get_sentiment)

# Display results
print("\nConsumer Sentiment Analysis Results:\n")
print(data)

# Count sentiments
sentiment_counts = data["Sentiment"].value_counts()

# Plot graph
plt.figure(figsize=(6,4))
sentiment_counts.plot(kind='bar')
plt.title("Consumer Sentiment Analysis")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.show()

# Generate Word Cloud
text = " ".join(review for review in data.review)

wordcloud = WordCloud(width=800, height=400,
                      background_color='white').generate(text)

plt.figure(figsize=(10,5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis("off")
plt.title("Most Frequent Consumer Words")
plt.show()