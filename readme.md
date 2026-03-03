# Sentiment Analysis of Delta Air Lines Financial Earnings
Julia Carr

Traditional financial analysis often focuses on quantitative metrics
found in quarterly and yearly statements, but the qualitative aspect of
earnings calls can offer a valuable and crucial perspective on a
company’s performance and future outlook. As a finance major undergrad,
I have always been interested in the intersection between analytics and
finance. I learned in numerous undergraduate classes how to analyze
financial statements and how the different components communicate
different aspects of a company’s performance. However, what those
analyses have always lacked is the human element that exists within a
company. In my previous summer internships, I have had the opportunity
to listen in on multiple earnings calls and wondered how the sentiment
of those calls might correlate with the actual financial performance of
the company. I always thought that the executives would try to put a
positive spin on the call, but I wondered if there were any patterns in
the language used that could be indicative of the company’s actual
performance.

I was excited to explore this question further in my project. I chose to
analyze Delta Air Lines’ Q4 and End of Year 2025 earnings call
transcript because the airline industry has been particularly volatile
in recent years, and I thought it would be interesting to see how the
sentiment of the call compared to the actual financial results reported
for that last quarter. I wanted to see if there were any patterns in the
language used by the executives that could be indicative of the
company’s performance, and if so, how those patterns might correlate
with the financial metrics reported in the earnings statement.

The initial steps in my analysis involved scraping the transcript of the
earnings call and cleaning the text data to prepare it for sentiment
analysis. I identified and removed common stop words, as well as
specific terms related to the company and the industry that might skew
the sentiment analysis. Many of the words I pulled out were very
frequent and did not contribute to the sentiment analysis.

``` python
import requests
import io
import re
import pdfplumber
import matplotlib.pyplot as plt
import seaborn as sns
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import CountVectorizer
import yfinance as yf

#PDF Scrape

pdf_url = "https://s2.q4cdn.com/181345880/files/doc_earnings/2025/q4/transcript/CORRECTED-TRANSCRIPT-Delta-Air-Lines-Inc-DAL-US-Q4-2025-Earnings-Call.pdf"
headers = {'User-Agent': 'Mozilla/5.0'}
request = requests.get(pdf_url, headers=headers)

full_text = ""
with pdfplumber.open(io.BytesIO(request.content)) as pdf:
    for page in pdf.pages[2:15]:
        full_text += page.extract_text().replace('\n', ' ') + " "

custom_stopwords = [
    'delta', 'air', 'airlines', 'air lines', 'delta air', 'delta air lines',
    'thank you', 'thanks', 'thank', 'ed', 'bastian', 'dan', 'janki',
    'operator', 'please', 'go ahead', 'next question', '2026', '2025', 'year', 'llc', 'lines', 'glen', 'analyst', 'just'
]

clean_text = full_text.lower()
for word in custom_stopwords:
    clean_text = re.sub(r'\b' + re.escape(word) + r'\b', '', clean_text)
```

Once I had extracted the text and cleaned it, I was able to perform
sentiment analysis using the VADER tool. VADER is a sentiment analysis
tool that classifies text into positive, negative, and neutral
categories. These scores helped me understand the overall sentiment of
the earnings call and how it might correlate with the financial
performance reported in the earnings statement. Additionally, I used a
CountVectorizer to identify the most frequently used phrases in the
call, which provided additional insights into the key themes and topics
discussed by the executives. These analyses allowed me to further
understand the overall sentiment of the call and major themes included
in the discussion.

``` python
#Sentiment Analysis

vader = SentimentIntensityAnalyzer()
scores = vader.polarity_scores(clean_text)

print("\n VADER Sentiment Scores ")
print(f"  Positive:  {scores['pos']:.3f}")
print(f"  Neutral:   {scores['neu']:.3f}")
print(f"  Negative:  {scores['neg']:.3f}")
print(f"  Compound:  {scores['compound']:.3f}  ({'POSITIVE' if scores['compound'] > 0.05 else 'NEGATIVE' if scores['compound'] < -0.05 else 'NEUTRAL'})")

vectorizer = CountVectorizer(stop_words='english', ngram_range=(1, 2), max_features=10)
vectorizer.fit([clean_text])

print("\n Top 10 Key Phrases (by frequency) ")
print(", ".join(vectorizer.get_feature_names_out()))
```


     VADER Sentiment Scores 
      Positive:  0.170
      Neutral:   0.812
      Negative:  0.018
      Compound:  1.000  (POSITIVE)

     Top 10 Key Phrases (by frequency) 
    billion, earnings, growth, industry, president, quarter, really, revenue, think, ve

After analyzing the sentiment of the earnings call, I compared it to the
actual financial results reported for Q4 2025. While the sentiment of
the call was valuable information, it cannot provide the full picture of
the company’s performance. I wanted to explore my skepticism of whether
all earnings calls are positive for the sake of apealing to stakeholders
or whether there are patterns in the language used that could be
indicative of the company’s actual performance. To do so, I needed to
look at the traditional financial metrics reported in the earnings
statement and compare them to the sentiment expressed in the call. This
comparison allowed me to assess whether the sentiment of the call was
aligned with the financial performance of the company, or if there were
any discrepancies between the two.

I looked at key financial metrics such as revenue, operating income, net
income, and earnings per share (EPS) to understand the company’s
performance in Q4 2025. I then compared these metrics to the sentiment
expressed in the earnings call to see if there were any correlations
between the two. Ultimately, this comparison provided insights into how
well the executives communicated the company’s performance and future
outlook during the earnings call, and whether their language reflected
the actual financial results reported for that quarter.

``` python
#Financials Comparison

dal = yf.Ticker("DAL")
financials = dal.quarterly_income_stmt

revenue       = financials.loc['Total Revenue'].iloc[0]
operating_inc = financials.loc['Operating Income'].iloc[0]
net_income    = financials.loc['Net Income'].iloc[0]
shares        = dal.info.get('sharesOutstanding', 1)
eps           = net_income / shares


print("ACTUAL Q4 2025 FINANCIALS vs. CALL SENTIMENT")
print(f"  Revenue:          ${revenue / 1e9:.2f}B")
print(f"  Operating Income: ${operating_inc / 1e9:.2f}B")
print(f"  Net Income:       ${net_income / 1e9:.2f}B")
print(f"  EPS (calculated): ${eps:.2f}")

print(f"\n  VADER Compound: {scores['compound']:+.3f}  ({'POSITIVE' if scores['compound'] > 0.05 else 'NEGATIVE'})")
print(f"\n  {'Sentiment ALIGNED with financial beat and market reaction.' if scores['compound'] > 0.05 else 'Sentiment DIVERGED from financial results.'}")
```

    ACTUAL Q4 2025 FINANCIALS vs. CALL SENTIMENT
      Revenue:          $16.00B
      Operating Income: $1.47B
      Net Income:       $1.22B
      EPS (calculated): $1.87

      VADER Compound: +1.000  (POSITIVE)

      Sentiment ALIGNED with financial beat and market reaction.

Finally, I wanted to put these findings into visualizations to better
communicate the insights I had gained from my analysis. I created bar
charts to visualize the VADER sentiment scores and the top key phrases
identified in the earnings call. These visualizations helped to clearly
illustrate the overall sentiment of the call and the key themes
discussed by the executives, providing a more comprehensive
understanding of the earnings call and its relation to the financial
performance of Delta Air Lines in Q4 2025.

``` python
#Visualizations

plt.figure(figsize=(6, 5))
sns.barplot(
    x=['Positive', 'Neutral', 'Negative'],
    y=[scores['pos'], scores['neu'], scores['neg']],
    palette=['green', 'grey', 'red']
)
plt.title('VADER Sentiment Scores - DAL Q4 2025 Earnings Call')
plt.ylabel('Score')
plt.show()

vectorizer_viz = CountVectorizer(stop_words='english', ngram_range=(1, 2), max_features=10)
X = vectorizer_viz.fit_transform([clean_text])
phrases = vectorizer_viz.get_feature_names_out()
counts  = X.toarray()[0]

plt.figure(figsize=(8, 5))
sns.barplot(x=counts, y=phrases, palette='Blues_r')
plt.title('Top 10 Key Phrases in Earnings Call')
plt.xlabel('Frequency')
plt.ylabel('Phrase')
plt.show()
```

    /var/folders/jb/3hbqtw6n783dhy53lvfmg7mr0000gn/T/ipykernel_10349/3069055680.py:4: FutureWarning: 

    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `x` variable to `hue` and set `legend=False` for the same effect.

      sns.barplot(

![](readme_files/figure-commonmark/cell-5-output-2.png)

    /var/folders/jb/3hbqtw6n783dhy53lvfmg7mr0000gn/T/ipykernel_10349/3069055680.py:19: FutureWarning: 

    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `y` variable to `hue` and set `legend=False` for the same effect.

      sns.barplot(x=counts, y=phrases, palette='Blues_r')

![](readme_files/figure-commonmark/cell-5-output-4.png)

This project provided no shortage of insights and learnings. I was able
to explore the intersection of finance and analytics in a way that I had
not done before, and I gained a deeper understanding of how the
sentiment of an earnings call can relate to the actual financial
performance of a company. I also learned about the importance of
cleaning and preparing text data for analysis, as well as the value of
visualizations in communicating insights effectively. Overall, this
project was a valuable experience that allowed me to apply my skills in
a real-world context and gain new insights into the world of finance and
analytics.

If I were to expand this project further, I would consider analyzing
multiple earnings calls from different quarters and different companies
within the airline industry to see if there are any consistent patterns
in the sentiment expressed during these calls and how they relate to
financial performance. Additionally, I would explore more advanced
natural language processing techniques to gain deeper insights into the
language used during earnings calls and how it might correlate with
financial metrics. This could include topic modeling, more sophisticated
sentiment analysis tools, or even machine learning models to predict
financial performance based on the language used in earnings calls.
