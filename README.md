# Natural Language Processing with Hugging Face Transformers

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)

Generative AI Guided Project on Cognitive Class by IBM

## Name : [AUGUSTIAN GAUTAMA]

---

## Let's Practice

### Exercise 1 - Sentiment Analysis

```python
# Cell 1 — Twitter-specific model
specific_model = pipeline(model="cardiffnlp/twitter-roberta-base-sentiment")
tweet = "AI tools are changing how we work. Some jobs might disappear, but new ones will emerge. #ArtificialIntelligence #FutureOfWork"
result1 = specific_model(tweet)
print("Twitter model result:", result1)
# Label 0=Negative, 1=Neutral, 2=Positive
```

Result (Twitter-specific model) :

```
Twitter model result: [{'label': 'LABEL_2', 'score': 0.5804679989814758}]
```

```python
# Cell 2 — Default sentiment model (for comparison)
original_model = pipeline("sentiment-analysis")
result2 = original_model(tweet)
print("Default model result:", result2)
```

Result (Default model) :

```
Default model result: [{'label': 'NEGATIVE', 'score': 0.6737053394317627}]
```

Analysis on Exercise 1 :

The two models produced different results for the same tweet about AI and the future of work. The Twitter-specific model (`cardiffnlp/twitter-roberta-base-sentiment`) classified it as **LABEL_2 (Positive)** with a score of 0.58, while the default DistilBERT model classified it as **NEGATIVE** with a score of 0.67. This contrast demonstrates the importance of domain-specific training data. The tweet contains nuanced language — acknowledging both job loss and new opportunities — which the Twitter-trained model handled more accurately, while the general model focused on the negative tone of the word "disappear". This shows that a model trained on tweet-style informal language performs more accurately for social media content.

---

### Exercise 2 - Topic Classification

```python
classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

result = classifier(
    "The government announced a new policy to reduce carbon emissions by 50% before 2030 through renewable energy investments and electric vehicle subsidies.",
    candidate_labels=["politics", "environment", "economics"],
)

print("Labels:", result['labels'])
print("Scores:", [round(s, 4) for s in result['scores']])
print("Top topic:", result['labels'][0])
```

Result :

```
Labels: ['environment', 'politics', 'economics']
Scores: [0.5053, 0.3468, 0.1479]
Top topic: environment
```

Analysis on Exercise 2 :

The zero-shot classification model correctly identified **environment** as the dominant topic with a score of 0.5053, followed by politics (0.3468) and economics (0.1479). This result makes sense because the sentence focuses on carbon emissions and renewable energy, which are core environmental topics. Interestingly, the model also assigned a significant score to "politics" — reflecting that the sentence involves a government policy announcement, showing the model's ability to capture multi-dimensional context. Zero-shot learning is powerful here because the model was never explicitly trained on these exact labels yet still classified the text accurately.

---

### Exercise 3 - Text Generation

```python
generator = pipeline('text-generation', model='gpt2')

result = generator(
    "In the future, artificial intelligence will transform the way humans",
    max_length=50,
    num_return_sequences=3,
    truncation=True
)

print("=== Generated Text Sequences ===")
for i, seq in enumerate(result):
    print(f"\n[Sequence {i+1}]:")
    print(seq['generated_text'])
```

Result :

```
=== Generated Text Sequences ===

[Sequence 1]:
In the future, artificial intelligence will transform the way humans communicate with machines,
giving us the information we need to connect our virtual and real life lives on the Internet.
Artificial intelligence is already advancing faster than any prior technology, and it will be faster than

[Sequence 2]:
In the future, artificial intelligence will transform the way humans think about information.
As the technology takes shape, people will have
```

Analysis on Exercise 3 :

GPT-2 successfully generated coherent and contextually relevant continuations from the AI-themed prompt. Each sequence produces a different narrative direction: the first focuses on human-machine communication and the speed of technological advancement, while the second addresses how AI changes human thinking. This demonstrates GPT-2's ability to generate diverse completions from the same seed text. However, the outputs are sometimes cut abruptly at the `max_length` limit, meaning the model does not always produce grammatically complete sentences. This is a known limitation of causal language models when constrained by token length.

---

### Exercise 4 - Name Entity Recognition

```python
nlp = pipeline("ner", model="Jean-Baptiste/camembert-ner", grouped_entities=True)

sentence = "Elon Musk, the CEO of Tesla and SpaceX, recently visited Paris to attend a conference organized by the United Nations."

ner_results = nlp(sentence)

print("=== Named Entities Found ===")
for entity in ner_results:
    print(f"Entity : {entity['word']}")
    print(f"Type   : {entity['entity_group']}")
    print(f"Score  : {round(entity['score'], 4)}")
    print("---")
```

Result :

```
=== Named Entities Found ===
Entity : Elon Musk
Type   : PER
Score  : 0.9991
---
Entity : Tesla
Type   : ORG
Score  : 0.9947
---
Entity : SpaceX
Type   : ORG
Score  : 0.9950
---
Entity : Paris
Type   : LOC
Score  : 0.9979
---
Entity : United Nations
Type   : ORG
Score  : 0.9947
---
```

Analysis on Exercise 4 :

The NER model successfully identified all five named entities in the sentence with very high confidence scores (all above 0.99). It correctly classified **Elon Musk** as a person (PER), **Tesla**, **SpaceX**, and **United Nations** as organizations (ORG), and **Paris** as a location (LOC). The `grouped_entities=True` parameter was important here as it merged multi-token entities like "Elon Musk" and "United Nations" into single grouped outputs. This shows how NER can be applied in real-world scenarios such as automatically tagging news articles, building knowledge graphs, or extracting structured information from unstructured text.

---

### Exercise 5 - Question Answering

```python
question_answerer = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")

context = """
Indonesia is the world's largest archipelago nation, consisting of over 17,000 islands.
It is located in Southeast Asia and Oceania. The capital city is Jakarta,
but the government is currently moving the capital to a new city called Nusantara,
located in East Kalimantan on the island of Borneo.
"""

question = "Where is the new capital city of Indonesia located?"

result = question_answerer(question=question, context=context)

print("Question :", question)
print("Answer   :", result['answer'])
print("Score    :", round(result['score'], 4))
```

Result :

```
Question : Where is the new capital city of Indonesia located?
Answer   : East Kalimantan
Score    : 0.5834
```

Analysis on Exercise 5 :

The question-answering model correctly extracted **East Kalimantan** as the answer with a confidence score of 0.5834. The answer is indeed accurate based on the context — Nusantara is located in East Kalimantan on the island of Borneo. The moderate confidence score (0.58) may be because the context contains multiple location references (Jakarta, East Kalimantan, Borneo), making the extraction slightly less certain. This exercise demonstrates the extractive nature of the QA model — it does not generate a new answer but identifies the most relevant span of text from the given context, which is a practical approach for information retrieval tasks.

---

### Exercise 6 - Text Summarization

```python
summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6", max_length=60)

text = """
Machine learning is a branch of artificial intelligence that enables computers to learn
from data and improve their performance without being explicitly programmed.
It works by identifying patterns in large datasets and making predictions or decisions
based on those patterns. There are three main types of machine learning: supervised
learning, where the model learns from labeled data; unsupervised learning, where the
model discovers hidden patterns in unlabeled data; and reinforcement learning, where
an agent learns by interacting with an environment and receiving rewards or penalties.
Machine learning is widely used in applications such as image recognition, natural
language processing, recommendation systems, fraud detection, and medical diagnosis.
As data continues to grow exponentially, machine learning is becoming increasingly
important in solving complex real-world problems that were previously impossible for
traditional rule-based programming approaches to handle effectively.
"""

result = summarizer(text, min_length=20, do_sample=False)

print("=== Summary ===")
print(result[0]['summary_text'])
```

Result :

```
=== Summary ===
 Machine learning is a branch of artificial intelligence that enables computers to learn
from data without being explicitly programmed . Machine learning works by identifying
patterns in large datasets and making predictions or decisions based on those patterns .
It is widely used in applications such as image recognition, natural language processing,
recommendation systems,
```

Analysis on Exercise 6 :

The summarization model successfully condensed a multi-paragraph text into a concise summary while retaining the most important information. It correctly identified the core definition of machine learning and its key applications such as image recognition, natural language processing, and recommendation systems. One observation is that the model omitted the explanation of the three types of machine learning (supervised, unsupervised, and reinforcement learning), which was a significant detail in the original text. This is a common trade-off in abstractive summarization — the model prioritizes the most general and widely applicable statements. Overall, the summary is accurate and coherent, making it suitable for quick comprehension of the original document.

---

### Exercise 7 - Translation (English to Chinese)

```python
translator = pipeline("translation", model="Helsinki-NLP/opus-mt-en-zh")

sentences = [
    "Technology is changing our world at an incredible speed.",
    "Indonesia is a beautiful country with thousands of islands.",
    "Artificial intelligence will shape the future of humanity.",
]

print("=== English to Chinese Translation ===")
for sentence in sentences:
    result = translator(sentence, max_length=60)
    print(f"\nEN: {sentence}")
    print(f"ZH: {result[0]['translation_text']}")
```

Result :

```
=== English to Chinese Translation ===

EN: Technology is changing our world at an incredible speed.
ZH: 科技正在以惊人的速度改变我们的世界。

EN: Indonesia is a beautiful country with thousands of islands.
ZH: 印度尼西亚是一个美丽的国家,有数千个岛屿。

EN: Artificial intelligence will shape the future of humanity.
ZH: 人造智慧将决定人类的未来。
```

Analysis on Exercise 7 :

The Helsinki-NLP `opus-mt-en-zh` model produced accurate and natural Chinese translations for all three sentences. For example, "Technology is changing our world at an incredible speed" was correctly translated to "科技正在以惊人的速度改变我们的世界", which is grammatically correct and reads naturally in Chinese. Interestingly, for "Artificial intelligence", the model translated it as "人造智慧" (literally "man-made wisdom") rather than the more commonly used "人工智能" — both are valid but differ in register. This shows that monolingual translation models can produce high-quality results but may have slight lexical variations depending on their training data. The model performed consistently well across different sentence topics and structures.

---

## Analysis on this project

This project provided hands-on experience with seven key NLP tasks using Hugging Face Transformers. Through each exercise, it became clear how pre-trained transformer models can solve diverse real-world language problems with just a few lines of code using the `pipeline()` function. A key takeaway is that **model selection matters** — as demonstrated in Exercise 1, a domain-specific model (trained on tweets) outperforms a general model when applied to social media content. The exercises also highlighted different NLP paradigms: extractive (Question Answering), generative (Text Generation), and classification-based (Sentiment Analysis, Topic Classification, NER). Overall, HuggingFace Transformers provides a powerful and accessible framework for applying state-of-the-art NLP models, making advanced language AI available to developers without needing to train models from scratch.
