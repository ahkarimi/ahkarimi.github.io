---
layout: post
title: How to Clean ASR Transcripts with BERT
date: 2024-11-01 15:09:00
description: Use Python and a masked language model to flag filler words in speech recognition transcripts, tune a threshold and check for lost names or numbers.
tags: noise_filtering text_cleaning
categories: NLP
featured: true
thumbnail: assets/img/blog/2024/orbital-aurora.jpg
thumbnail_alt: Green aurora above Earth’s cloud cover and scattered city lights
---

{% include figure.liquid loading="eager" width=1280 height=852 sizes="(min-width: 930px) 900px, 95vw" path=page.thumbnail alt=page.thumbnail_alt class="img-fluid rounded z-depth-1" %}
<div class="caption">An aurora over Earth at night. <a href="https://commons.wikimedia.org/wiki/File:Image_of_aurora_at_night_from_the_ISS_01.jpg">Scott Kelly / NASA, ISS046-E-15697</a> (public domain).</div>

Take a call transcript that reads “Hi, uh, I aaa want to, um, order a pizza.” For an intent classifier, the words *order a pizza* matter most. A hesitation might matter a great deal to someone studying how people speak. The first decision is what the transcript will be used for.

In this Python walkthrough, I use BERT to flag unusual tokens in automatic speech recognition (ASR) transcripts. The difficult part is deciding which ones to remove. A rare surname can surprise a language model just as much as a stray “aaa”.

## How masked token scoring works

Mask one token at a time and ask BERT how likely the original token is given its neighbours. The code below keeps tokens above a probability threshold and reconstructs the text from those that remain. For a first pass, compare the result with the original transcript and review what disappeared.

## Cleaning a transcript in Python

```python
from transformers import PreTrainedTokenizerFast, AutoModelForMaskedLM
import torch
model_name='google-bert/bert-base-uncased' # you can use any MLM model from Huggingface

tokenizer = PreTrainedTokenizerFast.from_pretrained(model_name)
model = AutoModelForMaskedLM.from_pretrained(model_name)

text = "Hi, uh, I aaa want to, um, order a pizza."
tokens = tokenizer.tokenize(text)
token_ids = tokenizer.convert_tokens_to_ids(tokens)

input_ids = torch.tensor([token_ids])

# Mask each token one by one and get the model's prediction for the masked token
def filter_tokens_with_threshold(input_ids, tokens, threshold=0.001):
    valid_tokens = []
    
    for i, token_id in enumerate(input_ids[0]):
        
        masked_input_ids = input_ids.clone()
        masked_input_ids[0, i] = tokenizer.mask_token_id  # Mask the current token
        
        # Get model predictions for the masked token
        with torch.no_grad():
            outputs = model(masked_input_ids)
        
        logits = outputs.logits[0, i]
        
        probabilities = torch.softmax(logits, dim=-1)
        
        token_prob = probabilities[token_id].item()
        
        # Keep the token if its probability is above the threshold
        if token_prob > threshold:
            valid_tokens.append(tokens[i])
    
    return valid_tokens

filtered_tokens = filter_tokens_with_threshold(input_ids, tokens, threshold=0.0002)

filtered_text = tokenizer.convert_tokens_to_string(filtered_tokens)

print(f"Filtered text: {filtered_text}")
```
<br />
<br />

## How the code works

**1. Loading the Pre-trained Model and Tokenizer**
We begin by loading a pre-trained tokenizer and a masked language model (MLM) from the Hugging Face library. The `model_name` would be a model that suits your language needs (for example, `bert-base-uncased` for English).

```python
tokenizer = PreTrainedTokenizerFast.from_pretrained(model_name)
model = AutoModelForMaskedLM.from_pretrained(model_name)
```
<br />

**2. Tokenizing the Input Text**
Next, we break the input text into tokens. These tokens are then converted into token IDs, which is how the model understands the text.

```python
tokens = tokenizer.tokenize(text)
token_ids = tokenizer.convert_tokens_to_ids(tokens)
```
<br />

**3. Creating Input Tensors**
We convert the list of token IDs into a tensor, which is the format expected by the PyTorch-based model.

```python
input_ids = torch.tensor([token_ids])
```
<br />

**4. Masking Tokens and Predicting**
Here’s where the magic happens. For each token, we temporarily mask it and ask the model to predict what should be in its place. The model’s output gives us probabilities for every possible token. If the model's prediction for the original token is above a set threshold, we keep the token; otherwise, it’s discarded as noise.

```python
masked_input_ids[0, i] = tokenizer.mask_token_id  # Mask the current token

outputs = model(masked_input_ids)
logits = outputs.logits[0, i]
probabilities = torch.softmax(logits, dim=-1)
token_prob = probabilities[token_id].item()

if token_prob > threshold:
    valid_tokens.append(tokens[i])
```
<br />

**5. Filtering with a Threshold**
We define a threshold to decide which tokens to keep. This threshold can be fine-tuned depending on how strict we want the filtering to be. Lower thresholds may retain more tokens, while higher thresholds may strip away more noise.

**6. Reconstructing the Clean Text**
Finally, we take the remaining valid tokens and convert them back into a readable string format.

```python
filtered_text = tokenizer.convert_tokens_to_string(filtered_tokens)
```
<br />
<br />

## How to choose a threshold

The example uses `0.0002` as a starting point. On a small set of manually reviewed calls, mark both the fillers you would remove and the words you need to preserve. Try several thresholds and count how many fillers survive and how many meaningful tokens disappear.

I’d pay particular attention to negations, names and order numbers. Dropping “um” from “I, um, don’t want to cancel” leaves the intent intact. Dropping “don’t” reverses the request. Check the intent classifier on the original and filtered transcripts before deciding whether to use the filter.

If the recognizer consistently mishears specialist terms, the problem may start earlier in the pipeline. I describe that case in my [work on Persian speech recognition]({{ '/projects/8_projects/' | relative_url }}).
