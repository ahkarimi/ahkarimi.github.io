---
layout: page
seo_title: Persian Speech Recognition with DeepSpeech2 and KenLM | Amir Hossein Karimi
title: Persian Speech Recognition
description: Adapting a language model to specialist vocabulary and reducing transcription errors.
# img: assets/img/3.jpg
importance: 8
category: Work
---

Persian medicine names were a challenge for Amerandish’s speech recognition system. We collected specialist text and used it to adapt the language model in our DeepSpeech2 pipeline.

We also revisited the general language model. Cleaning spelling errors from the corpus and tuning KenLM parameters reduced word error rate by **20%**.

For a different approach that works on the transcript itself, see [how I use BERT to flag noise in ASR output]({{ '/blog/2024/remove-noise-from-text/' | relative_url }}).
