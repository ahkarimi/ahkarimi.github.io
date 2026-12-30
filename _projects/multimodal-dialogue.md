---
layout: page
seo_title: Multimodal Dialogue with CLIP and GPT-2 | Amir Hossein Karimi
title: Multimodal Task-Oriented Dialogue
description: Combining CLIP and GPT-2 to generate responses from images and conversation history.
importance: 0
category: University
---

Imagine a shopper pointing to a photo and asking, “Does it come in blue?” To answer a follow-up like “What about the smaller one?”, a system has to connect the image to more than one turn of dialogue.

For my MSc thesis at Amirkabir University of Technology, I built a PyTorch model that combined CLIP and GPT-2. I aligned visual and textual representations in a shared embedding space so the model could use the image and conversation history when generating a response.

[Explore the thesis code on GitHub](https://github.com/ahkarimi/MMTOD)
