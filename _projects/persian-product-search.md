---
layout: page
seo_title: Persian Product Search with BGE-M3 and Hybrid Retrieval | Amir Hossein Karimi
title: Persian Product Search
description: Comparing keyword search with dense, sparse and hybrid retrieval at Technolife.
importance: 2
category: Work
---

A shopper might type a precise model number or describe a product in everyday Persian. Exact terms matter in the first case. In the second, the most relevant listing may use different words.

At Technolife, I used keyword search as a baseline and compared three approaches to retrieving products.

- **Dense retrieval** with BGE-M3 represented queries and listings as vectors to capture meaning.
- **Sparse retrieval** with a SPLADE-like model assigned weights to terms, including related terms beyond the original query.
- **Hybrid retrieval** combined lexical and semantic signals.

I evaluated precision and recall separately. Precision asks how many returned products are relevant. Recall asks how many relevant products the search found. A system can improve one while making the other worse.

I explore a related problem in [RAG vs. agentic search]({{ '/blog/2026/rag-failed-in-production/' | relative_url }}). What happens when a single search misses evidence that the answer depends on?
