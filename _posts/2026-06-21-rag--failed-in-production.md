---
layout: post
title: Why RAG Failed in Production and When to Use Agentic Search
date: 2026-06-21 12:00:00
description: A production RAG system missed answers because of split tables, vocabulary gaps and stale indexes. Here’s when I’d try agentic search instead.
tags: rag production
seo_title: RAG vs. Agentic Search in Production | Amir Hossein Karimi
categories: AI
thumbnail: assets/img/blog/2026/orbital-star-trails.jpg
thumbnail_alt: Blue star trails above Earth’s horizon and streaks of city light below
---

{% include figure.liquid loading="eager" width=1280 height=852 sizes="(min-width: 930px) 900px, 95vw" path=page.thumbnail alt=page.thumbnail_alt class="img-fluid rounded z-depth-1" %}
<div class="caption">Star trails and city lights in a composite from the International Space Station. <a href="https://commons.wikimedia.org/wiki/File:International_Space_Station_star_trails_-_JSC2012E039800.jpg">Don Pettit / NASA, JSC2012E039800</a> (public domain).</div>

My retrieval-augmented generation (RAG) demo worked. I had embeddings, a vector database and a clean set of documents. Then a user could ask a perfectly reasonable question and get a passage about almost the right thing. That was harder to catch than an empty result.

I started looking at what the model had actually retrieved. Three failures kept coming up.

## Vocabulary gaps, split tables and stale indexes

The first cracks showed up quietly. Users would ask something completely reasonable — using a slightly different word, or an industry term we hadn't seen in our test set — and the retrieval would come back with something adjacent but wrong. Close enough to look right, but not actually what they needed.

Then came the documents with mixed formats: tables, code snippets, dense paragraphs. Our chunking strategy — which worked beautifully on clean prose — started cutting things in the worst possible places. A table split in half. A code block separated from its explanation. The retrieval system had no idea something was broken.

And then the knowledge base started changing. New versions of documents came in. Old ones were updated. But the index? It remembered the past. Users were getting answers based on information that was months out of date.

Three problems, all painful:

**Chunking is a decision you make once and pay for forever.** A simple fixed-size strategy that works on your test data will quietly fall apart when real-world documents arrive in formats you didn't anticipate.

**Semantic gap is real and hard to close.** Embedding models are good, but they're not mind readers. When a user's vocabulary doesn't match the vocabulary in your documents, similarity search returns things that feel related but aren't.

**Our index lagged behind the documents.** A useful test is to update one fact in a source document and measure how long it takes before a query returns the new version.

---

## How agentic search changes retrieval

In a [2025 discussion of Claude Code](https://news.ycombinator.com/item?id=43163488), Boris Cherny described how agentic search performed better in the team’s tests for their coding tasks. I was curious about what would happen if I gave my system the same freedom to decide where to look next.

Consider a question about where a configuration value comes from. An agent can search for the exact key, inspect the surrounding code and follow an import to the file that defines the default. Each result informs the next search. A single similarity query has to anticipate that whole path.

## Is agentic search a form of RAG?

An agent that retrieves evidence and uses it to generate an answer still fits the broad idea of retrieval-augmented generation. The choice I face is whether to search a prebuilt index, explore the source directly, or combine the two.

For an exact key, I’d start with a literal search. For a conceptual question like “Where does authentication happen?”, I’d want semantic retrieval as well. I explored a similar trade-off when [comparing keyword and hybrid search for Persian products]({{ '/projects/persian-product-search/' | relative_url }}).

## When I’d choose each approach

I don't think RAG is dead. I think most of us — myself included — underestimated how much the surrounding system matters. Chunking strategy, index freshness, evaluation loops, feedback mechanisms. The model is often the least of your problems.

What I'm more interested in now is when each approach actually fits. Static knowledge with stable documents and high query volume? Standard RAG still makes sense. Active codebases, changing data, precision-critical queries? Agentic search starts to look much more attractive. Somewhere in between? Probably a hybrid, with a lot of careful thought about what you're optimizing for.

I'm still figuring it out. But I've stopped assuming that a working demo means a working product.

---

*If you've hit similar walls with RAG in production, I'd genuinely like to hear what you found. My contact is always open.*
