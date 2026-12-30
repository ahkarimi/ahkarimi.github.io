---
layout: post
title: Beyond Correct Answers
seo_title: What Does a Language Model Know? | Amir Hossein Karimi
date: 2026-12-30 00:00:00
description: When a language model corrects a wrong answer, did it know the answer all along? I propose ways to test what it knew before it spoke.
tags: language-models interpretability self-correction
categories: AI
thumbnail: assets/img/blog/2026/south-atlantic-sunset.jpg
thumbnail_alt: A thin band of blue atmosphere above the orange glow of sunset along Earth’s curved horizon
---

*What does it mean for a language model to know something?*

{% include figure.liquid loading="eager" width=1280 height=852 sizes="(min-width: 930px) 900px, 95vw" path=page.thumbnail alt=page.thumbnail_alt class="img-fluid rounded z-depth-1" %}
<div class="caption">Sunset over the South Atlantic. <a href="https://commons.wikimedia.org/wiki/File:Fiery_South_Atlantic_Sunset.jpg">NASA, ISS049-E-49442</a> (public domain).</div>

## A question I thought the model should know

About two years ago, I asked Llama 2 why the sky is blue. I was surprised by how much it struggled with the explanation. At the time I was sure the answer must be somewhere in its weights. How many times had I seen that question answered on the internet? I found it hard to imagine that a model trained on so much text could have missed it.

I tried encouraging the model. I told it to imagine it was a physicist and to think carefully before answering. I asked the question in several different ways. Sometimes I gave the model its own answer back and asked it to look for mistakes. When it corrected itself, I felt that my first intuition had been right.

Today, I am less sure. I had managed to get a better answer, but what had I learned about the first attempt? Perhaps the information was available all along. Perhaps the model worked out part of the explanation while reconsidering it. Or perhaps I had simply given it another chance to be right.

## A monkey, a keyboard and Shakespeare

I recently came across the infinite monkey theorem. Given an unlimited number of independent keystrokes, each drawn from the same distribution with every required character having a positive probability, a monkey typing at random will almost surely produce the complete text of Hamlet eventually.

What interests me is the moment we walk into the room. We see the play on the screen. How much could we say about the monkey’s knowledge of Shakespeare if the text were all we had to go on?

Now imagine a language model producing exactly the same play. Each token depends on the preceding text and on patterns learned during training. The probability of producing the play could be enormously different for the two systems. Still, the text on the screen would be identical.

Suppose we knew that the model had never encountered Shakespeare or anything derived from his work during training. A verbatim reproduction would be so surprising that I would first question how we had established that exclusion. Even if we could establish it, I would hesitate to infer an understanding of the play from that one performance.

I would be more persuaded if the model could reconstruct missing passages, explain a metaphor in the context of a scene and recognise when I attributed a line to the wrong character. I would ask each question in a fresh conversation. Otherwise, I might just be measuring how well the model reads the play I had left in front of it.

## What changes on the second attempt?

I would call reliable performance across those tasks a form of functional knowledge. That still leaves open when and how the model acquired it. We often learn something in the process of trying to explain it. Why assume that everything a model says at the end of an explanation was available to it at the beginning?

### Asking the same question differently

I would start with the question about the sky. I would ask for an explanation in several ways, keeping the information supplied by each prompt as similar as possible. Then I would ask why the sky near the setting sun often appears red, and what the daytime sky might look like on a world without an atmosphere.

These are two different tests. A paraphrase tells me how much the answer depends on wording. The sunset question asks whether the model can use a related physical principle in a different setting. I would score these separately. A model could repeat the same mistake with remarkable consistency.

Before collecting responses, I would specify what a satisfactory explanation needs to get right. For the blue sky, I would look for a connection between the stronger scattering of shorter visible wavelengths by air molecules and the light reaching an observer looking away from the Sun. Simply mentioning Rayleigh scattering would earn little credit if the explanation reversed the wavelength dependence.

I would repeat this procedure across groups of questions and record the proportion of correct responses for each wording. I would keep the model and sampling settings fixed, and set aside some formulations until the end. Otherwise I could easily spend an afternoon finding a prompt that worked and mistake my own persistence for evidence about the model.

### Giving the model its own answer back

There is something slightly unfair about asking a model to find a mistake. The question itself suggests that there is one. I would give the same neutral instruction to review answers that were initially right and answers that were initially wrong. I would count how often the model spoiled a good answer as well as how often it repaired a bad one.

I would also compare revision with a fresh attempt at the original question under a similar token budget. If both approaches improved the result equally often, I would have little reason to attribute the improvement to the model recognising its own error. Huang and colleagues found that attempts at self-correction without external feedback could even hurt performance on reasoning tasks<sup><a href="#ref-1">[1]</a></sup>.

The cases I would keep for closer study are those in which one wording reliably produces a good explanation and another reliably produces a serious mistake. What differs inside the model before it gives those two answers?

## Looking for evidence inside the model

One example in Anthropic’s work on J-space stayed with me<sup><a href="#ref-2">[2]</a></sup>. While Claude copied a sentence about a painting, researchers could read out intermediate results of an arithmetic task the model had been asked to hold in mind. Nothing about the arithmetic appeared in the copied sentence.

The model had been instructed to do that arithmetic. My question is harder in one respect. When the model gives a wrong explanation, I do not know whether it ever computed the right one.

I would compare activations in an open-weight model at the last prompt token, before it generates any part of its answer. I would train a simple probe to recover a relevant relationship, such as which of two wavelengths scatters more strongly. I would vary the order of the alternatives and hold out entire question families during testing. If a probe trained on different phrasings of the same fact succeeds, I may have taught the probe the answer.

### Would changing the representation change the answer?

I often interrupt a coding assistant when I see it heading in the wrong direction. A small suggestion can change how it proceeds. I wonder whether a similarly targeted change inside a model could help it express information already available to it.

Decoding a relationship does not establish that the model uses it<sup><a href="#ref-3">[3]</a></sup>. I would try disrupting the identified representation on successful trials and compare the effect with equally large changes in unrelated directions. I would also check unrelated questions. An intervention that makes the model worse at everything would tell me little about this particular relationship.

The reverse experiment is tempting. Take an activation from a correct response and transfer it into a failing one. But what if I have just supplied the answer? I would put more weight on a steering direction learned from other facts and evaluated on unseen ones. Even then, it might help the model reason afresh.

### Testing the explanation itself

I would first test the method in a fictional world of cities and countries. I could teach the model some capital cities directly, make other answers derivable from supplied relationships and assign the remaining capitals randomly in a private answer key. If a probe consistently recovered those hidden assignments above chance on independent worlds, I would suspect leakage in my experiment.

This would give me a way to challenge my method. It would still leave me with the task of establishing which taught facts the model could reliably use. That is the part I took for granted when I first asked about the sky.

## What would change my mind?

I began with a fairly strong intuition. If I could get a model to explain something correctly after a few attempts, I assumed the answer had been there all along. I now think the most useful result of the experiment might be discovering how often that intuition fails.

Consider a model that answers incorrectly, revises its answer and then succeeds on related questions. If the relevant relationship becomes decodable only after the model has generated several intermediate steps, I would take seriously the possibility that the model worked something out during revision. I could not rule out an earlier representation that my probe missed.

I would find a different pattern more persuasive. Suppose I could recover the relationship before the first answer, even on failed trials. Suppose further that disrupting the representation selectively damaged correct answers, and that an intervention learned on other facts helped the model recover on the failed trials. Together, those observations would give me a reason to investigate a failure of expression.

The monkey at the keyboard is an extreme example. In practice, the alternatives I want to distinguish are much closer together. A model that retrieves an answer and a model that derives it can produce the same sentence. They may even give equally convincing accounts of how they got there.

I think of knowledge as a property of the system that produces the answer. The output is where I would start looking for evidence. The question that keeps me interested is what was already available to the system at the moment it got the answer wrong.

## References

1. <span id="ref-1">Jie Huang et al. (2024).</span> [Large Language Models Cannot Self-Correct Reasoning Yet](https://arxiv.org/abs/2310.01798). International Conference on Learning Representations.
2. <span id="ref-2">Anthropic (2026).</span> [A global workspace in language models](https://www.anthropic.com/research/global-workspace). Research report.
3. <span id="ref-3">Yanai Elazar, Shauli Ravfogel, Alon Jacovi and Yoav Goldberg (2021).</span> [Amnesic Probing: Behavioral Explanation with Amnesic Counterfactuals](https://aclanthology.org/2021.tacl-1.10/). Transactions of the Association for Computational Linguistics.

---

**Author’s note.** I developed this essay from my account of working with language models and my questions about knowledge and expression. I used generative AI to help draft and edit the essay and develop the proposed experiments. The experiments are proposals, not reported results.
