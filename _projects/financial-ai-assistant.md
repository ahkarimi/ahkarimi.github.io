---
layout: page
title: Financial AI Assistant
description: How removing a redundant generation step reduced token use by about 30%.
importance: 1
category: Work
---

When a financial assistant calls a tool, the result may already contain everything the user asked for. For example, if someone asks for a closing price, the assistant needs to return the right value for the right instrument and date.

At Mofid Securities, I redesigned the assistant so it could answer directly from tool results. This removed a separate language model call that generated the answer again.

The change reduced token use by approximately **30%**. That figure measures tokens consumed across the workflow. Latency and answer quality are separate questions.

[More about my engineering experience]({{ '/cv/' | relative_url }})
