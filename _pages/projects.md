---
layout: page
title: Projects
seo_title: Persian NLP and AI Projects | Amir Hossein Karimi
permalink: /projects/
description: Applied AI projects in financial services, Persian search, speech recognition and multimodal dialogue.
nav: true
nav_order: 3
display_categories: [Work, University]
horizontal: false
---

How does a system find the right evidence for an answer? In [Persian product search]({{ '/projects/persian-product-search/' | relative_url }}), I compared keyword and vector retrieval. For a [financial AI assistant]({{ '/projects/financial-ai-assistant/' | relative_url }}), I worked on how a language model uses tool results. I wrote about the trade-offs in [RAG and agentic search]({{ '/blog/2026/rag-failed-in-production/' | relative_url }}).

<div class="projects">
{% if site.enable_project_categories and page.display_categories %}
  <!-- Display categorized projects -->
  {% for category in page.display_categories %}
  <a id="{{ category }}" href=".#{{ category }}">
    <h2 class="category">{{ category }}</h2>
  </a>
  {% assign categorized_projects = site.projects | where: "category", category %}
  {% assign sorted_projects = categorized_projects | sort: "importance" %}
  <!-- Generate cards for each project -->
  {% if page.horizontal %}
  <div class="container">
    <div class="row row-cols-1 row-cols-md-2">
    {% for project in sorted_projects %}
      {% include projects_horizontal.liquid %}
    {% endfor %}
    </div>
  </div>
  {% else %}
  <div class="row row-cols-1 row-cols-md-3">
    {% for project in sorted_projects %}
      {% include projects.liquid %}
    {% endfor %}
  </div>
  {% endif %}
  {% endfor %}

{% else %}

<!-- Display projects without categories -->

{% assign sorted_projects = site.projects | sort: "importance" %}

  <!-- Generate cards for each project -->

{% if page.horizontal %}

  <div class="container">
    <div class="row row-cols-1 row-cols-md-2">
    {% for project in sorted_projects %}
      {% include projects_horizontal.liquid %}
    {% endfor %}
    </div>
  </div>
  {% else %}
  <div class="row row-cols-1 row-cols-md-3">
    {% for project in sorted_projects %}
      {% include projects.liquid %}
    {% endfor %}
  </div>
  {% endif %}
{% endif %}
</div>
