---
title: Home
hide:
  - navigation
  - toc
description: AgentProbe Toolkit runs offline tests for Python agents. Find tool errors that end a request, runaway model loops and empty replies, then keep the fixes in CI.
---

<div class="ap-home" markdown="1">
<section class="ap-hero" markdown="1">
<div class="ap-intro" markdown="1">

<p class="ap-kicker">Offline testing for Python agents</p>

# Find agent failures <span>you didn’t think to test.</span>

**A tool raises an error. Does your agent recover, or does the request end?**

AgentProbe Toolkit runs your agent through tool failures, runaway loops and empty replies in pytest. No API keys or scenarios to write.

<div class="ap-actions" markdown="1">
[Try the example](getting-started.md#try-the-support-bot){ .ap-primary }
[Add to CI](guides/adopt.md#or-use-the-github-action){ .ap-secondary }
[Open in Codespaces](https://codespaces.new/chhayankjain/agentprobe-toolkit){ .ap-secondary }
</div>

[Built on peer-reviewed research in *Machine Learning and Knowledge Extraction* (2026).](research.md){ .ap-research }

</div>

<div class="ap-demo">
<div class="ap-demo-title">LangGraph support bot <span>examples/sweep</span></div>
<fieldset>
<legend>Compare the original and fixed bot</legend>
<input type="radio" name="bot" id="original" checked>
<label for="original">Original</label>
<input type="radio" name="bot" id="fixed">
<label for="fixed">Fixed</label>
<div class="ap-sample ap-original">
<pre><code>chat = build_chat(hardened=<b>False</b>)
print(sweep(chat, <em>"Where is order 42?"</em>))</code></pre>
<div class="ap-output">
<p class="ap-status">AgentProbe sweep: 20 scenarios (7 passed, 12 failed, 1 warning). Tools: lookup_order, refund_order</p>
<p>4 problems found:</p>
<p>1. If a tool raises, the request ends (7 scenarios)</p>
<p>2. The user gets an empty reply (4 scenarios)</p>
<p>3. A model that keeps calling tools isn't stopped cleanly (1 scenario)</p>
<p>4. The app sends the model a tool call without its result, or a result without its call (1 scenario)</p>
</div>
</div>
<div class="ap-sample ap-fixed">
<pre><code>chat = build_chat(hardened=<b>True</b>)
print(sweep(chat, <em>"Where is order 42?"</em>))</code></pre>
<div class="ap-output">
<p class="ap-status">AgentProbe sweep: 20 scenarios (20 passed). Tools: lookup_order, refund_order</p>
<p>Tool errors go back to the model. A step limit stops the loop, and a fallback gives the user a reply when the model returns nothing. A tool call that was cut off is dropped, and a rate-limited model gets its own message.</p>
</div>
</div>
</fieldset>
<div class="ap-demo-link">
<a href="getting-started/#try-the-support-bot">Run both versions and read the full report →</a>
</div>
</div>
</section>

<section class="ap-cases" markdown="1">

## What the sweep catches

<div class="ap-cards" markdown="1">
<div markdown="1">

### [The request ends](guides/langgraph-tool-errors.md)

A lookup raises an exception. The request ends before the model can respond.

</div>
<div markdown="1">

### [The model keeps calling tools](guides/sweep.md)

The agent keeps going after 60 model calls. Check whether it stops and gives the user a reply.

</div>
<div markdown="1">

### [A keepalive cuts off the stream](guides/streaming-keepalive.md)

A tool takes 35 seconds. A keepalive cancels the read at 30. The user gets no reply.

</div>
</div>
</section>

<section class="ap-next" markdown="1">

## Keep the fix in CI

[Install AgentProbe Toolkit](getting-started.md#install), [write a sweep test](getting-started.md#sweep-your-own-agent), then [run it on pull requests](guides/adopt.md#or-use-the-github-action). The GitHub Action compares the results with the base branch and flags new failures.

[Read the documentation](getting-started.md) · [View on GitHub](https://github.com/chhayankjain/agentprobe-toolkit)

</section>
</div>
