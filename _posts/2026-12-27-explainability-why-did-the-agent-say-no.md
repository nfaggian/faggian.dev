---
title: "Explainability: why did the agent say no?"
description: "An agent rejects a $400 dinner and the manager has to say why. The log needs to answer three questions: what it saw, which rule it used, and how often it's right on cases like this."
tags: [agents, production, evaluation]
series: production
part: 3
interactive: true
glossary: [explainability, interpretability, faithfulness, probability-calibration, shadow-deployment, golden-set, human-in-the-loop]
reading: [phillips-2021-explainable, chen-2025-cot-faithfulness, xiong-2024-uncertainty, kaddour-2026-overconfidence, deshpande-2025-trail, lindsey-2025-biology]
---

Say an agent checks expense claims. It rejects a $400 dinner, and the person who paid for it asks their manager why.

The manager didn't make the decision, but they have to explain it. If all they've got is "the agent said no", they can't. So before an agent makes decisions like this for real, I think it's worth working out what the manager would say.

That's what I mean by [explainability](/blog/glossary/#explainability) in this post. Some people will think of looking inside the model to see how it works. That's different. It's called [interpretability](/blog/glossary/#interpretability), and it's interesting research, but it's early. Anthropic's researchers said one of their methods gave them satisfying insight on about a quarter of the prompts they tried ([Lindsey et al., 2025](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)). The manager needs something simpler, which is a log of the decision that they can read.

I think that log has to answer three questions. What did the agent see? Which rule did it lean on? How often is it right on cases like this?

<div class="ex" data-ex="claim"></div>

## What did the agent see?

Keep the claim form and the receipt as they were when the agent decided, and keep what the agent took from each one. In the example it took the total from the receipt and the number of people from the form. The form says two people, so that's $200 each.

Now say the receipt has five mains on it. The dinner was really $80 each, and the form was filled in wrong. With the log, the manager can see that and fix it. Without it, that claim looks the same as one that should have been rejected.

## Which rule did it lean on?

Here it's the meals limit, $100 a person. If the rule is in the log, the manager can look it up and check that $200 each really does break it.

You could just ask the model to explain itself. It'll give you a reason, and the reason will probably sound fine, but it may not be what drove the answer. Researchers at Anthropic tested this by putting hints into exam-style questions. When a hint changed the answer, Claude 3.7 Sonnet's written reasoning owned up to using it about 25% of the time, and DeepSeek R1's about 39% ([Chen et al., 2025](https://arxiv.org/abs/2505.05410)). Those are older models and expense claims aren't exam questions, so I wouldn't use the numbers here. But it's a good reason to check that an explanation is [faithful](/blog/glossary/#faithfulness) before you pass it on.

To be fair, people aren't great at this either. When the US standards agency NIST looked at the research, it concluded that people's explanations of their own decisions are largely unreliable ([Phillips et al., 2021](https://doi.org/10.6028/NIST.IR.8312)). So I'd log things you can check, like the receipt and the rule, and treat the model's own explanation as extra.

## How often is it right on cases like this?

The obvious third question is "how sure was it?", and most models will give you a number if you ask. I don't think we can really trust it.

When a model says it's 90% sure, that's just a claim, and nobody has checked it. In one study, a model was shown a finished code fix, written by another agent running on the same model, and asked how likely it was to be correct. One model's guesses averaged 77%, and only 22% of the fixes were right. All three models they tested were too confident ([Kaddour et al., 2026](https://arxiv.org/abs/2602.06948)). An earlier study found that models mostly said somewhere between 80% and 100%, and were right a lot less often than that ([Xiong et al., 2024](https://arxiv.org/abs/2306.13063)).

What you can trust is a track record. When it said 90%, was it right about 90% of the time? That's [calibration](/blog/glossary/#probability-calibration), and you can only find out by checking. [Shadow mode](/blog/one-more-reader/) is a good place to start, because people are deciding the same claims anyway.

<div class="ex" data-ex="record"></div>

The record only counts for cases like the ones you checked. If the agent is good at everyday lunches, that doesn't tell you much about big dinners. If you've only checked three overseas claims, you don't really know anything about overseas claims yet.

## Where this fits on the path to production

In shadow mode nobody's claim gets rejected by the agent, so it's a safe time to try the log out. Take a few of the agent's decisions, give a manager only the log, and ask them to explain each one. If they can't, the log is missing something.

When you go live, the record helps you decide [when the agent should hand over](/blog/when-should-an-agent-hand-over/). The cut-off is still on how sure the agent says it is, but the record tells you where to put it, and that'll be a different place for lunches and for big dinners. If nobody could explain a decision from the log, a person should be making it.

After that, people will challenge some of the decisions, and each challenge is another case that gets checked. The ones the agent got wrong are worth adding to the [golden set](/blog/golden-sets-go-stale/) as a new slice. I'd keep them out of the track record though, because people mostly challenge the answers they didn't like.

I wouldn't leave the reading to another model yet, either. In a 2025 test on 148 logs from agents, the best model scored 11% at working out both what kind of mistake was made and where it happened ([Deshpande et al., 2025](https://arxiv.org/abs/2505.08638)). Those logs were from agents writing code and looking things up, so an expense claim should be simpler, but I'd still want a person reading some of them.

## What I'd do

- Write the log so the manager can read it, not just the engineers.
- Keep the documents as the agent saw them, what it took from each one, and which version of the rule it used.
- Show the track record next to how sure the agent says it is.
- Keep a separate record for each kind of case, and say how many were checked.
- Try the log on a manager before you go live.
- If the log can't answer all three questions, give the case to a person.

If the manager can't say why, the agent shouldn't be making that decision on its own yet.
