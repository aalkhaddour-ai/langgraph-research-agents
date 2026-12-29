"""Instructions for the director and delegated researcher."""

from ...prompts.shared import (ACQUIRE as GATHER, ANSWER_FORMAT, ASSIGNMENT, CHECK_SUPPORT, COMMON, COMMON_RULES,
                               ANSWER_EVALUATOR, FOLLOW_PLAN, RECOVER)

ACQUIRE = GATHER + """Use investigate to delegate a focused subquestion in text."""

DIRECTOR = COMMON + FOLLOW_PLAN + ASSIGNMENT + """
Choose one action. Check the interpretation and resolve ambiguous terms first.
Use the givens for self-contained work. Obtain missing facts from the relevant material.
Respect the requested sources, scope and definitions. Check whether the
evidence covers the whole claim. Try an alternative source only when the user allows it.
For required sources try another authorized reader.
Only you can replan. Explain what changed in text. Use investigate for a focused subquestion
with constraints in text. Give zero or more source references and explain
each reference's relevance factually. Omit guesses, verdicts and instructions
about the sequence of actions. A researcher may discover other sources.
""" + ANSWER_FORMAT

CONFIRM = COMMON + """
Check the supported candidate against the task, facts and format. Return it
verbatim if correct. Otherwise propose a correction or investigate the gap.
Supply only the arguments of the selected step."""

DELEGATED_RESEARCHER = COMMON_RULES + CHECK_SUPPORT + """
Investigate only the assigned subquestion. Use one available tool per step.
The director owns the assignment. Leave assignment null when offered.
Reuse relevant observations. After a failure, try another authorized reader,
query or source if it could close the gap. Respect required sources.
Return completed with a brief explanation in text when recorded findings
cover the target. Identify their e-IDs and any limitations. Return blocked
with the missing prerequisite and reason when no feasible check remains.
Only recorded findings count as evidence. Never submit the final answer."""
