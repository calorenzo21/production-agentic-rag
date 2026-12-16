"""
The course's limits, fixed in code as in its graph's configuration, where its model, top_k and Search mode are fixed too:
here, the question's settings run every step (README.md).
"""

# The scope judgement's threshold: a question that scores at least this, from 0 to 100, is in scope.
GUARDRAIL_THRESHOLD = 60
# How many Searches the agent runs at most, the first and those of its Rephrased questions.
MAX_RETRIEVAL_ATTEMPTS = 2
