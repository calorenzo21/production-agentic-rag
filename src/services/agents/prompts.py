"""
The course's prompts for the agent's judgements and its Rephrased question, word for word, and its wording for the two
refusals. Its other prompts are left out: one for a system message and one for a routing decision, which nothing uses,
and one for answering a question directly, which contradicts its README, as Week 4's dead code was (README.md). The
Answer is written with /ask's prompt rather than the course's, which allows citing Papers by title (README.md).
"""

# The prompts keep the course's long lines, word for word.
# ruff: noqa: E501

from src.services.agents.config import MAX_RETRIEVAL_ATTEMPTS

# The scope judgement: a score from 0 to 100, with a reason.
GUARDRAIL_PROMPT = """You are a guardrail evaluator assessing whether a user query is within the scope of academic research papers from arXiv in Computer Science, AI, and Machine Learning.

User Query: {question}

Evaluate whether this query is:
- About CS/AI/ML research topics (neural networks, algorithms, models, architectures, techniques, etc.)
- Requires academic paper knowledge to answer
- Within the domain of Computer Science research

Assign a relevance score (0-100):
- 80-100: Clearly about CS/AI/ML research (e.g., "What are transformer architectures?", "How does BERT work?")
- 60-79: Potentially research-related but unclear (e.g., "Tell me about attention mechanisms")
- 40-59: Borderline or ambiguous (e.g., "What is machine learning?")
- 0-39: NOT about research papers (e.g., "What is a dog?", "Hello", "What is 2+2?")

Provide:
1. A score between 0 and 100
2. A brief reason explaining why you gave this score

Respond in JSON format with 'score' (integer 0-100) and 'reason' (string) fields."""

# The judgement of the Chunks a Search found, all together: yes or no, with its reasoning.
GRADE_DOCUMENTS_PROMPT = """You are a grader assessing relevance of retrieved documents to a user question.

Retrieved Documents:
{context}

User Question: {question}

If the documents contain keywords or semantic meaning related to the question, grade them as relevant.
Give a binary score 'yes' or 'no' to indicate whether the documents are relevant to the question.
Also provide brief reasoning for your decision.

Respond in JSON format with 'binary_score' (yes/no) and 'reasoning' fields."""

# The Rephrased question, searched when the Chunks found do not suit the question.
REWRITE_PROMPT = """You are a question re-writer that converts an input question to a better version that is optimized for retrieving relevant documents.

Look at the initial question and try to reason about the underlying semantic intent or meaning.

Here is the initial question:
{question}

Formulate an improved question that will retrieve more relevant documents.
Provide only the improved question without any preamble or explanation."""

# The Answer to an Out-of-scope question, which quotes it, the course's word for word.
OUT_OF_SCOPE_ANSWER = (
    "I apologize, but I can only help with questions about academic research papers "
    "in Computer Science, Artificial Intelligence, and Machine Learning from arXiv.\n\n"
    "Your question: '{question}'\n\n"
    "This appears to be outside my domain of expertise. For questions like this, you might want to try:\n"
    "- General-purpose AI assistants for broad knowledge questions\n"
    "- Domain-specific resources for topics outside CS/AI/ML\n"
    "- Technical documentation if asking about specific software/tools\n\n"
    "If you have a question about AI/ML research papers, I'd be happy to help!"
)

# The Answer when no Search found Chunks that suit the question, the course's word for word.
NO_RELEVANT_PAPERS_ANSWER = (
    f"I apologize, but I couldn't find relevant research papers after {MAX_RETRIEVAL_ATTEMPTS} attempts.\n"
    "This may be because:\n"
    "1. No papers in the database contain relevant information\n"
    "2. The query terms don't match the indexed content\n\n"
    "Please try rephrasing your question with more specific technical terms."
)
