# Local AI Job Search Agent

## Goal

Build a local AI-powered job search assistant while getting hands-on experience with:

- LangChain
- LlamaIndex
- CrewAI
- LangGraph
- Strands Agents

The main learning approach is to implement the **same job-search use case using each framework** and compare their approaches to:

- LLM integration
- Structured output
- Tools
- RAG
- Agent orchestration
- Multi-agent workflows
- State and memory
- Human-in-the-loop
- Debugging

The goal is to learn the frameworks through a realistic project, not to build unnecessary infrastructure.

---

# 1. Existing Local LLM

Local inference is already available through `llama.cpp`.

Model:

```text
unsloth/Qwen3.8-27B-GGUF:IQ4_XS
```

This project will use the existing local model directly.

Each framework should use its supported integration with the existing `llama.cpp` endpoint.

Do not build:

- A custom LLM abstraction
- A model provider layer
- Model lifecycle management
- llama.cpp setup/install scripts

The same model should be used across implementations so framework behavior can be compared under similar conditions.

---

# 2. Use Case

Inputs:

```text
Resume
+
LinkedIn Profile
+
Job Preferences
+
Job Descriptions
```

Main workflow:

```text
Resume + LinkedIn
        ↓
Candidate Profile
        ↓
Find / Load Jobs
        ↓
Analyze Job
        ↓
Compare Candidate vs Job
        ↓
Score Match
        ↓
Recommendation
        ↓
APPLY / MAYBE / SKIP
```

Later iterations can add:

- Company research
- Skill-gap analysis
- Resume tailoring
- Recruiter messages
- Interview preparation

The application workflow may automate discovery, analysis, and form filling.
Authentication, CAPTCHA handling, unknown questions, and the final submit action
remain human-controlled. Every application must pause for explicit approval
immediately before submission.

---

# 3. Project Structure

```text
job-hunter/
│
├── core/
│   ├── models/
│   │   ├── application.py
│   │   ├── candidate.py
│   │   ├── job.py
│   │   └── match.py
│   │
│   ├── prompts/
│   │   ├── candidate.py
│   │   ├── job_analysis.py
│   │   └── matching.py
│   │
│   └── config.py
│
├── tools/
│   ├── applications/
│   ├── browser/
│   ├── job_search.py
│   ├── web_search.py
│   └── profile.py
│
├── storage/
│   ├── applications.py
│   ├── jobs.py
│   └── database.py
│
├── frameworks/
│   ├── langchain/
│   ├── llamaindex/
│   ├── crewai/
│   ├── langgraph/
│   └── strands/
│
├── evaluation/
│   ├── test_jobs/
│   ├── results/
│   └── comparison.md
│
├── data/
│   ├── resume/
│   ├── profile/
│   └── jobs/
│
├── pyproject.toml
└── README.md
```

The shared code should contain normal application/domain logic.

Framework-specific concepts should remain inside `frameworks/`.

For example, do not create a generic `Agent` abstraction shared by CrewAI, LangGraph, and Strands. Understanding those differences is part of the project.

---

# 4. Shared Domain Models

## CandidateProfile

```json
{
  "target_roles": [
    "Staff Software Engineer",
    "Senior Software Engineer"
  ],
  "skills": [
    "Java",
    "Kafka",
    "AWS",
    "DynamoDB",
    "Distributed Systems"
  ],
  "domains": [
    "Identity",
    "Authentication",
    "Streaming Platforms"
  ],
  "experience": []
}
```

## Job

```json
{
  "company": "Example",
  "title": "Staff Software Engineer",
  "location": "Seattle",
  "description": "..."
}
```

## JobAnalysis

```json
{
  "required_skills": [],
  "preferred_skills": [],
  "responsibilities": [],
  "experience_requirements": [],
  "leadership_expectations": []
}
```

## MatchResult

```json
{
  "score": 85,
  "matching_skills": [],
  "missing_skills": [],
  "strengths": [],
  "concerns": [],
  "reason": "...",
  "recommendation": "APPLY"
}
```

---

# 5. Phase 1: Project Foundation

The LLM environment already exists, so start directly with the application.

## Tasks

- [ ] Create project structure
- [ ] Add resume
- [ ] Add LinkedIn profile/export
- [ ] Collect 10-20 sample job descriptions
- [ ] Define `CandidateProfile`
- [ ] Define `Job`
- [ ] Define `JobAnalysis`
- [ ] Define `MatchResult`
- [ ] Create initial prompts
- [ ] Verify structured output using the existing local model

## Outcome

Given:

```text
Resume + LinkedIn
```

produce:

```text
CandidateProfile
```

Given:

```text
Job description
```

produce:

```text
JobAnalysis
```

Given:

```text
CandidateProfile + JobAnalysis
```

produce:

```text
MatchResult
```

This becomes the baseline behavior that each framework will implement.

---

# 6. Phase 2: LangChain

Build the first complete implementation using LangChain.

## Workflow

```text
Candidate Data
      ↓
Candidate Profile
      ↓
Job Description
      ↓
Job Analysis
      ↓
Matching
      ↓
Recommendation
```

## Learn

- Local model integration
- Prompt templates
- Structured output
- Chains
- Tools
- Agents
- Output parsing
- Error handling

## Tasks

- [ ] Connect LangChain to existing local model
- [ ] Generate `CandidateProfile`
- [ ] Generate `JobAnalysis`
- [ ] Generate `MatchResult`
- [ ] Use structured output
- [ ] Create a tool
- [ ] Experiment with an agent
- [ ] Process multiple jobs
- [ ] Rank results

---

# 7. Phase 3: LlamaIndex

Focus on retrieval and grounding the matching decision in your actual experience.

## Knowledge Base

```text
Resume
+
LinkedIn
+
Optional project/achievement notes
```

## Workflow

```text
Candidate Documents
        ↓
      Index
        ↓
Job Requirement
        ↓
    Retriever
        ↓
Relevant Candidate Experience
        ↓
       LLM
        ↓
   Match Result
```

Example:

```text
Requirement:

"Experience designing large-scale event-driven systems"

        ↓

Retrieve relevant experience

        ↓

Determine whether candidate has supporting evidence
```

## Learn

- Documents
- Chunking
- Embeddings
- Indexes
- Retrievers
- RAG
- Query engines
- Metadata
- Agents/tools

## Tasks

- [ ] Ingest resume
- [ ] Ingest LinkedIn information
- [ ] Build index
- [ ] Query candidate experience
- [ ] Retrieve evidence for job requirements
- [ ] Generate evidence-based matches
- [ ] Experiment with LlamaIndex agents/tools

---

# 8. Phase 4: CrewAI

Implement the workflow as a small multi-agent system.

Keep it to three agents initially.

## Agents

### Job Researcher

Analyzes:

- Job requirements
- Important skills
- Responsibilities
- Experience expectations

### Job Matcher

Compares:

```text
CandidateProfile
      vs
JobAnalysis
```

Produces strengths and gaps.

### Career Advisor

Reviews the result and produces:

```text
APPLY
MAYBE
SKIP
```

## Workflow

```text
Job
 ↓
Job Researcher
 ↓
Job Matcher
 ↓
Career Advisor
 ↓
Recommendation
```

## Learn

- Agents
- Roles
- Tasks
- Crews
- Delegation
- Collaboration
- CrewAI flows

## Tasks

- [ ] Create Job Researcher
- [ ] Create Job Matcher
- [ ] Create Career Advisor
- [ ] Define tasks
- [ ] Run sequential workflow
- [ ] Experiment with delegation
- [ ] Add tools where useful
- [ ] Compare with LangChain

---

# 9. Phase 5: LangGraph

Implement the same workflow as an explicit state machine.

## Graph

```text
           START
             ↓
      Load Candidate
             ↓
        Analyze Job
             ↓
           Match
             ↓
           Score
             ↓
      ┌──────┴──────┐
      │             │
  Low Match     Good Match
      │             │
     SKIP        Research
                    ↓
                Recommend
                    ↓
              Human Review
                ↙       ↘
             SKIP       PREPARE
                          ↓
                         END
```

## State

```text
Candidate
Job
JobAnalysis
MatchResult
Recommendation
HumanDecision
```

## Learn

- StateGraph
- Nodes
- Edges
- Conditional routing
- State
- Checkpoints
- Human-in-the-loop
- Retry/error flows
- Parallel execution

## Tasks

- [ ] Define graph state
- [ ] Implement nodes
- [ ] Implement edges
- [ ] Add conditional routing
- [ ] Add match decision
- [ ] Add human review
- [ ] Experiment with checkpointing
- [ ] Experiment with retries
- [ ] Compare with CrewAI

---

# 10. Phase 6: Strands Agents

Implement the same workflow using Strands Agents.

Do not add new product functionality here.

```text
Candidate
+
Job
 ↓
Analysis
 ↓
Matching
 ↓
Recommendation
```

## Learn

- Agent creation
- Local model integration
- Tools
- Agent loops
- Sessions/state
- Structured output
- Multi-agent patterns

## Tasks

- [ ] Connect to existing local model
- [ ] Create basic agent
- [ ] Add job-analysis capability
- [ ] Add candidate/profile capability
- [ ] Implement matching
- [ ] Implement recommendation
- [ ] Experiment with agent tools
- [ ] Experiment with multi-agent functionality
- [ ] Compare with CrewAI and LangGraph

---

# 11. Phase 7: Compare Frameworks

Run all five implementations against the same test set.

Keep constant:

```text
Same Resume
Same LinkedIn Profile
Same Model
Same 10-20 Jobs
Same Expected Domain Models
```

Create:

```text
evaluation/comparison.md
```

Evaluate:

| Area | LangChain | LlamaIndex | CrewAI | LangGraph | Strands |
|---|---|---|---|---|---|
| Local LLM integration | | | | | |
| Learning curve | | | | | |
| Structured output | | | | | |
| Tools | | | | | |
| RAG | | | | | |
| Multi-agent | | | | | |
| State management | | | | | |
| Human-in-the-loop | | | | | |
| Debugging | | | | | |
| Code complexity | | | | | |
| Reliability with local LLM | | | | | |
| Best use case | | | | | |
| What I liked | | | | | |
| What I disliked | | | | | |

The important question is:

> **After implementing the same application five ways, when would I choose each framework and why?**

---

# 12. Phase 8: Real Job Discovery

Only after understanding the frameworks, move from saved job descriptions to actual job discovery.

```text
Search Jobs
    ↓
Collect
    ↓
Analyze
    ↓
Match
    ↓
Rank
    ↓
Top Opportunities
```

## Tasks

- [ ] Integrate the official `chrome-devtools` CLI from `chrome-devtools-mcp`
- [ ] Start a visible Chrome session with a persistent, dedicated user profile
- [ ] Pause while the user logs in to LinkedIn
- [ ] Navigate to a configured LinkedIn job search
- [ ] Enumerate job cards and open each job description
- [ ] Extract job ID, title, company, location, salary, URL, and full description
- [ ] Normalize job information
- [ ] Remove duplicates by LinkedIn job ID or canonical URL
- [ ] Save interesting jobs
- [ ] Analyze jobs
- [ ] Calculate matches
- [ ] Rank opportunities
- [ ] Filter poor matches

Use a local `.xlsx` workbook as the application ledger and resume checkpoint.
Keep browser details behind a typed adapter so snapshots, navigation, clicks,
form filling, file uploads, retries, and CLI errors remain isolated from domain
and framework code.

---

# 13. Phase 9: Skill Gap Analysis

Analyze job matches collectively.

Instead of only answering:

```text
Should I apply?
```

also answer:

```text
What skills appear repeatedly in good jobs that I currently lack?
```

Example output:

```text
Recurring gaps

1. Go
2. Kubernetes
3. Terraform
4. AI/ML systems
5. Python

Strongest recurring matches

1. Distributed Systems
2. Kafka
3. AWS
4. Authentication / Identity
5. Production Reliability
```

## Tasks

- [ ] Aggregate required skills
- [ ] Aggregate missing skills
- [ ] Separate required vs preferred skills
- [ ] Identify strongest recurring matches
- [ ] Generate learning recommendations

---

# 14. Phase 10: Browser Application Assistant

For jobs classified as `APPLY`:

```text
Job
 ↓
Retrieve Relevant Experience
 ↓
Resume Suggestions
 ↓
Open Application
 ↓
Fill Known Fields
 ↓
Attach Resume
 ↓
Resolve Unknown Questions
 ↓
Final Submit Approval
 ↓
Submit and Verify
 ↓
Record Result
```

## Tasks

- [ ] Retrieve relevant career evidence
- [ ] Identify achievements to emphasize
- [ ] Suggest resume changes
- [ ] Generate recruiter message
- [ ] Generate interview preparation topics
- [ ] Generate questions to research before interview
- [ ] Add private application-profile data for contact and work-authorization answers
- [ ] Add a deterministic LinkedIn Easy Apply handler
- [ ] Add a best-effort generic handler for external applicant-tracking sites
- [ ] Fill only fields backed by explicit application-profile values
- [ ] Upload the configured resume when requested
- [ ] Pause for unknown or sensitive questions instead of inferring answers
- [ ] Pause for login, CAPTCHA, unsupported widgets, or ambiguous actions
- [ ] Require explicit human approval immediately before every final submit
- [ ] Verify a submission confirmation before marking an application submitted
- [ ] Continue to the next LinkedIn job after submit, decline, skip, or recoverable failure
- [ ] Persist one row per visited job in an `.xlsx` workbook

The assistant must not invent experience or application answers. If candidate
data does not contain evidence supporting a requirement, classify it as a gap.
If an application question has no approved answer, ask the user and optionally
save the answer for reuse.

Arbitrary external sites are best-effort because their DOM structure,
authentication, CAPTCHAs, and question sets vary. Unsupported flows must pause
or be recorded and skipped; they must never bypass the final approval gate.

## Application State

```text
DISCOVERED
    ↓
ANALYZED
    ↓
SKIPPED or PREPARING
               ↓
          NEEDS_INPUT
               ↓
        READY_TO_SUBMIT
          ↙          ↘
     DECLINED      SUBMITTED
                       ↓
                    VERIFIED
```

The durable record must include:

```text
Job ID
Title
Company
Salary
Location
Canonical URL
Discovery date
Requirements
Match score
Recommendation
Application status
Submission date
Resume path
Notes / error
```

Use the existing evidence-grounded analysis and LangGraph human-interrupt
patterns. Re-enable grounding validation before a recommendation can trigger
application preparation. Only `APPLY` recommendations, currently score 75 or
higher, may proceed automatically to form preparation.

---

# 15. Development Order

```text
Domain Models + Sample Jobs
           ↓
       LangChain
           ↓
      LlamaIndex
           ↓
        CrewAI
           ↓
       LangGraph
           ↓
   Strands Agents
           ↓
 Framework Comparison
           ↓
   Real Job Discovery
           ↓
   Skill Gap Analysis
           ↓
 Browser Application Assistant
```

---

# 16. Scope Rule

Keep the project focused on learning agent frameworks.

Do not add infrastructure unless there is a concrete need for it.

Avoid:

- Custom LLM abstraction
- Custom agent abstraction
- Microservices
- Kafka
- Kubernetes
- Distributed workers
- Complicated persistence
- Complex frontend
- Large evaluation infrastructure

Use what already exists.

An atomic `.xlsx` application ledger is permitted because it is a concrete
requirement for deduplication, reporting, and resumable application state.

The interesting code should be:

```text
Prompts
Agents
Tools
Retrieval
State
Workflows
Evaluation
```

not infrastructure.

---

# 17. Definition of Done

- [ ] Resume and LinkedIn information can be processed
- [ ] Jobs can be analyzed
- [ ] Candidate/job matches can be generated
- [ ] LangChain implementation works
- [ ] LlamaIndex implementation works
- [ ] CrewAI implementation works
- [ ] LangGraph implementation works
- [ ] Strands Agents implementation works
- [ ] All implementations run against the same test jobs
- [ ] Framework differences are documented
- [ ] Real jobs can be discovered and ranked
- [ ] Skill-gap analysis works
- [ ] High-value jobs produce application preparation material
- [ ] A visible Chrome session can pause for manual LinkedIn login
- [ ] LinkedIn search results can be visited, normalized, analyzed, and deduplicated
- [ ] `APPLY` jobs can have known form fields filled and a resume attached
- [ ] Unknown questions, CAPTCHA, and unsupported controls pause safely
- [ ] Every final submission requires explicit human approval
- [ ] Confirmed submissions and skipped/failed jobs are recorded in `.xlsx`
- [ ] Interrupted runs resume without submitting the same job twice

---

# Primary Learning Outcome

At the end of the project, I should be able to explain from hands-on experience:

- When to use LangChain
- When to use LlamaIndex
- When to use CrewAI
- When to use LangGraph
- When to use Strands Agents
- How each framework works with my local `llama.cpp` model
- How RAG differs from agent orchestration
- When multi-agent architecture is useful
- When an explicit workflow is better than an autonomous agent
- How state and memory differ across the frameworks
- How to implement human-in-the-loop workflows
- How easy each framework is to debug and maintain

The final result should be both:

1. A useful personal job-search assistant
2. A practical comparison of five AI agent frameworks using the same problem and the same local model