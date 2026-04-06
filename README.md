## 1. Overview

SpeechCare-Env is a reinforcement learning environment designed to simulate **clinical speech assessment for stroke severity detection**.

The environment enables AI agents to analyze speech features (such as pitch, pauses, articulation, and speech rate) and predict severity levels:

- Normal
- Mild
- Moderate

This environment follows the **OpenEnv specification** and provides a structured setting for training and evaluating decision-making agents.

---

## 2. Motivation

Speech impairments such as **aphasia and dysarthria** are common in stroke patients. Clinicians evaluate speech using multiple signals, often under uncertainty.

This project models that process as a **multi-step decision problem**, allowing agents to:

- Interpret noisy and conflicting signals  
- Make staged decisions  
- Learn from partial feedback  

The goal is not classification, but **decision-making under realistic constraints**.

---

## 3. Environment Design

The environment follows the OpenEnv interface:

- `reset()` → initializes a new episode  
- `step(action)` → applies agent action  
- `state()` → returns current observation  

### Multi-Step Workflow

Each episode consists of:

1. **Analysis Phase**
   - Agent observes speech features
   - Receives small reward for progressing

2. **Decision Phase**
   - Agent predicts severity + confidence
   - Receives graded reward based on correctness

---

## 4. Observation Space

The observation is a structured object:

```python
{
  "transcript": str,
  "pitch_mean": float,
  "pause_duration": float,
  "speech_rate": float,
  "articulation_score": float
}
