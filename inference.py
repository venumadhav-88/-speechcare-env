from tasks.task_easy import get_env as get_easy
from tasks.task_medium import get_env as get_medium
from tasks.task_hard import get_env as get_hard
from env.models import Action
import os
from openai import OpenAI

# ---- CONFIG FROM ENV (REQUIRED BY HACKATHON) ----
client = OpenAI(
    api_key=os.getenv("HF_TOKEN"),
    base_url=os.getenv("API_BASE_URL")
)

MODEL_NAME = os.getenv("MODEL_NAME")


# ---- LLM POLICY ----
def llm_policy(obs):
    import json

    prompt = f"""
You are a clinical speech evaluator.

Given:
- pitch_mean: {obs.pitch_mean}
- pause_duration: {obs.pause_duration}
- speech_rate: {obs.speech_rate}
- articulation_score: {obs.articulation_score}

Classify severity: normal, mild, moderate
Return JSON:
{{"severity": "...", "confidence": 0.X}}
"""

    try:
        print("Calling API...", flush=True)
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            timeout=10
        )

        data = json.loads(response.choices[0].message.content)

        return data["severity"], float(data["confidence"])

    except Exception:
        # fallback (IMPORTANT)
        if obs.articulation_score > 0.8:
            return "normal", 0.7
        elif obs.articulation_score > 0.6:
            return "mild", 0.7
        else:
            return "moderate", 0.7


# ---- RUN ONE EPISODE ----
def run_episode(env):
    obs = env.reset()

    severity, confidence = llm_policy(obs)
    obs, reward, _, _ = env.step(Action(severity=severity, confidence=confidence))

    severity, confidence = llm_policy(obs)
    obs, reward, _, _ = env.step(Action(severity=severity, confidence=confidence))

    return reward.value


# ---- EVALUATION ----
def evaluate():
    tasks = {
        "easy": get_easy(),
        "medium": get_medium(),
        "hard": get_hard()
    }

    results = {}

    for name, env in tasks.items():
        scores = []

        for _ in range(3):  # 🔥 important
            scores.append(run_episode(env))

        avg_score = sum(scores) / len(scores)
        results[name] = round(avg_score, 3)

    return results


# ---- MAIN ----
if __name__ == "__main__":
    print("=== OpenEnv Evaluation ===", flush=True)

    results = evaluate()

    for task, score in results.items():
        print(f"{task}: {score}", flush=True)