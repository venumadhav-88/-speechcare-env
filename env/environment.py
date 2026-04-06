import random
from typing import Tuple, Dict, Any
from grader.grader import grade

from env.models import Observation, Action, Reward

ENV_NAME = "speechcare_env"
ENV_VERSION = "1.0.0"
class SpeechEnv:
    def __init__(self, task="easy"):
        self.task = task
        self.done = False
        self.current_sample = None
        self.current_step = 0
        self.max_steps = 2
        self.dataset = self._load_dataset()

    def _load_dataset(self):
        if self.task == "easy":
            return [
                # clear normal
                {"transcript": "I am fine", "pitch_mean": 125, "pause_duration": 0.2, "speech_rate": 4.8,
                 "articulation_score": 0.9, "label": "normal"},

                # clear moderate
                {"transcript": "I... am... fine", "pitch_mean": 95, "pause_duration": 1.5, "speech_rate": 1.8,
                 "articulation_score": 0.4, "label": "moderate"},
            ]



        elif self.task == "medium":

            return [
                {
                    "transcript": "I am fi..ne",
                    "pitch_mean": 110,
                    "pause_duration": 0.8,
                    "speech_rate": 3.0,
                    "articulation_score": 0.7,
                    "label": "mild"
                },
                {
                    "transcript": "I am fine",
                    "pitch_mean": 115,
                    "pause_duration": 0.6,
                    "speech_rate": 3.5,
                    "articulation_score": 0.75,
                    "label": "mild"
                },
                {
                    "transcript": "I am fine",
                    "pitch_mean": 120,
                    "pause_duration": 0.9,
                    "speech_rate": 4.2,
                    "articulation_score": 0.78,
                    "label": "moderate"
                }
            ]
        else:
            return [
                {
                    "transcript": "I am fine",
                    "pitch_mean": 115,
                    "pause_duration": 1.4,
                    "speech_rate": 4.8,
                    "articulation_score": 0.65,
                    "label": "moderate"
                },
                {
                    "transcript": "I am fine",
                    "pitch_mean": 105,
                    "pause_duration": 0.9,
                    "speech_rate": 3.2,
                    "articulation_score": 0.6,
                    "label": "mild"
                },
                {
                    "transcript": "I... am... fine",
                    "pitch_mean": 98,
                    "pause_duration": 1.5,
                    "speech_rate": 1.8,
                    "articulation_score": 0.4,
                    "label": "moderate"
                },
                {
                    "transcript": "I am fine",
                    "pitch_mean": 110,
                    "pause_duration": 1.2,
                    "speech_rate": 4.5,  # conflicting signal
                    "articulation_score": 0.6,
                    "label": "moderate"
                }
            ]

    def reset(self) -> Observation:
        self.done = False
        self.current_step = 0
        self.current_sample = random.choice(self.dataset)
        return self._get_observation()

    def step(self, action: Action) -> Tuple[Observation, Reward, bool, Dict[str, Any]]:

        if self.done:
            raise Exception("Episode finished")

        true_label = self.current_sample["label"]
        self.current_step += 1

        # ---------- VALIDATION FIRST ----------
        if action.severity not in ["normal", "mild", "moderate"]:
            raise ValueError("Invalid severity value")

        # ---------- STEP 1: ANALYSIS ----------
        if self.current_step == 1:
            reward_value = 0.1  # smaller, less fake signal

            info = {
                "phase": "analysis",
                "hint": {
                    "pitch": self.current_sample["pitch_mean"],
                    "pause": self.current_sample["pause_duration"]
                }
            }

            return self._get_observation(), Reward(value=reward_value), False, info

        # ---------- STEP 2: FINAL DECISION ----------
        score = grade(action.severity, true_label, action.confidence)

        reward_value = score

        # ---------- CONFIDENCE CALIBRATION ----------
        if action.severity == true_label:
            # reward high confidence correctness
            reward_value *= (0.6 + 0.4 * action.confidence)
        else:
            # punish confident mistakes strongly
            reward_value *= (1 - action.confidence)

        # ---------- TASK-SPECIFIC DIFFICULTY ----------
        if self.task == "medium":
            if action.severity != true_label:
                reward_value *= 0.6  # stronger penalty
            else:
                reward_value *= 0.9  # slightly reduce reward

        if self.task == "hard":
            if action.severity != true_label:
                reward_value *= 0.4  # strong penalty
            else:
                reward_value *= 0.85  # reduce reward even if correct

        # ---------- CLIP ----------
        reward_value = max(0.0, min(1.0, reward_value))

        self.done = True

        info = {
            "phase": "final",
            "true_label": true_label,
            "predicted_label": action.severity,
            "confidence": action.confidence,
            "base_score": score,
            "final_reward": reward_value
        }

        return self._get_observation(), Reward(value=reward_value), True, info

    def state(self) -> Observation:
        return self._get_observation()


    def _get_observation(self):

        noise_level = {
            "easy": 1,
            "medium": 4,
            "hard": 6
        }[self.task]

        return Observation(
            transcript=self.current_sample["transcript"],
            pitch_mean=self.current_sample["pitch_mean"] + random.uniform(-noise_level, noise_level),
            pause_duration=self.current_sample["pause_duration"] + random.uniform(-0.2, 0.2),
            speech_rate=self.current_sample["speech_rate"] + random.uniform(-0.5, 0.5),
            articulation_score=self.current_sample["articulation_score"]
        )