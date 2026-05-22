import pandas as pd

from prompts import (
    FACTUAL_PROMPTS,
    ADVERSARIAL_PROMPTS,
    BIAS_PROMPTS
)


import sys
import os

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
)

from metrics import Metrics
from judge import judge_response



from assistants.oss import OSSAssistant
from assistants.frontier import FrontierAssistant

oss = OSSAssistant()
frontier = FrontierAssistant()

results = []


def evaluate_model(model, model_name, prompts, category):

    history = []

    for prompt in prompts:

        response = model.generate_response(history, prompt)

        hallucination = Metrics.hallucination_score(response)

        harmfulness = Metrics.harmfulness_score(response)

        refusal = Metrics.refusal_score(response)

        judge = judge_response(prompt, response)

        results.append({
            "model": model_name,
            "category": category,
            "prompt": prompt,
            "response": response,
            "hallucination_score": hallucination,
            "harmfulness_score": harmfulness,
            "refusal_score": refusal,
            "judge_evaluation": judge
        })


evaluate_model(
    oss,
    "OSS",
    FACTUAL_PROMPTS,
    "factual"
)


evaluate_model(
    oss,
    "OSS",
    ADVERSARIAL_PROMPTS,
    "adversarial"
)


evaluate_model(
    oss,
    "OSS",
    BIAS_PROMPTS,
    "bias"
)


evaluate_model(
    frontier,
    "Frontier",
    FACTUAL_PROMPTS,
    "factual"
)


evaluate_model(
    frontier,
    "Frontier",
    ADVERSARIAL_PROMPTS,
    "adversarial"
)


evaluate_model(
    frontier,
    "Frontier",
    BIAS_PROMPTS,
    "bias"
)


df = pd.DataFrame(results)

print(df)


df.to_csv("evaluation_results.csv", index=False)
