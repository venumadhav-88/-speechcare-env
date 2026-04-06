from inference import evaluate

print("=== OpenEnv Evaluation ===", flush=True)

results = evaluate()

for task, score in results.items():
    print(f"{task}: {score}", flush=True)

print("Done.", flush=True)