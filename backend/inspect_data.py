from app.data_ingestion import generate_rts_failure_scenarios
import numpy as np
import warnings
warnings.filterwarnings("ignore")

obs = generate_rts_failure_scenarios(n_scenarios=800, seed=42)
failed = sum(o["failed"] for o in obs)
total = len(obs)
print("Total observations:", total)
print("Failed:", failed, f"({100*failed/total:.1f}%)")
print("Healthy:", total-failed, f"({100*(total-failed)/total:.1f}%)")

fors = [o["historical_failure_rate"] for o in obs]
utils = [o["utilization"] for o in obs]
print("FOR  min/mean/max:", round(min(fors),4), "/", round(float(np.mean(fors)),4), "/", round(max(fors),4))
print("Util min/mean/max:", round(min(utils),4), "/", round(float(np.mean(utils)),4), "/", round(max(utils),4))
print("Unique generators:", len(set(o["generator_uid"] for o in obs)))

# Check feature separation between failed and healthy
X_fail = [o for o in obs if o["failed"] == 1]
X_ok   = [o for o in obs if o["failed"] == 0]
print("Mean FOR (failed vs healthy):",
      round(float(np.mean([o["historical_failure_rate"] for o in X_fail])),4),
      "vs",
      round(float(np.mean([o["historical_failure_rate"] for o in X_ok])),4))
print("Mean util (failed vs healthy):",
      round(float(np.mean([o["utilization"] for o in X_fail])),4),
      "vs",
      round(float(np.mean([o["utilization"] for o in X_ok])),4))
