"""Model configurations in Appendix B.1."""
MODEL_NAME = "meta-llama/Meta-Llama-3.1-8B-Instruct"
TRAINING = {
    "pp": {"learning_rate": 1e-4, "effective_batch": 8},
    "conditions": {"learning_rate": 1e-4, "effective_batch": 4},
    "sop": {"learning_rate": 2e-4, "effective_batch": 2},
}
BEAMS = {"pp": 10, "conditions": 5, "sop": 30}
SOP_SEEDS = (42, 46, 51)
