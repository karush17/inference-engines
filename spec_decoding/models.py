
from transformers import AutoTokenizer, AutoModelForCausalLM
from utils import Config

def load_models_and_tokenizers(cfg: Config):
    tokenizer = AutoTokenizer.from_pretrained(cfg.verifier_model)
    draft_model = AutoModelForCausalLM.from_pretrained(cfg.draft_model)
    verifier_model = AutoModelForCausalLM.from_pretrained(cfg.verifier_model)
    draft_model.eval(), verifier_model.eval()
    return tokenizer, draft_model, verifier_model



