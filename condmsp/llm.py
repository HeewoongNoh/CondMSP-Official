"""QLoRA adapter loading and deterministic beam inference."""
from .parsing import parse_list
from .settings import BEAMS, MODEL_NAME


class BeamPredictor:
    def __init__(self, adapter):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import PeftModel

        torch.set_num_threads(1)
        self.torch = torch
        bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if bf16 else torch.float16
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True,
                                         bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
        base = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, quantization_config=quantization, torch_dtype=dtype,
            device_map={"": 0}, low_cpu_mem_usage=True)
        self.model = PeftModel.from_pretrained(base, adapter).eval()
        tokens = self.tokenizer.convert_ids_to_tokens(list(range(len(self.tokenizer))))
        self.bracket_delta = torch.tensor(
            [(token.count("[") - token.count("]")) if token else 0 for token in tokens],
            dtype=torch.int32, device=self.model.device)

    def _sequence_logprob(self, prompt, candidate):
        """Sum PP candidate-token log probabilities, without length normalization."""
        torch = self.torch
        prefix = self.tokenizer(prompt, return_tensors="pt").input_ids
        full = self.tokenizer(prompt + repr(candidate), return_tensors="pt").input_ids.to(self.model.device)
        length = prefix.shape[1]
        if not torch.equal(prefix[0], full[0, :length].cpu()):
            raise ValueError("Candidate tokenization changed the prompt prefix")
        with torch.no_grad():
            logits = self.model(input_ids=full).logits[0, length-1:-1].float()
        labels = full[0, length:]
        scores = torch.nn.functional.log_softmax(logits, dim=-1)
        return float(scores[torch.arange(len(labels), device=labels.device), labels].sum().item())

    def predict(self, messages, task, max_new_tokens=None):
        """Generate the paper's beam count. Reference responses are removed."""
        from transformers import LogitsProcessor, LogitsProcessorList
        torch = self.torch
        messages = [message for message in messages if message["role"] != "assistant"]
        if not messages or messages[-1]["role"] != "user":
            raise ValueError("Inference must end at a user prompt")
        tokenizer = self.tokenizer
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        encoded = tokenizer(prompt, return_tensors="pt").to(self.model.device)
        prefix_length = encoded.input_ids.shape[1]
        bracket_delta = self.bracket_delta

        class StopAtList(LogitsProcessor):
            def __call__(self, input_ids, scores):
                generated = input_ids[:, prefix_length:]
                if generated.shape[1]:
                    cumulative = bracket_delta[generated].cumsum(dim=-1)
                    started = (cumulative > 0).cummax(dim=-1).values
                    closed = ((cumulative <= 0) & started).any(dim=-1)
                    if bool(closed.any()):
                        scores[closed] = torch.finfo(scores.dtype).min
                        scores[closed, tokenizer.eos_token_id] = 0.0
                return scores

        processors = LogitsProcessorList([StopAtList()]) if task == "sop" else None
        if max_new_tokens is None:
            max_new_tokens = {"pp": 128, "conditions": 32, "sop": 256}[task]
        if task == "sop" and max_new_tokens != 256:
            raise ValueError("The paper's SOP decoding uses at most 256 new tokens")
        with torch.no_grad():
            generated = self.model.generate(
                **encoded, num_beams=BEAMS[task], num_return_sequences=BEAMS[task],
                do_sample=False, max_new_tokens=max_new_tokens,
                eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                logits_processor=processors)
        raw = [tokenizer.decode(sequence[prefix_length:], skip_special_tokens=True) for sequence in generated]
        predictions, errors = [], []
        for response in raw:
            try:
                predictions.append(parse_list(response))
                errors.append(None)
            except (ValueError, SyntaxError) as error:
                predictions.append(None)
                errors.append(str(error))
        result = {"messages": messages, "predictions": predictions, "raw_outputs": raw, "parse_errors": errors}
        if task == "pp":
            result["logprobs"] = [self._sequence_logprob(prompt, candidate) if candidate else None
                                  for candidate in predictions]
        return result
