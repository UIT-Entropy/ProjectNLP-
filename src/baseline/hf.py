"""Single-GPU greedy text generation with explicit Hugging Face cache settings."""
import os
from dataclasses import dataclass
from importlib.metadata import version


@dataclass(frozen=True)
class Generation:
    text: str
    input_tokens: int
    output_tokens: int
    context_overflow: bool = False


class HuggingFace:
    def __init__(self, model_id, revision, quantization):
        import torch
        import transformers
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required. Launch this model in an allocated GPU job.")
        self.torch = torch
        cache_dir = os.environ.get("HF_HUB_CACHE")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        kwargs = dict(revision=revision, cache_dir=cache_dir, trust_remote_code=False)
        config = AutoConfig.from_pretrained(model_id, **kwargs)
        resolved = getattr(config, "_commit_hash", None)
        if not resolved:
            raise RuntimeError("Could not resolve a frozen Hugging Face model revision")
        kwargs["revision"] = resolved
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, **kwargs)
        quant = None
        if quantization == "4bit":
            quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                       bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, **kwargs, config=config, device_map={"": 0}, torch_dtype=dtype, quantization_config=quant)
        self.model.eval()
        self.metadata = {"revision": resolved, "torch": str(torch.__version__),
                         "transformers": transformers.__version__, "dtype": str(dtype),
                         "gpu": torch.cuda.get_device_name(0)}
        if quantization == "4bit":
            self.metadata["bitsandbytes"] = version("bitsandbytes")

    def generate(self, system, query, max_new_tokens):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": query}]
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                      enable_thinking=False)
        inputs = self.tokenizer(rendered, add_special_tokens=False, return_tensors="pt")
        n = inputs["input_ids"].shape[1]
        limit = self.model.config.max_position_embeddings
        if n + max_new_tokens > limit:
            return Generation("", n, 0, context_overflow=True)
        inputs = inputs.to(self.model.get_input_embeddings().weight.device)
        with self.torch.inference_mode():
            result = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                         pad_token_id=self.tokenizer.eos_token_id)
        completion = result[0, n:]
        return Generation(self.tokenizer.decode(completion, skip_special_tokens=True), n, len(completion))
