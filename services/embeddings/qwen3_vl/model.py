"""Local text embedding in the Qwen3-VL shared embedding space."""
from pathlib import Path

class QwenTextEmbedder:
    dimension = 2048

    def __init__(self, model_dir: Path, device: str = "cuda"):
        import torch
        from transformers import AutoTokenizer, Qwen3VLModel
        self.torch = torch
        self.device = device
        self.model_dir = model_dir
        self._image_processor = None
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir), local_files_only=True
        )
        self.model, info = Qwen3VLModel.from_pretrained(
            str(model_dir), local_files_only=True,
            dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            attn_implementation="sdpa",
            output_loading_info=True,
        )
        if info.get("missing_keys") or info.get("mismatched_keys"):
            raise RuntimeError(f"Model weight mismatch: {info}")
        print("Model weights loaded on CPU; moving to target device", flush=True)
        self.model.to(device)
        self.model.eval()
        print("Qwen model ready", flush=True)

    def embed(self, text: str):
        # Same system/user instruction and last-token pooling as the
        # local Qwen model's reference embedding implementation.
        conversation = [
            {"role": "system", "content": "Represent the user's input."},
            {"role": "user", "content": text},
        ]
        prompt = self.tokenizer.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.torch.inference_mode():
            output = self.model(**inputs, use_cache=False, return_dict=True)
            vector = self.torch.nn.functional.normalize(
                output.last_hidden_state[:, -1, :].float(), dim=-1
            )[0].cpu().tolist()
        if len(vector) != self.dimension:
            raise ValueError(f"Expected {self.dimension} dimensions, got {len(vector)}")
        return vector

    def embed_image(self, image):
        """Image-only last-token embedding, sharing the text model weights."""
        from PIL import ImageOps
        from transformers import Qwen3VLProcessor
        if self._image_processor is None:
            self._image_processor = Qwen3VLProcessor.from_pretrained(
                str(self.model_dir), local_files_only=True
            )
        processor = self._image_processor
        image = ImageOps.exif_transpose(image).convert("RGB")
        conversation = [
            {"role": "system", "content": [{"type": "text", "text": "Represent the user's input."}]},
            {"role": "user", "content": [{"type": "image", "image": image}]},
        ]
        prompt = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt], images=[image], return_tensors="pt",
                           images_kwargs={"size": {"shortest_edge": 4096, "longest_edge": 262144}})
        if "pixel_values" not in inputs or "image_grid_thw" not in inputs:
            raise RuntimeError("Qwen processor did not produce image inputs")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.torch.inference_mode():
            output = self.model(**inputs, use_cache=False, return_dict=True)
            vector = self.torch.nn.functional.normalize(
                output.last_hidden_state[:, -1, :].float(), dim=-1
            )[0].cpu().tolist()
        from backend.ingestion.images.store import vector_literal
        vector_literal(vector)
        return vector
