"""
ChartGemma model implementation for chart QA with attention extraction.

ChartGemma is built on PaliGemma (SigLIP + Gemma) and was instruction-tuned
on chart image data for chart understanding, QA, summarization, and fact-checking.
It is the current SOTA (2024) for chart-specific tasks.
"""
import time
from typing import Dict, List, Optional, Tuple, Union, Any

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from rich.console import Console
from transformers import AutoProcessor

from .base_model import BaseChartQAModel, ModelPrediction, AttentionOutput
from config import ModelConfig

console = Console()


def _load_paligemma_class():
    """Lazily import PaliGemmaForConditionalGeneration with a fallback."""
    try:
        from transformers import PaliGemmaForConditionalGeneration
        return PaliGemmaForConditionalGeneration
    except ImportError:
        console.print(
            "[yellow]PaliGemmaForConditionalGeneration not available. "
            "Upgrade transformers: pip install transformers>=4.40[/yellow]"
        )
        return None


class ChartGemmaModel(BaseChartQAModel):
    """ChartGemma model implementation with attention extraction."""

    def __init__(self, model_config: ModelConfig, device: Optional[str] = None):
        super().__init__(model_config, device)
        self.model_name = "chartgemma"

    def load_model(self) -> None:
        """Load ChartGemma model and processor."""
        try:
            console.print(f"Loading ChartGemma from {self.config.local_dir}")

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA not available. ChartGemma requires GPU.")

            # Load processor
            self.processor = AutoProcessor.from_pretrained(
                str(self.config.local_dir),
                local_files_only=True,
            )
            console.print("✓ Loaded AutoProcessor for ChartGemma")

            # Load model (PaliGemma architecture)
            paligemma_cls = _load_paligemma_class()
            if paligemma_cls is None:
                raise RuntimeError(
                    "PaliGemmaForConditionalGeneration not available. "
                    "Upgrade transformers: pip install transformers>=4.40"
                )

            self.model = paligemma_cls.from_pretrained(
                str(self.config.local_dir),
                local_files_only=True,
                torch_dtype=torch.bfloat16 if "cuda" in self.device else torch.float32,
                device_map={"": self.device},
                attn_implementation="eager",
            )
            console.print("✓ Loaded PaliGemmaForConditionalGeneration with eager attention")

            self.model.eval()
            console.print(f"✓ Model loaded on {self.device}")

            # Enable attention outputs in config
            if hasattr(self.model.config, "output_attentions"):
                self.model.config.output_attentions = True

            # Set tokenizer
            self.tokenizer = self.processor.tokenizer if hasattr(self.processor, "tokenizer") else None

            self.is_loaded = True
            console.print("✓ ChartGemma loaded successfully")

        except Exception as e:
            console.print(f"[red]Failed to load ChartGemma: {e}[/red]")
            raise RuntimeError(f"ChartGemma loading failed: {e}")

    def predict(self, image: Union[Image.Image, str], question: str) -> ModelPrediction:
        """Make a prediction using ChartGemma."""
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        start_time = time.time()
        image, question = self.validate_inputs(image, question)

        try:
            # PaliGemma uses a specific prompt format
            prompt = question

            inputs = self.processor(
                images=image,
                text=prompt,
                return_tensors="pt",
            )

            # Move to device
            inputs = {k: v.to(self.device) for k, v in inputs.items() if torch.is_tensor(v)}

            with torch.no_grad():
                input_len = inputs["input_ids"].shape[-1]
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=256,
                    do_sample=False,
                    return_dict_in_generate=True,
                    output_scores=True,
                )

            # Decode only the new tokens (skip the prompt)
            generated_ids = outputs.sequences[0][input_len:]
            answer = self.processor.decode(generated_ids, skip_special_tokens=True).strip()

            confidence = self._calculate_confidence(outputs.scores) if outputs.scores else 0.5

            return ModelPrediction(
                answer=answer,
                confidence=confidence,
                logits=outputs.scores[-1] if outputs.scores else None,
                processing_time=time.time() - start_time,
            )

        except Exception as e:
            console.print(f"[red]Prediction failed: {e}[/red]")
            return ModelPrediction(
                answer="Error during prediction",
                confidence=0.0,
                processing_time=time.time() - start_time,
            )

    def extract_attention(self, image: Union[Image.Image, str], question: str) -> AttentionOutput:
        """Extract attention weights from ChartGemma."""
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        if not self.config.supports_attention_extraction:
            raise RuntimeError("This model does not support attention extraction.")

        image, question = self.validate_inputs(image, question)

        try:
            self._setup_attention_hooks()

            prompt = question

            inputs = self.processor(
                images=image,
                text=prompt,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items() if torch.is_tensor(v)}

            input_len = inputs["input_ids"].shape[-1]

            console.print(f"[blue]🔍 ChartGemma: Extracting attention for: {question[:50]}...[/blue]")
            console.print(f"[blue]Input IDs shape: {inputs['input_ids'].shape}[/blue]")

            with torch.no_grad():
                # Forward pass to get attentions
                forward_outputs = self.model(
                    **inputs,
                    output_attentions=True,
                    output_hidden_states=True,
                    return_dict=True,
                )

                attentions = getattr(forward_outputs, "attentions", None)

            # PaliGemma is a decoder-only VLM — image tokens and text tokens
            # are interleaved in the same sequence. The attention matrix is
            # [batch, heads, seq_len, seq_len] where the first N tokens are
            # image patches and the rest are text tokens.

            # Determine the split point between image and text tokens
            # PaliGemma embeds image patches as the first tokens
            if hasattr(self.model.config, "vision_config"):
                vision_cfg = self.model.config.vision_config
                num_image_tokens = (vision_cfg.image_size // vision_cfg.patch_size) ** 2
            else:
                # Fallback: estimate from image size and patch config
                num_image_tokens = (self.config.max_image_size[0] // self.config.patch_size[0]) ** 2

            console.print(f"[blue]Estimated image tokens: {num_image_tokens}[/blue]")

            # Get text tokens
            if self.tokenizer:
                text_tokens = self.tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
            else:
                text_tokens = [f"token_{i}" for i in range(input_len)]

            attention_output = self._build_attention_output(
                attentions=attentions,
                num_image_tokens=num_image_tokens,
                text_tokens=text_tokens,
                image=image,
            )

            # Add prediction
            prediction = self.predict(image, question)
            attention_output.predicted_answer = prediction.answer
            attention_output.confidence_score = prediction.confidence

            return attention_output

        except Exception as e:
            console.print(f"[red]Attention extraction failed: {e}[/red]")
            raise RuntimeError(f"Attention extraction failed: {e}")
        finally:
            self._clear_attention_hooks()

    def _build_attention_output(
        self,
        attentions,
        num_image_tokens: int,
        text_tokens: List[str],
        image: Image.Image,
    ) -> AttentionOutput:
        """
        Build AttentionOutput from PaliGemma's unified attention.

        PaliGemma is a decoder-only model where image patches and text tokens
        share the same sequence. We split the attention matrix to extract:
        - cross_attention: text tokens attending to image tokens
        - text_self_attention: text tokens attending to text tokens
        - image_self_attention: image tokens attending to image tokens
        """
        cross_attention = None
        text_self_attention = None
        image_self_attention = None

        if attentions and len(attentions) > 0:
            # Use last layer attention
            last_attn = attentions[-1]  # [batch, heads, seq, seq]
            if torch.is_tensor(last_attn) and last_attn.numel() > 0:
                attn = last_attn.mean(dim=1)[0]  # Average heads, remove batch -> [seq, seq]
                seq_len = attn.shape[0]

                # Clamp num_image_tokens to actual sequence length
                n_img = min(num_image_tokens, seq_len)
                n_text = seq_len - n_img

                if n_text > 0 and n_img > 0:
                    # Cross-attention: text tokens attending to image tokens
                    cross_attention = attn[n_img:, :n_img]  # [n_text, n_img]
                    console.print(f"[green]✓ Cross-attention (text→image): {cross_attention.shape}[/green]")

                    # Text self-attention
                    text_self_attention = attn[n_img:, n_img:]  # [n_text, n_text]

                    # Image self-attention
                    image_self_attention = attn[:n_img, :n_img]  # [n_img, n_img]
                else:
                    console.print(f"[yellow]⚠️ Cannot split attention: seq={seq_len}, img={n_img}, text={n_text}[/yellow]")

        image_patches = self.get_image_patches(image)

        return AttentionOutput(
            cross_attention=cross_attention,
            text_self_attention=text_self_attention,
            image_self_attention=image_self_attention,
            text_tokens=text_tokens,
            image_patch_coords=image_patches,
            layer_count=len(attentions) if attentions else 0,
            head_count=attentions[0].shape[1] if attentions and torch.is_tensor(attentions[0]) else 0,
            image_size=image.size,
            patch_size=self.config.patch_size,
        )

    def _calculate_confidence(self, scores: Tuple[torch.Tensor]) -> float:
        if not scores:
            return 0.5
        max_probs = []
        for score in scores:
            probs = F.softmax(score, dim=-1)
            max_probs.append(torch.max(probs).item())
        return float(sum(max_probs) / len(max_probs))

    def _is_attention_module(self, name: str, module: torch.nn.Module) -> bool:
        attention_patterns = ["attention", "self_attn", "cross_attn"]
        return any(p in name.lower() for p in attention_patterns)

    def get_image_patches(self, image: Image.Image) -> List[Tuple[int, int]]:
        """Get patch coordinates for ChartGemma/PaliGemma attention visualization."""
        patch_size = self.config.patch_size[0]
        img_w, img_h = image.size

        # PaliGemma uses SigLIP vision encoder with fixed patch size
        patches_per_side = self.config.max_image_size[0] // patch_size

        patches = []
        for y in range(patches_per_side):
            for x in range(patches_per_side):
                px = int((x / patches_per_side) * img_w)
                py = int((y / patches_per_side) * img_h)
                patches.append((px, py))

        return patches

    def get_supported_features(self) -> List[str]:
        return [
            "cross_modal_attention",
            "text_self_attention",
            "image_self_attention",
            "token_importance",
            "patch_attention",
            "confidence_estimation",
            "advanced_statistical_analysis",
            "attention_flow_analysis",
            "layer_wise_analysis",
            "multi_head_analysis",
            "attention_rollout",
            "token_importance_ranking",
            "attention_entropy",
        ]

    def run_advanced_analysis(self, analysis_type: str, image: Union[Image.Image, str],
                            question: str, **kwargs) -> Dict[str, Any]:
        """Run advanced analysis on the model's attention patterns."""
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        attention_output = self.extract_attention(image, question)

        from components.advanced_analysis import AdvancedAnalysisManager
        analysis_manager = AdvancedAnalysisManager()

        processed_image = self.preprocess_image(image)

        analysis_result = analysis_manager.run_analysis(
            analysis_type=analysis_type,
            attention_output=attention_output,
            image=processed_image,
            question=question,
            **kwargs
        )

        return {
            'analysis_type': analysis_result.analysis_type,
            'title': analysis_result.title,
            'description': analysis_result.description,
            'metrics': analysis_result.metrics,
            'insights': analysis_result.insights,
            'visualization_data': analysis_result.visualization.to_dict() if analysis_result.visualization else None,
            'raw_data': analysis_result.raw_data
        }

