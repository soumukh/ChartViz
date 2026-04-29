"""
MatCha model implementation for chart QA with attention extraction.

MatCha (Math reasoning and Chart derendering) is built on Pix2Struct
and specializes in chart question answering with numerical reasoning.
"""
import time
from typing import Dict, List, Optional, Tuple, Union, Any

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from rich.console import Console
from transformers import (
    Pix2StructForConditionalGeneration,
    Pix2StructProcessor,
    AutoProcessor,
)

from .base_model import BaseChartQAModel, ModelPrediction, AttentionOutput
from config import ModelConfig

console = Console()


class MatChaModel(BaseChartQAModel):
    """MatCha-ChartQA model implementation with attention extraction."""

    def __init__(self, model_config: ModelConfig, device: Optional[str] = None):
        super().__init__(model_config, device)
        self.model_name = "matcha_chartqa"

    def load_model(self) -> None:
        """Load MatCha model, processor, and tokenizer."""
        try:
            console.print(f"Loading MatCha from {self.config.local_dir}")

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA not available. MatCha requires GPU.")

            # Load processor
            try:
                self.processor = Pix2StructProcessor.from_pretrained(
                    str(self.config.local_dir),
                    local_files_only=True,
                )
                console.print("✓ Loaded Pix2StructProcessor")
            except Exception:
                self.processor = AutoProcessor.from_pretrained(
                    str(self.config.local_dir),
                    local_files_only=True,
                )
                console.print("✓ Loaded AutoProcessor (fallback)")

            # Load model with eager attention, directly onto target device.
            # Use device_map to avoid meta tensor issues with accelerate.
            self.model = Pix2StructForConditionalGeneration.from_pretrained(
                str(self.config.local_dir),
                local_files_only=True,
                torch_dtype=torch.float16 if "cuda" in self.device else torch.float32,
                attn_implementation="eager",
                device_map={"": self.device},
            )
            console.print("✓ Loaded Pix2StructForConditionalGeneration with eager attention")

            self.model.eval()
            console.print(f"✓ Model loaded on {self.device}")

            # Enable attention outputs
            self.model.config.output_attentions = True
            if hasattr(self.model, "decoder") and hasattr(self.model.decoder, "config"):
                self.model.decoder.config.output_attentions = True
                self.model.decoder.config.output_hidden_states = True
            if hasattr(self.model, "encoder") and hasattr(self.model.encoder, "config"):
                self.model.encoder.config.output_attentions = True

            # Set tokenizer from processor
            self.tokenizer = self.processor.tokenizer if hasattr(self.processor, "tokenizer") else None

            self.is_loaded = True
            console.print("✓ MatCha loaded successfully")

        except Exception as e:
            console.print(f"[red]Failed to load MatCha: {e}[/red]")
            raise RuntimeError(f"MatCha loading failed: {e}")

    def predict(self, image: Union[Image.Image, str], question: str) -> ModelPrediction:
        """Make a prediction using MatCha."""
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        start_time = time.time()
        image, question = self.validate_inputs(image, question)

        try:
            # Pix2Struct processes image+text header jointly
            inputs = self.processor(
                images=image,
                text=question,
                return_tensors="pt",
                max_patches=(self.config.max_image_size[0] // self.config.patch_size[0]) * (self.config.max_image_size[1] // self.config.patch_size[1]),
            )

            # Move to device with dtype conversion
            for k, v in inputs.items():
                if torch.is_tensor(v):
                    v = self._safe_dtype_conversion(v)
                    inputs[k] = v.to(self.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=256,
                    return_dict_in_generate=True,
                    output_scores=True,
                )

            # Decode
            answer = self.processor.decode(
                outputs.sequences[0], skip_special_tokens=True
            ).strip()

            # Confidence from scores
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
        """Extract attention weights from MatCha for explainability."""
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        if not self.config.supports_attention_extraction:
            raise RuntimeError("This model does not support attention extraction.")

        image, question = self.validate_inputs(image, question)

        try:
            self._setup_attention_hooks()

            inputs = self.processor(
                images=image,
                text=question,
                return_tensors="pt",
                max_patches=(self.config.max_image_size[0] // self.config.patch_size[0]) * (self.config.max_image_size[1] // self.config.patch_size[1]),
            )

            for k, v in inputs.items():
                if torch.is_tensor(v):
                    v = self._safe_dtype_conversion(v)
                    inputs[k] = v.to(self.device)

            console.print(f"[blue]🔍 MatCha: Extracting attention for: {question[:50]}...[/blue]")

            with torch.no_grad():
                gen_outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=5,
                    output_attentions=True,
                    output_hidden_states=True,
                    return_dict_in_generate=True,
                )

                encoder_attentions = getattr(gen_outputs, "encoder_attentions", None)
                decoder_attentions = getattr(gen_outputs, "decoder_attentions", None)
                cross_attentions = getattr(gen_outputs, "cross_attentions", None)

                # Unwrap nested tuples from generate() output
                if decoder_attentions and isinstance(decoder_attentions[0], tuple):
                    decoder_attentions = decoder_attentions[0]
                if cross_attentions and isinstance(cross_attentions[0], tuple):
                    cross_attentions = cross_attentions[0]

            # Get text tokens for visualization
            if self.tokenizer:
                decoder_input_ids = gen_outputs.sequences[0]
                text_tokens = self.tokenizer.convert_ids_to_tokens(decoder_input_ids)
            else:
                text_tokens = [f"token_{i}" for i in range(10)]

            attention_output = self._build_attention_output(
                encoder_attentions=encoder_attentions,
                decoder_attentions=decoder_attentions,
                cross_attentions=cross_attentions,
                text_tokens=text_tokens,
                image=image,
            )

            # Add prediction context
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
        encoder_attentions,
        decoder_attentions,
        cross_attentions,
        text_tokens: List[str],
        image: Image.Image,
    ) -> AttentionOutput:
        """Build AttentionOutput from raw attention tensors."""
        cross_attention = None
        text_self_attention = None
        image_self_attention = None

        # Process cross-attention (decoder attending to encoder / image patches)
        if cross_attentions and len(cross_attentions) > 0:
            last_cross = cross_attentions[-1]
            if torch.is_tensor(last_cross) and last_cross.numel() > 0:
                cross_attention = last_cross.mean(dim=1)[0]  # avg heads, remove batch
                if cross_attention.max().item() == 0:
                    cross_attention = None
                else:
                    console.print(f"[green]✓ Cross-attention: {cross_attention.shape}[/green]")

        # Process decoder self-attention
        if decoder_attentions and len(decoder_attentions) > 0:
            last_dec = decoder_attentions[-1]
            if torch.is_tensor(last_dec) and last_dec.numel() > 0:
                text_self_attention = last_dec.mean(dim=1)[0]

        # Process encoder self-attention
        if encoder_attentions and len(encoder_attentions) > 0:
            last_enc = encoder_attentions[-1]
            if torch.is_tensor(last_enc) and last_enc.numel() > 0:
                image_self_attention = last_enc.mean(dim=1)[0]

        # Derive pseudo cross-attention if real one is unavailable
        if cross_attention is None and encoder_attentions and decoder_attentions:
            cross_attention = self._derive_pseudo_cross_attention(
                encoder_attentions, decoder_attentions
            )

        image_patches = self.get_image_patches(image)

        return AttentionOutput(
            cross_attention=cross_attention,
            text_self_attention=text_self_attention,
            image_self_attention=image_self_attention,
            text_tokens=text_tokens,
            image_patch_coords=image_patches,
            layer_count=len(encoder_attentions) if encoder_attentions else 0,
            head_count=encoder_attentions[0].shape[1] if encoder_attentions and torch.is_tensor(encoder_attentions[0]) else 0,
            image_size=image.size,
            patch_size=self.config.patch_size,
        )

    def _derive_pseudo_cross_attention(self, encoder_attentions, decoder_attentions) -> Optional[torch.Tensor]:
        """Derive a pseudo cross-attention from encoder and decoder self-attention."""
        try:
            last_dec = decoder_attentions[-1]
            last_enc = encoder_attentions[-1]
            if not (torch.is_tensor(last_dec) and torch.is_tensor(last_enc)):
                return None

            text_importance = last_dec.mean(dim=1)[0].sum(dim=1)
            image_importance = last_enc.mean(dim=1)[0].sum(dim=1)

            cross = torch.outer(text_importance, image_importance)
            total = cross.sum()
            if total > 0:
                cross = cross / total
            console.print(f"[yellow]⚠️ Using derived pseudo cross-attention: {cross.shape}[/yellow]")
            return cross
        except Exception as e:
            console.print(f"[yellow]Failed to derive pseudo cross-attention: {e}[/yellow]")
            return None

    def _calculate_confidence(self, scores: Tuple[torch.Tensor]) -> float:
        """Calculate confidence from generation scores."""
        if not scores:
            return 0.5
        max_probs = []
        for score in scores:
            probs = F.softmax(score, dim=-1)
            max_probs.append(torch.max(probs).item())
        return float(sum(max_probs) / len(max_probs))

    def _is_attention_module(self, name: str, module: torch.nn.Module) -> bool:
        """Determine if a module is an attention module for Pix2Struct."""
        attention_patterns = ["attention", "self_attn", "cross_attn", "multihead_attn"]
        return any(p in name.lower() for p in attention_patterns)

    def get_image_patches(self, image: Image.Image) -> List[Tuple[int, int]]:
        """Get patch coordinates for attention visualization."""
        patch_size = self.config.patch_size[0]
        img_w, img_h = image.size

        # Pix2Struct uses variable-size patches; estimate a grid
        patches_x = max(1, img_w // patch_size)
        patches_y = max(1, img_h // patch_size)

        # Cap at a reasonable visualization grid
        vis_x = min(patches_x, 32)
        vis_y = min(patches_y, 32)

        patches = []
        for y in range(vis_y):
            for x in range(vis_x):
                px = int((x / vis_x) * img_w)
                py = int((y / vis_y) * img_h)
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

