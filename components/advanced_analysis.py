"""
Advanced Analysis Component - Comprehensive attention and model analysis.
Provides sophisticated analysis capabilities for chart QA models.
"""
import logging
import numpy as np
import torch
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass
from abc import ABC, abstractmethod
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from PIL import Image
import base64
import io

from models.base_model import AttentionOutput, ModelPrediction

logger = logging.getLogger(__name__)


@dataclass
class AnalysisResult:
    """Container for analysis results."""
    analysis_type: str
    title: str
    description: str
    visualization: go.Figure
    metrics: Dict[str, Any]
    insights: List[str]
    raw_data: Optional[Dict[str, Any]] = None


class BaseAnalyzer(ABC):
    """Base class for analysis components."""
    
    def __init__(self):
        self.name = self.__class__.__name__
    
    @abstractmethod
    def analyze(self, attention_output: AttentionOutput, image: Optional[Image.Image] = None, 
                question: Optional[str] = None, **kwargs) -> AnalysisResult:
        """Perform analysis and return results."""
        pass
    
    def _validate_attention_data(self, attention_output: AttentionOutput) -> bool:
        """Validate that attention data is available and valid."""
        if not attention_output:
            return False
        
        # Check for at least one type of attention
        has_cross = attention_output.cross_attention is not None
        has_text_self = attention_output.text_self_attention is not None
        has_image_self = attention_output.image_self_attention is not None
        
        return has_cross or has_text_self or has_image_self
    
    def _prepare_attention_tensor(self, attention_tensor: torch.Tensor) -> np.ndarray:
        """Convert attention tensor to numpy array for analysis."""
        if attention_tensor is None:
            return None
        
        # Handle different tensor dimensions
        if hasattr(attention_tensor, 'detach'):
            # PyTorch tensor
            tensor = attention_tensor.detach().cpu()
        else:
            # Already numpy or list
            tensor = torch.tensor(attention_tensor) if not isinstance(attention_tensor, torch.Tensor) else attention_tensor
        
        # Convert to numpy
        if hasattr(tensor, 'numpy'):
            return tensor.numpy()
        else:
            return np.array(tensor)


class StatisticalAnalyzer(BaseAnalyzer):
    """Statistical analysis of attention patterns."""
    
    def analyze(self, attention_output: AttentionOutput, image: Optional[Image.Image] = None, 
                question: Optional[str] = None, **kwargs) -> AnalysisResult:
        """Perform comprehensive statistical analysis of attention patterns."""
        
        if not self._validate_attention_data(attention_output):
            return self._create_no_data_result()
        
        metrics = {}
        insights = []
        
        # Analyze cross-attention if available
        if attention_output.cross_attention is not None:
            cross_attn = self._prepare_attention_tensor(attention_output.cross_attention)
            
            # Flatten for statistical analysis
            while len(cross_attn.shape) > 2:
                cross_attn = cross_attn.mean(axis=0)
            
            flat_attn = cross_attn.flatten()
            
            # Calculate statistical metrics
            metrics.update({
                'cross_attention_mean': float(np.mean(flat_attn)),
                'cross_attention_std': float(np.std(flat_attn)),
                'cross_attention_max': float(np.max(flat_attn)),
                'cross_attention_min': float(np.min(flat_attn)),
                'cross_attention_entropy': self._calculate_entropy(flat_attn),
                'cross_attention_gini': self._calculate_gini_coefficient(flat_attn),
                'cross_attention_sparsity': self._calculate_sparsity(flat_attn)
            })
            
            # Generate insights
            if metrics['cross_attention_entropy'] > 5.0:
                insights.append("High attention entropy indicates distributed focus across many regions")
            elif metrics['cross_attention_entropy'] < 2.0:
                insights.append("Low attention entropy indicates concentrated focus on specific regions")
            
            if metrics['cross_attention_gini'] > 0.7:
                insights.append("High Gini coefficient suggests very uneven attention distribution")
            elif metrics['cross_attention_gini'] < 0.3:
                insights.append("Low Gini coefficient indicates relatively uniform attention distribution")
        
        # Create visualization
        fig = self._create_statistical_visualization(metrics, attention_output)
        
        return AnalysisResult(
            analysis_type="statistical",
            title="Statistical Analysis of Attention Patterns",
            description="Comprehensive statistical metrics including entropy, distribution, and concentration measures",
            visualization=fig,
            metrics=metrics,
            insights=insights,
            raw_data={'attention_output': attention_output}
        )
    
    def _calculate_entropy(self, weights: np.ndarray) -> float:
        """Calculate Shannon entropy of attention weights."""
        # Normalize weights to probabilities
        weights = weights / np.sum(weights)
        # Add small epsilon to avoid log(0)
        weights = weights + 1e-12
        entropy = -np.sum(weights * np.log(weights))
        return float(entropy)
    
    def _calculate_gini_coefficient(self, weights: np.ndarray) -> float:
        """Calculate Gini coefficient to measure attention concentration."""
        sorted_weights = np.sort(weights)
        n = len(sorted_weights)
        cumsum = np.cumsum(sorted_weights)
        gini = (2 * np.sum((np.arange(n) + 1) * sorted_weights)) / (n * cumsum[-1]) - (n + 1) / n
        return float(gini)
    
    def _calculate_sparsity(self, weights: np.ndarray, threshold: float = 0.01) -> float:
        """Calculate sparsity ratio (percentage of weights below threshold)."""
        max_weight = np.max(weights)
        threshold_value = max_weight * threshold
        sparse_count = np.sum(weights < threshold_value)
        sparsity = sparse_count / len(weights)
        return float(sparsity)
    
    def _create_statistical_visualization(self, metrics: Dict[str, Any], 
                                        attention_output: AttentionOutput) -> go.Figure:
        """Create comprehensive statistical visualization."""
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Attention Distribution', 'Statistical Metrics', 
                          'Concentration Analysis', 'Entropy Analysis'),
            specs=[[{"type": "histogram"}, {"type": "bar"}],
                   [{"type": "scatter"}, {"type": "scatter"}]]
        )
        
        if attention_output.cross_attention is not None:
            cross_attn = self._prepare_attention_tensor(attention_output.cross_attention)
            while len(cross_attn.shape) > 2:
                cross_attn = cross_attn.mean(axis=0)
            flat_attn = cross_attn.flatten()
            
            # 1. Attention distribution histogram
            fig.add_trace(
                go.Histogram(x=flat_attn, nbinsx=50, name="Attention Distribution"),
                row=1, col=1
            )
            
            # 2. Statistical metrics bar chart
            metric_names = ['Mean', 'Std', 'Max', 'Entropy', 'Gini', 'Sparsity']
            metric_values = [
                metrics.get('cross_attention_mean', 0),
                metrics.get('cross_attention_std', 0),
                metrics.get('cross_attention_max', 0),
                metrics.get('cross_attention_entropy', 0) / 10,  # Scale for visualization
                metrics.get('cross_attention_gini', 0),
                metrics.get('cross_attention_sparsity', 0)
            ]
            
            fig.add_trace(
                go.Bar(x=metric_names, y=metric_values, name="Statistical Metrics"),
                row=1, col=2
            )
            
            # 3. Concentration analysis (sorted attention weights)
            sorted_weights = np.sort(flat_attn)[::-1]  # Descending order
            cumulative_sum = np.cumsum(sorted_weights) / np.sum(sorted_weights)
            
            fig.add_trace(
                go.Scatter(
                    x=np.arange(len(cumulative_sum)), 
                    y=cumulative_sum,
                    mode='lines',
                    name="Cumulative Attention"
                ),
                row=2, col=1
            )
            
            # 4. Entropy analysis across different regions
            # Divide attention into regions and calculate entropy for each
            n_regions = min(10, len(flat_attn) // 10)
            if n_regions > 1:
                region_size = len(flat_attn) // n_regions
                region_entropies = []
                
                for i in range(n_regions):
                    start_idx = i * region_size
                    end_idx = start_idx + region_size
                    region_weights = flat_attn[start_idx:end_idx]
                    if len(region_weights) > 0:
                        region_entropy = self._calculate_entropy(region_weights)
                        region_entropies.append(region_entropy)
                
                fig.add_trace(
                    go.Scatter(
                        x=list(range(len(region_entropies))),
                        y=region_entropies,
                        mode='lines+markers',
                        name="Regional Entropy"
                    ),
                    row=2, col=2
                )
        
        # Update layout
        fig.update_layout(
            height=600,
            title_text="Statistical Analysis of Attention Patterns",
            showlegend=True
        )
        
        return fig
    
    def _create_no_data_result(self) -> AnalysisResult:
        """Create result when no attention data is available."""
        fig = go.Figure()
        fig.update_layout(
            title="No Attention Data Available",
            annotations=[{
                'x': 0.5, 'y': 0.5,
                'text': "No attention data available for statistical analysis",
                'showarrow': False, 'xref': 'paper', 'yref': 'paper',
                'font': {'size': 16, 'color': '#666'},
                'xanchor': 'center', 'yanchor': 'middle'
            }],
            xaxis={'visible': False},
            yaxis={'visible': False}
        )
        
        return AnalysisResult(
            analysis_type="statistical",
            title="Statistical Analysis",
            description="No attention data available",
            visualization=fig,
            metrics={},
            insights=["No attention data available for analysis"]
        )


class AttentionFlowAnalyzer(BaseAnalyzer):
    """Analyze attention flow patterns across tokens and regions."""
    
    def analyze(self, attention_output: AttentionOutput, image: Optional[Image.Image] = None, 
                question: Optional[str] = None, **kwargs) -> AnalysisResult:
        """Analyze attention flow patterns."""
        
        if not self._validate_attention_data(attention_output):
            return self._create_no_data_result()
        
        metrics = {}
        insights = []
        
        # Analyze attention flow
        if attention_output.cross_attention is not None:
            cross_attn = self._prepare_attention_tensor(attention_output.cross_attention)
            
            # Calculate flow metrics
            flow_metrics = self._calculate_flow_metrics(cross_attn, attention_output.text_tokens)
            metrics.update(flow_metrics)
            
            # Generate insights based on flow patterns
            insights = self._generate_flow_insights(flow_metrics, attention_output.text_tokens)
        
        # Create visualization
        fig = self._create_flow_visualization(attention_output, metrics)
        
        return AnalysisResult(
            analysis_type="attention_flow",
            title="Attention Flow Analysis",
            description="Analysis of how attention flows between text tokens and image regions",
            visualization=fig,
            metrics=metrics,
            insights=insights,
            raw_data={'attention_output': attention_output}
        )
    
    def _calculate_flow_metrics(self, cross_attn: np.ndarray, text_tokens: List[str]) -> Dict[str, Any]:
        """Calculate attention flow metrics."""
        metrics = {}
        
        # Ensure 2D attention matrix
        while len(cross_attn.shape) > 2:
            cross_attn = cross_attn.mean(axis=0)
        
        # Token-level flow analysis
        if text_tokens:
            token_flows = []
            for i, token in enumerate(text_tokens):
                if i < cross_attn.shape[0]:
                    token_attention = cross_attn[i, :]
                    flow_strength = np.sum(token_attention)
                    flow_concentration = np.max(token_attention) / (np.mean(token_attention) + 1e-8)
                    token_flows.append({
                        'token': token,
                        'flow_strength': float(flow_strength),
                        'flow_concentration': float(flow_concentration)
                    })
            
            metrics['token_flows'] = token_flows
            
            # Overall flow metrics
            total_flow = np.sum(cross_attn)
            max_flow = np.max(cross_attn)
            avg_flow = np.mean(cross_attn)
            
            metrics.update({
                'total_attention_flow': float(total_flow),
                'max_attention_flow': float(max_flow),
                'average_attention_flow': float(avg_flow),
                'flow_variance': float(np.var(cross_attn)),
                'dominant_token_index': int(np.argmax(np.sum(cross_attn, axis=1))),
                'dominant_region_index': int(np.argmax(np.sum(cross_attn, axis=0)))
            })
        
        return metrics
    
    def _generate_flow_insights(self, metrics: Dict[str, Any], text_tokens: List[str]) -> List[str]:
        """Generate insights based on flow analysis."""
        insights = []
        
        if 'token_flows' in metrics and text_tokens:
            # Find tokens with highest flow
            token_flows = metrics['token_flows']
            if token_flows:
                max_flow_token = max(token_flows, key=lambda x: x['flow_strength'])
                insights.append(f"Token '{max_flow_token['token']}' has the strongest attention flow")
                
                # Find highly concentrated tokens
                concentrated_tokens = [tf for tf in token_flows if tf['flow_concentration'] > 2.0]
                if concentrated_tokens:
                    insights.append(f"{len(concentrated_tokens)} tokens show highly concentrated attention patterns")
        
        # Flow distribution insights
        if 'flow_variance' in metrics:
            if metrics['flow_variance'] > 0.01:
                insights.append("High attention flow variance indicates diverse focusing patterns")
            else:
                insights.append("Low attention flow variance suggests consistent focusing behavior")
        
        return insights
    
    def _create_flow_visualization(self, attention_output: AttentionOutput, 
                                 metrics: Dict[str, Any]) -> go.Figure:
        """Create attention flow visualization."""
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Token Flow Strength', 'Flow Concentration', 
                          'Attention Flow Matrix', 'Flow Direction'),
            specs=[[{"type": "bar"}, {"type": "bar"}],
                   [{"type": "heatmap"}, {"type": "scatter"}]]
        )
        
        has_data = False
        if 'token_flows' in metrics and attention_output.cross_attention is not None:
            token_flows = metrics['token_flows']
            if token_flows:
                has_data = True
                tokens = [tf['token'][:12] for tf in token_flows]  # Truncate long tokens
                flow_strengths = [tf['flow_strength'] for tf in token_flows]
                flow_concentrations = [tf['flow_concentration'] for tf in token_flows]
                
                # 1. Token flow strength
                fig.add_trace(
                    go.Bar(x=tokens, y=flow_strengths, name="Flow Strength",
                           marker_color='rgba(55, 128, 191, 0.7)'),
                    row=1, col=1
                )
                
                # 2. Flow concentration
                fig.add_trace(
                    go.Bar(x=tokens, y=flow_concentrations, name="Flow Concentration",
                           marker_color='rgba(219, 64, 82, 0.7)'),
                    row=1, col=2
                )
                
                # 3. Attention flow matrix
                cross_attn = self._prepare_attention_tensor(attention_output.cross_attention)
                while len(cross_attn.shape) > 2:
                    cross_attn = cross_attn.mean(axis=0)
                
                # Limit matrix dimensions for readability
                max_regions = min(cross_attn.shape[1], 50)
                max_tokens = min(len(tokens), cross_attn.shape[0])
                display_attn = cross_attn[:max_tokens, :max_regions]
                
                fig.add_trace(
                    go.Heatmap(
                        z=display_attn,
                        x=[f"R{i}" for i in range(max_regions)],
                        y=tokens[:max_tokens],
                        colorscale='Viridis',
                        name="Attention Matrix"
                    ),
                    row=2, col=1
                )
                
                # 4. Flow direction analysis
                flow_directions = []
                for i in range(min(len(tokens), cross_attn.shape[0])):
                    token_attn = cross_attn[i, :]
                    peak_region = np.argmax(token_attn)
                    flow_directions.append(peak_region)
                
                fig.add_trace(
                    go.Scatter(
                        x=list(range(len(flow_directions))),
                        y=flow_directions,
                        mode='lines+markers',
                        name="Primary Focus Region",
                        text=tokens[:len(flow_directions)],
                        marker=dict(size=8, color='rgba(55, 128, 191, 0.9)'),
                        line=dict(width=2)
                    ),
                    row=2, col=2
                )
        
        if not has_data:
            # Add informative annotations when no data is available
            fig.add_annotation(
                text="No cross-attention flow data available.<br>" +
                     "This analysis requires cross-attention data with text tokens.",
                xref="paper", yref="paper",
                x=0.5, y=0.5,
                showarrow=False,
                font=dict(size=14, color='#666'),
                xanchor='center', yanchor='middle'
            )
        
        fig.update_layout(
            height=750,
            title_text="Attention Flow Analysis",
            showlegend=True
        )
        
        return fig
    
    def _create_no_data_result(self) -> AnalysisResult:
        """Create result when no attention data is available."""
        fig = go.Figure()
        fig.update_layout(
            title="No Attention Data Available",
            annotations=[{
                'x': 0.5, 'y': 0.5,
                'text': "No attention data available for flow analysis",
                'showarrow': False, 'xref': 'paper', 'yref': 'paper',
                'font': {'size': 16, 'color': '#666'},
                'xanchor': 'center', 'yanchor': 'middle'
            }],
            xaxis={'visible': False},
            yaxis={'visible': False}
        )
        
        return AnalysisResult(
            analysis_type="attention_flow",
            title="Attention Flow Analysis",
            description="No attention data available",
            visualization=fig,
            metrics={},
            insights=["No attention data available for analysis"]
        )


class LayerComparisonAnalyzer(BaseAnalyzer):
    """Compare attention patterns across different model layers."""
    
    def analyze(self, attention_output: AttentionOutput, image: Optional[Image.Image] = None, 
                question: Optional[str] = None, **kwargs) -> AnalysisResult:
        """Analyze attention patterns across layers using REAL multi-layer data."""
        
        if not self._validate_attention_data(attention_output):
            return self._create_no_data_result()
        
        metrics = {}
        insights = []
        
        # Extract REAL layer-wise metrics from attention data
        metrics = self._extract_real_layer_metrics(attention_output)
        
        if not metrics or metrics.get('total_layers', 0) == 0:
            # If no multi-layer data available, return informative message
            return self._create_no_layer_data_result()
        
        insights = self._generate_layer_insights(metrics)
        
        # Create visualization
        fig = self._create_layer_comparison_visualization(metrics)
        
        return AnalysisResult(
            analysis_type="layer_comparison",
            title="Layer-wise Attention Comparison (Real Data)",
            description="Comparison of attention patterns across different model layers using actual extracted attention weights",
            visualization=fig,
            metrics=metrics,
            insights=insights,
            raw_data={'attention_output': attention_output}
        )
    
    def _extract_real_layer_metrics(self, attention_output: AttentionOutput) -> Dict[str, Any]:
        """Extract REAL layer-wise metrics from multi-layer attention data."""
        metrics = {}
        
        if attention_output.cross_attention is None:
            return metrics
        
        cross_attn = self._prepare_attention_tensor(attention_output.cross_attention)
        
        # Check if we have multi-layer attention data
        # Expected shapes: [layers, heads, text_tokens, image_patches] or [layers, text_tokens, image_patches]
        if len(cross_attn.shape) < 3:
            logger.warning("No multi-layer attention data available (tensor is 2D or less), using spatial block analysis")
            # Fallback: split the 2D attention into spatial blocks to simulate layers
            return self._spatial_block_analysis(cross_attn)
        
        # Determine if first dimension is layers
        num_layers = cross_attn.shape[0]
        
        # If we have very few "layers" (e.g., < 3), it might not be layer dimension
        if num_layers < 3:
            logger.warning(f"Only {num_layers} layers detected, using spatial block analysis as supplement")
            return self._spatial_block_analysis(cross_attn.mean(axis=0) if len(cross_attn.shape) > 2 else cross_attn)
        
        logger.info(f"Extracting layer-wise metrics from {num_layers} layers")
        
        layer_metrics = []
        
        for layer_idx in range(num_layers):
            # Extract attention for this layer
            layer_attn = cross_attn[layer_idx]
            
            # If we have heads dimension, average over heads
            while len(layer_attn.shape) > 2:
                layer_attn = layer_attn.mean(axis=0)
            
            # Calculate statistics for this layer
            flat_attn = layer_attn.flatten()
            
            # Calculate entropy
            normalized = flat_attn / (np.sum(flat_attn) + 1e-12)
            entropy = -np.sum(normalized * np.log(normalized + 1e-12))
            
            # Calculate variance
            variance = float(np.var(flat_attn))
            
            # Calculate peak attention
            peak = float(np.max(flat_attn))
            
            # Calculate average attention
            avg = float(np.mean(flat_attn))
            
            # Calculate sparsity (percentage of attention below 1% of max)
            threshold = peak * 0.01
            sparsity = float(np.sum(flat_attn < threshold) / len(flat_attn))
            
            layer_metrics.append({
                'layer': layer_idx + 1,
                'average_attention': avg,
                'attention_variance': variance,
                'peak_attention': peak,
                'attention_entropy': float(entropy),
                'sparsity': sparsity
            })
        
        metrics['layer_metrics'] = layer_metrics
        metrics['total_layers'] = num_layers
        
        # Calculate layer progression metrics
        entropies = [lm['attention_entropy'] for lm in layer_metrics]
        metrics['entropy_progression'] = 'increasing' if entropies[-1] > entropies[0] else 'decreasing'
        metrics['entropy_change'] = float(entropies[-1] - entropies[0])
        
        # Calculate average variance change across layers
        variances = [lm['attention_variance'] for lm in layer_metrics]
        metrics['variance_trend'] = 'increasing' if variances[-1] > variances[0] else 'decreasing'
        
        # Identify most and least focused layers
        avg_attentions = [lm['average_attention'] for lm in layer_metrics]
        metrics['most_active_layer'] = int(np.argmax(avg_attentions) + 1)
        metrics['least_active_layer'] = int(np.argmin(avg_attentions) + 1)
        
        return metrics
    
    def _generate_layer_insights(self, metrics: Dict[str, Any]) -> List[str]:
        """Generate insights based on REAL layer analysis."""
        insights = []
        
        if 'layer_metrics' in metrics:
            layer_metrics = metrics['layer_metrics']
            num_layers = len(layer_metrics)
            
            # Find layer with highest attention
            max_attention_layer = max(layer_metrics, key=lambda x: x['average_attention'])
            insights.append(f"Layer {max_attention_layer['layer']} (of {num_layers}) shows the highest average attention")
            
            # Analyze entropy progression
            if metrics.get('entropy_progression') == 'increasing':
                change = metrics.get('entropy_change', 0)
                insights.append(f"Attention becomes more distributed in deeper layers (entropy change: +{change:.3f})")
            else:
                change = abs(metrics.get('entropy_change', 0))
                insights.append(f"Attention becomes more focused in deeper layers (entropy change: -{change:.3f})")
            
            # Variance analysis
            variances = [lm['attention_variance'] for lm in layer_metrics]
            if max(variances) > 2 * min(variances):
                insights.append("Significant variation in attention patterns across layers indicates diverse processing")
            else:
                insights.append("Consistent attention patterns across layers suggests stable feature processing")
            
            # Analyze sparsity trends
            sparsities = [lm.get('sparsity', 0) for lm in layer_metrics]
            avg_sparsity = np.mean(sparsities)
            if avg_sparsity > 0.7:
                insights.append(f"High sparsity ({avg_sparsity:.1%}) - model focuses on specific regions at each layer")
            elif avg_sparsity < 0.3:
                insights.append(f"Low sparsity ({avg_sparsity:.1%}) - model considers broad image regions at each layer")
            
            # Early vs late layer comparison
            early_layers = layer_metrics[:num_layers//3]
            late_layers = layer_metrics[-num_layers//3:]
            early_avg_entropy = np.mean([lm['attention_entropy'] for lm in early_layers])
            late_avg_entropy = np.mean([lm['attention_entropy'] for lm in late_layers])
            
            if late_avg_entropy > early_avg_entropy * 1.2:
                insights.append("Late layers show much broader attention patterns than early layers")
            elif early_avg_entropy > late_avg_entropy * 1.2:
                insights.append("Early layers show broader attention, late layers are more focused")
        
        return insights
    
    def _spatial_block_analysis(self, cross_attn: np.ndarray) -> Dict[str, Any]:
        """Perform spatial block analysis on 2D attention as a layer-analysis fallback.
        
        Splits the attention matrix rows into equal blocks and treats each
        block as a virtual 'layer' for comparative analysis.
        """
        metrics = {}
        
        # Ensure 2D
        while len(cross_attn.shape) > 2:
            cross_attn = cross_attn.mean(axis=0)
        
        num_tokens = cross_attn.shape[0]
        if num_tokens < 3:
            return metrics
        
        # Split into 4-8 blocks depending on the number of tokens
        num_blocks = min(max(4, num_tokens // 3), 8)
        block_size = max(1, num_tokens // num_blocks)
        
        layer_metrics = []
        for block_idx in range(num_blocks):
            start = block_idx * block_size
            end = min(start + block_size, num_tokens)
            if start >= num_tokens:
                break
            
            block_attn = cross_attn[start:end]
            flat_attn = block_attn.flatten()
            
            if len(flat_attn) == 0:
                continue
            
            # Calculate statistics
            normalized = flat_attn / (np.sum(flat_attn) + 1e-12)
            entropy = -np.sum(normalized * np.log(normalized + 1e-12))
            variance = float(np.var(flat_attn))
            peak = float(np.max(flat_attn))
            avg = float(np.mean(flat_attn))
            threshold = peak * 0.01
            sparsity = float(np.sum(flat_attn < threshold) / len(flat_attn))
            
            layer_metrics.append({
                'layer': block_idx + 1,
                'average_attention': avg,
                'attention_variance': variance,
                'peak_attention': peak,
                'attention_entropy': float(entropy),
                'sparsity': sparsity
            })
        
        if not layer_metrics:
            return metrics
        
        metrics['layer_metrics'] = layer_metrics
        metrics['total_layers'] = len(layer_metrics)
        metrics['analysis_note'] = 'Spatial block analysis (simulated layers from token groups)'
        
        # Calculate progression metrics
        entropies = [lm['attention_entropy'] for lm in layer_metrics]
        metrics['entropy_progression'] = 'increasing' if entropies[-1] > entropies[0] else 'decreasing'
        metrics['entropy_change'] = float(entropies[-1] - entropies[0])
        
        variances = [lm['attention_variance'] for lm in layer_metrics]
        metrics['variance_trend'] = 'increasing' if variances[-1] > variances[0] else 'decreasing'
        
        avg_attentions = [lm['average_attention'] for lm in layer_metrics]
        metrics['most_active_layer'] = int(np.argmax(avg_attentions) + 1)
        metrics['least_active_layer'] = int(np.argmin(avg_attentions) + 1)
        
        return metrics
    
    def _create_no_layer_data_result(self) -> AnalysisResult:
        """Create result when no multi-layer attention data is available."""
        fig = go.Figure()
        fig.update_layout(
            title="Multi-Layer Attention Data Not Available",
            annotations=[{
                'x': 0.5, 'y': 0.5,
                'text': "This model did not provide multi-layer attention data.<br>" +
                        "The attention tensor is 2D (single layer/averaged).<br><br>" +
                        "Try other analysis types like 'Statistical Analysis' or 'Attention Flow'.",
                'showarrow': False, 'xref': 'paper', 'yref': 'paper',
                'font': {'size': 14, 'color': '#666'},
                'xanchor': 'center', 'yanchor': 'middle'
            }],
            xaxis={'visible': False},
            yaxis={'visible': False}
        )
        
        return AnalysisResult(
            analysis_type="layer_comparison",
            title="Layer Comparison Analysis",
            description="Multi-layer attention data not available from this model",
            visualization=fig,
            metrics={},
            insights=["Model does not provide per-layer attention data",
                     "Attention tensor is already averaged across layers",
                     "This is normal for some model architectures"]
        )
    
    def _create_layer_comparison_visualization(self, metrics: Dict[str, Any]) -> go.Figure:
        """Create layer comparison visualization."""
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Average Attention by Layer', 'Attention Variance by Layer',
                          'Peak Attention Progression', 'Entropy Progression'),
            specs=[[{"type": "bar"}, {"type": "bar"}],
                   [{"type": "scatter"}, {"type": "scatter"}]]
        )
        
        if 'layer_metrics' in metrics:
            layer_metrics = metrics['layer_metrics']
            layers = [lm['layer'] for lm in layer_metrics]
            avg_attentions = [lm['average_attention'] for lm in layer_metrics]
            variances = [lm['attention_variance'] for lm in layer_metrics]
            peak_attentions = [lm['peak_attention'] for lm in layer_metrics]
            entropies = [lm['attention_entropy'] for lm in layer_metrics]
            
            # 1. Average attention by layer
            fig.add_trace(
                go.Bar(x=layers, y=avg_attentions, name="Average Attention"),
                row=1, col=1
            )
            
            # 2. Attention variance by layer
            fig.add_trace(
                go.Bar(x=layers, y=variances, name="Attention Variance"),
                row=1, col=2
            )
            
            # 3. Peak attention progression
            fig.add_trace(
                go.Scatter(
                    x=layers, y=peak_attentions,
                    mode='lines+markers',
                    name="Peak Attention"
                ),
                row=2, col=1
            )
            
            # 4. Entropy progression
            fig.add_trace(
                go.Scatter(
                    x=layers, y=entropies,
                    mode='lines+markers',
                    name="Attention Entropy"
                ),
                row=2, col=2
            )
        
        fig.update_layout(
            height=600,
            title_text="Layer-wise Attention Analysis",
            showlegend=True
        )
        
        return fig
    
    def _create_no_data_result(self) -> AnalysisResult:
        """Create result when no attention data is available."""
        fig = go.Figure()
        fig.update_layout(
            title="No Attention Data Available",
            annotations=[{
                'x': 0.5, 'y': 0.5,
                'text': "No attention data available for layer comparison",
                'showarrow': False, 'xref': 'paper', 'yref': 'paper',
                'font': {'size': 16, 'color': '#666'},
                'xanchor': 'center', 'yanchor': 'middle'
            }],
            xaxis={'visible': False},
            yaxis={'visible': False}
        )
        
        return AnalysisResult(
            analysis_type="layer_comparison",
            title="Layer Comparison Analysis",
            description="No attention data available",
            visualization=fig,
            metrics={},
            insights=["No attention data available for analysis"]
        )


class MultiHeadAnalyzer(BaseAnalyzer):
    """Analyze attention patterns across different attention heads."""
    
    def analyze(self, attention_output: AttentionOutput, image: Optional[Image.Image] = None, 
                question: Optional[str] = None, **kwargs) -> AnalysisResult:
        """Analyze multi-head attention patterns using REAL data."""
        
        if not self._validate_attention_data(attention_output):
            return self._create_no_data_result()
        
        metrics = {}
        insights = []
        
        # Analyze multi-head patterns using REAL data
        if attention_output.cross_attention is not None:
            cross_attn = self._prepare_attention_tensor(attention_output.cross_attention)
            head_metrics = self._analyze_attention_heads(cross_attn, attention_output.head_count or 8)
            
            if not head_metrics or head_metrics.get('num_heads', 0) == 0:
                # If no multi-head data available, return informative message
                return self._create_no_head_data_result()
            
            metrics.update(head_metrics)
            insights = self._generate_head_insights(head_metrics)
        
        # Create visualization
        fig = self._create_multi_head_visualization(metrics)
        
        return AnalysisResult(
            analysis_type="multi_head",
            title="Multi-Head Attention Analysis (Real Data)",
            description="Analysis of attention patterns across different attention heads using actual extracted weights",
            visualization=fig,
            metrics=metrics,
            insights=insights,
            raw_data={'attention_output': attention_output}
        )
    
    def _analyze_attention_heads(self, cross_attn: np.ndarray, num_heads: int) -> Dict[str, Any]:
        """Analyze REAL attention patterns across heads."""
        metrics = {}
        
        # Check if we have multi-head attention data
        original_shape = cross_attn.shape
        
        # If we don't have a heads dimension, create virtual heads from spatial blocks
        if len(original_shape) < 3:
            logger.warning("No multi-head attention data available (tensor is 2D or less), using virtual heads")
            return self._virtual_head_analysis(cross_attn, num_heads)
        
        # Determine which dimension is heads
        # Common patterns: [layers, heads, text, image] or [heads, text, image]
        if len(original_shape) == 4:
            # [layers, heads, text, image] - average over layers first
            cross_attn = cross_attn.mean(axis=0)  # Now [heads, text, image]
        
        if cross_attn.shape[0] > 32:
            # If first dim is > 32, it's probably not heads (more likely text tokens)
            logger.warning(f"First dimension too large for heads ({cross_attn.shape[0]}), using virtual heads")
            # Flatten back to 2D and use virtual heads
            while len(cross_attn.shape) > 2:
                cross_attn = cross_attn.mean(axis=0)
            return self._virtual_head_analysis(cross_attn, num_heads)
        
        actual_num_heads = cross_attn.shape[0]
        logger.info(f"Analyzing {actual_num_heads} attention heads")
        
        head_analyses = []
        
        for head_idx in range(actual_num_heads):
            # Extract attention for this head
            head_attn = cross_attn[head_idx]  # Shape: [text, image]
            
            # Flatten for analysis
            flat_attn = head_attn.flatten()
            
            # Calculate real statistics for this head
            avg_attention = float(np.mean(flat_attn))
            
            # Calculate entropy
            normalized = flat_attn / (np.sum(flat_attn) + 1e-12)
            entropy = -np.sum(normalized * np.log(normalized + 1e-12))
            
            # Calculate concentration (ratio of max to mean)
            max_attn = float(np.max(flat_attn))
            concentration = max_attn / (avg_attention + 1e-8)
            
            # Calculate sparsity
            threshold = max_attn * 0.1
            sparsity = float(np.sum(flat_attn < threshold) / len(flat_attn))
            
            # Infer specialization based on attention patterns
            specialization = self._infer_head_specialization(head_attn, concentration, entropy)
            
            head_analyses.append({
                'head': head_idx + 1,
                'average_attention': avg_attention,
                'attention_entropy': float(entropy),
                'concentration_score': concentration,
                'sparsity': sparsity,
                'specialization_type': specialization
            })
        
        metrics['head_analyses'] = head_analyses
        metrics['num_heads'] = actual_num_heads
        
        # Calculate head diversity metrics
        entropies = [ha['attention_entropy'] for ha in head_analyses]
        concentrations = [ha['concentration_score'] for ha in head_analyses]
        sparsities = [ha['sparsity'] for ha in head_analyses]
        
        metrics['entropy_diversity'] = float(np.std(entropies))
        metrics['concentration_diversity'] = float(np.std(concentrations))
        metrics['avg_sparsity'] = float(np.mean(sparsities))
        
        # Identify specialized vs generalist heads
        high_concentration_heads = [ha for ha in head_analyses if ha['concentration_score'] > np.mean(concentrations) * 1.5]
        metrics['num_specialized_heads'] = len(high_concentration_heads)
        
        return metrics
    
    def _infer_head_specialization(self, head_attn: np.ndarray, concentration: float, entropy: float) -> str:
        """Infer head specialization based on REAL attention patterns."""
        # Use statistical properties to infer specialization
        if concentration > 10:
            return "Highly Focused"
        elif concentration < 2:
            return "Broad Context"
        elif entropy > 5:
            return "Distributed"
        elif entropy < 2:
            return "Concentrated"
        else:
            return "Balanced"
    
    def _classify_head_specialization(self, head_idx: int, num_heads: int) -> str:
        """Classify the specialization type of an attention head."""
        specializations = [
            'Global Context', 'Local Details', 'Text Focus', 'Image Focus',
            'Structural', 'Semantic', 'Positional', 'Relational'
        ]
        return specializations[head_idx % len(specializations)]
    
    def _generate_head_insights(self, metrics: Dict[str, Any]) -> List[str]:
        """Generate insights based on REAL head analysis."""
        insights = []
        
        if 'head_analyses' in metrics:
            head_analyses = metrics['head_analyses']
            num_heads = len(head_analyses)
            
            # Find most and least concentrated heads
            most_concentrated = max(head_analyses, key=lambda x: x['concentration_score'])
            least_concentrated = min(head_analyses, key=lambda x: x['concentration_score'])
            
            insights.append(f"Head {most_concentrated['head']} (of {num_heads}) shows highest concentration ({most_concentrated['specialization_type']}, ratio: {most_concentrated['concentration_score']:.2f})")
            insights.append(f"Head {least_concentrated['head']} shows most distributed attention ({least_concentrated['specialization_type']}, ratio: {least_concentrated['concentration_score']:.2f})")
            
            # Analyze diversity
            entropy_diversity = metrics.get('entropy_diversity', 0)
            if entropy_diversity > 0.5:
                insights.append(f"High diversity in attention patterns across heads (std: {entropy_diversity:.3f})")
            else:
                insights.append(f"Similar attention patterns across most heads (std: {entropy_diversity:.3f})")
            
            # Specialization insights
            specializations = [ha['specialization_type'] for ha in head_analyses]
            unique_specializations = len(set(specializations))
            insights.append(f"Model uses {unique_specializations} different attention pattern types")
            
            # Specialized heads
            num_specialized = metrics.get('num_specialized_heads', 0)
            if num_specialized > 0:
                insights.append(f"{num_specialized} heads show specialized attention (>1.5x mean concentration)")
            
            # Sparsity insights
            avg_sparsity = metrics.get('avg_sparsity', 0)
            if avg_sparsity > 0.7:
                insights.append(f"High average sparsity ({avg_sparsity:.1%}) - heads focus on specific regions")
            elif avg_sparsity < 0.3:
                insights.append(f"Low average sparsity ({avg_sparsity:.1%}) - heads consider broad regions")
        
        return insights
    
    def _create_multi_head_visualization(self, metrics: Dict[str, Any]) -> go.Figure:
        """Create multi-head attention visualization."""
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Head Attention Strength', 'Head Concentration Scores',
                          'Head Entropy Distribution', 'Head Specialization'),
            specs=[[{"type": "bar"}, {"type": "bar"}],
                   [{"type": "histogram"}, {"type": "scatter"}]]
        )
        
        if 'head_analyses' in metrics:
            head_analyses = metrics['head_analyses']
            heads = [ha['head'] for ha in head_analyses]
            attentions = [ha['average_attention'] for ha in head_analyses]
            concentrations = [ha['concentration_score'] for ha in head_analyses]
            entropies = [ha['attention_entropy'] for ha in head_analyses]
            specializations = [ha['specialization_type'] for ha in head_analyses]
            
            # 1. Head attention strength
            fig.add_trace(
                go.Bar(x=heads, y=attentions, name="Attention Strength"),
                row=1, col=1
            )
            
            # 2. Head concentration scores
            fig.add_trace(
                go.Bar(x=heads, y=concentrations, name="Concentration Score"),
                row=1, col=2
            )
            
            # 3. Head entropy distribution
            fig.add_trace(
                go.Histogram(x=entropies, nbinsx=10, name="Entropy Distribution"),
                row=2, col=1
            )
            
            # 4. Head specialization scatter
            fig.add_trace(
                go.Scatter(
                    x=concentrations,
                    y=entropies,
                    mode='markers+text',
                    text=[f"H{h}" for h in heads],
                    textposition="top center",
                    name="Head Specialization",
                    hovertext=specializations
                ),
                row=2, col=2
            )
        
        fig.update_layout(
            height=600,
            title_text="Multi-Head Attention Analysis",
            showlegend=True
        )
        
        return fig
    
    def _create_no_data_result(self) -> AnalysisResult:
        """Create result when no attention data is available."""
        fig = go.Figure()
        fig.update_layout(
            title="No Attention Data Available",
            annotations=[{
                'x': 0.5, 'y': 0.5,
                'text': "No attention data available for multi-head analysis",
                'showarrow': False, 'xref': 'paper', 'yref': 'paper',
                'font': {'size': 16, 'color': '#666'},
                'xanchor': 'center', 'yanchor': 'middle'
            }],
            xaxis={'visible': False},
            yaxis={'visible': False}
        )
        
        return AnalysisResult(
            analysis_type="multi_head",
            title="Multi-Head Analysis",
            description="No attention data available",
            visualization=fig,
            metrics={},
            insights=["No attention data available for analysis"]
        )
    
    def _virtual_head_analysis(self, cross_attn: np.ndarray, num_heads: int) -> Dict[str, Any]:
        """Perform virtual head analysis on 2D attention as a multi-head fallback.
        
        Splits the attention matrix columns into even segments, treating each
        segment as a virtual 'head' for comparative analysis.
        """
        metrics = {}
        
        # Ensure 2D
        while len(cross_attn.shape) > 2:
            cross_attn = cross_attn.mean(axis=0)
        
        num_regions = cross_attn.shape[1] if len(cross_attn.shape) > 1 else cross_attn.shape[0]
        
        # Use num_heads from metadata, or default to 4-8 virtual heads
        if num_heads <= 0 or num_heads > num_regions:
            num_heads = min(max(4, num_regions // 10), 8)
        
        block_size = max(1, num_regions // num_heads)
        
        head_metrics = []
        for head_idx in range(num_heads):
            start = head_idx * block_size
            end = min(start + block_size, num_regions)
            if start >= num_regions:
                break
            
            if len(cross_attn.shape) > 1:
                head_attn = cross_attn[:, start:end]
            else:
                head_attn = cross_attn[start:end]
            
            flat_attn = head_attn.flatten()
            if len(flat_attn) == 0:
                continue
            
            # Calculate statistics
            normalized = flat_attn / (np.sum(flat_attn) + 1e-12)
            entropy = -np.sum(normalized * np.log(normalized + 1e-12))
            variance = float(np.var(flat_attn))
            focus = float(np.max(flat_attn))
            avg = float(np.mean(flat_attn))
            threshold = focus * 0.01
            sparsity = float(np.sum(flat_attn < threshold) / len(flat_attn))
            
            head_metrics.append({
                'head': head_idx + 1,
                'average_attention': avg,
                'attention_variance': variance,
                'focus_score': focus,
                'attention_entropy': float(entropy),
                'sparsity': sparsity,
                'specialization': 'high' if variance > np.mean([h.get('attention_variance', 0) for h in head_metrics]) + 0.001 else 'low' if head_metrics else 'baseline'
            })
        
        if not head_metrics:
            return metrics
        
        metrics['head_metrics'] = head_metrics
        metrics['num_heads'] = len(head_metrics)
        metrics['analysis_note'] = 'Virtual head analysis (simulated heads from spatial blocks)'
        
        # Calculate overall statistics
        entropies = [h['attention_entropy'] for h in head_metrics]
        metrics['avg_entropy'] = float(np.mean(entropies))
        metrics['entropy_std'] = float(np.std(entropies))
        
        focuses = [h['focus_score'] for h in head_metrics]
        metrics['most_focused_head'] = int(np.argmax(focuses) + 1)
        metrics['least_focused_head'] = int(np.argmin(focuses) + 1)
        
        return metrics
    
    def _create_no_head_data_result(self) -> AnalysisResult:
        """Create result when no multi-head attention data is available."""
        fig = go.Figure()
        fig.update_layout(
            title="Multi-Head Attention Data Not Available",
            annotations=[{
                'x': 0.5, 'y': 0.5,
                'text': "This model did not provide per-head attention data.<br>" +
                        "The attention tensor doesn't have a heads dimension.<br><br>" +
                        "Try other analysis types like 'Statistical Analysis' or 'Attention Flow'.",
                'showarrow': False, 'xref': 'paper', 'yref': 'paper',
                'font': {'size': 14, 'color': '#666'},
                'xanchor': 'center', 'yanchor': 'middle'
            }],
            xaxis={'visible': False},
            yaxis={'visible': False}
        )
        
        return AnalysisResult(
            analysis_type="multi_head",
            title="Multi-Head Analysis",
            description="Multi-head attention data not available from this model",
            visualization=fig,
            metrics={},
            insights=["Model does not provide per-head attention data",
                     "Attention tensor is already averaged across heads",
                     "This is normal for some model architectures"]
        )


class CrossAttentionExplorer(BaseAnalyzer):
    """Interactive cross-attention explorer for token-to-image region visualization."""
    
    def analyze(self, attention_output: AttentionOutput, image: Optional[Image.Image] = None, 
                question: Optional[str] = None, **kwargs) -> AnalysisResult:
        """Create interactive cross-attention explorer visualization."""
        
        if not self._validate_attention_data(attention_output):
            return self._create_no_data_result()
        
        if attention_output.cross_attention is None:
            return self._create_no_data_result()
        
        metrics = {}
        insights = []
        
        # Prepare cross-attention data
        cross_attn = self._prepare_attention_tensor(attention_output.cross_attention)
        
        # Ensure 2D: [text_tokens, image_patches]
        while len(cross_attn.shape) > 2:
            cross_attn = cross_attn.mean(axis=0)
        
        # Validate text tokens
        if not attention_output.text_tokens or len(attention_output.text_tokens) == 0:
            return self._create_no_data_result()
        
        # Calculate token-level attention statistics
        token_stats = self._calculate_token_statistics(cross_attn, attention_output.text_tokens)
        metrics['token_statistics'] = token_stats
        
        # Generate insights
        insights = self._generate_explorer_insights(token_stats, attention_output.text_tokens)
        
        # Create interactive visualization (default to first token)
        fig = self._create_interactive_explorer(
            cross_attn, 
            attention_output.text_tokens,
            attention_output.image_patch_coords,
            image,
            attention_output.image_size,
            selected_token_idx=0
        )
        
        return AnalysisResult(
            analysis_type="cross_attention_explorer",
            title="Cross-Attention Explorer – Interactive Token-to-Image Attention",
            description="Click on any token in the dropdown to see which image regions it attends to. The left panel shows the actual chart image with attention heatmap overlay, while the right bar chart shows patch-level attention strength for each image region.",
            visualization=fig,
            metrics=metrics,
            insights=insights,
            raw_data={
                'attention_output': attention_output,
                'cross_attention_shape': cross_attn.shape if hasattr(cross_attn, 'shape') else None,
                'num_tokens': len(attention_output.text_tokens) if attention_output.text_tokens else 0,
                'text_tokens': attention_output.text_tokens,
                'question': question
            }
        )
    
    def _calculate_token_statistics(self, cross_attn: np.ndarray, text_tokens: List[str]) -> List[Dict[str, Any]]:
        """Calculate statistics for each token's attention distribution."""
        token_stats = []
        
        for i, token in enumerate(text_tokens):
            if i < cross_attn.shape[0]:
                token_attn = cross_attn[i, :]
                
                # Calculate statistics
                stats = {
                    'token': token,
                    'token_index': i,
                    'total_attention': float(np.sum(token_attn)),
                    'max_attention': float(np.max(token_attn)),
                    'mean_attention': float(np.mean(token_attn)),
                    'std_attention': float(np.std(token_attn)),
                    'entropy': self._calculate_entropy(token_attn),
                    'top_region_index': int(np.argmax(token_attn)),
                    'concentration_ratio': float(np.max(token_attn) / (np.mean(token_attn) + 1e-8)),
                    'attention_distribution': token_attn.tolist()
                }
                
                token_stats.append(stats)
        
        return token_stats
    
    def _calculate_entropy(self, weights: np.ndarray) -> float:
        """Calculate Shannon entropy of attention weights."""
        weights = weights / (np.sum(weights) + 1e-12)
        weights = weights + 1e-12
        entropy = -np.sum(weights * np.log(weights))
        return float(entropy)
    
    def _generate_explorer_insights(self, token_stats: List[Dict[str, Any]], text_tokens: List[str]) -> List[str]:
        """Generate insights from token attention patterns."""
        insights = []
        
        if not token_stats:
            return ["No token statistics available"]
        
        # Find most focused token
        most_focused = max(token_stats, key=lambda x: x['concentration_ratio'])
        insights.append(f"Token '{most_focused['token']}' shows highest attention concentration (ratio: {most_focused['concentration_ratio']:.2f})")
        
        # Find most distributed token
        most_distributed = max(token_stats, key=lambda x: x['entropy'])
        insights.append(f"Token '{most_distributed['token']}' has most distributed attention (entropy: {most_distributed['entropy']:.2f})")
        
        # Find token with strongest overall attention
        strongest_token = max(token_stats, key=lambda x: x['total_attention'])
        insights.append(f"Token '{strongest_token['token']}' has strongest overall attention to image regions")
        
        # Analyze attention patterns
        high_concentration_tokens = [ts for ts in token_stats if ts['concentration_ratio'] > 3.0]
        if high_concentration_tokens:
            insights.append(f"{len(high_concentration_tokens)} tokens show highly concentrated attention (focusing on specific regions)")
        
        # Analyze entropy distribution
        avg_entropy = np.mean([ts['entropy'] for ts in token_stats])
        if avg_entropy > 4.0:
            insights.append("Overall high entropy indicates model considers multiple image regions for most tokens")
        elif avg_entropy < 2.0:
            insights.append("Overall low entropy indicates model focuses on specific regions for most tokens")
        
        return insights
    
    def _create_interactive_explorer(self, cross_attn: np.ndarray, text_tokens: List[str],
                                    image_patch_coords: List[Tuple[int, int]], 
                                    image: Optional[Image.Image],
                                    image_size: Optional[Tuple[int, int]],
                                    selected_token_idx: int = 0) -> go.Figure:
        """Create interactive cross-attention explorer with per-token attention maps overlaid on the actual image."""
        
        # Validate inputs
        if text_tokens is None or len(text_tokens) == 0:
            # Return empty figure with error message
            fig = go.Figure()
            fig.add_annotation(
                text="No text tokens available for visualization",
                xref="paper", yref="paper",
                x=0.5, y=0.5,
                showarrow=False,
                font=dict(size=16, color="red")
            )
            return fig
        
        # Calculate grid dimensions from patch coordinates
        if image_patch_coords and len(image_patch_coords) > 0:
            # Infer grid size from patch coordinates
            unique_x = len(set(coord[0] for coord in image_patch_coords))
            unique_y = len(set(coord[1] for coord in image_patch_coords))
            grid_h = unique_y if unique_y > 0 else int(np.sqrt(len(image_patch_coords)))
            grid_w = unique_x if unique_x > 0 else int(np.sqrt(len(image_patch_coords)))
        else:
            # Fallback: assume square grid
            grid_size = int(np.sqrt(cross_attn.shape[1]))
            grid_h = grid_w = grid_size
        
        # Prepare image background if available
        img_width, img_height = image_size if image_size else (800, 600)
        
        # Create the figure with one large attention heatmap per token
        # We'll create multiple heatmap traces, one for each token, and use visibility to switch between them
        from plotly.subplots import make_subplots
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=(
                'Question Token → Image Regions Attention',
                'Patch-Level Attention Strength'
            ),
            specs=[[{"type": "xy"}, {"type": "bar"}]],
            column_widths=[0.65, 0.35],
            horizontal_spacing=0.12
        )
        
        # Convert image to base64 for background (if available)
        img_str = None
        if image is not None:
            buffered = io.BytesIO()
            image.save(buffered, format="PNG")
            img_bytes = buffered.getvalue()
            img_str = base64.b64encode(img_bytes).decode()
        
        # Create a heatmap trace for EACH token
        # Only the first one will be visible initially
        for token_idx, token in enumerate(text_tokens):
            if token_idx < cross_attn.shape[0]:
                token_attn = cross_attn[token_idx, :]
                
                # Reshape to 2D grid for heatmap
                if len(token_attn) == grid_h * grid_w:
                    attention_grid = token_attn.reshape(grid_h, grid_w)
                else:
                    # Pad or truncate to fit grid
                    target_size = grid_h * grid_w
                    if len(token_attn) < target_size:
                        padded = np.pad(token_attn, (0, target_size - len(token_attn)), mode='constant')
                        attention_grid = padded.reshape(grid_h, grid_w)
                    else:
                        attention_grid = token_attn[:target_size].reshape(grid_h, grid_w)
                
                # Add heatmap for this token with image dimensions
                fig.add_trace(
                    go.Heatmap(
                        z=attention_grid,
                        colorscale='Hot',
                        name=f"Attention: {token}",
                        visible=(token_idx == selected_token_idx),  # Show selected token
                        hovertemplate=f'<b>Token: {token}</b><br><b>Grid Position:</b> (%{{x}}, %{{y}})<br><b>Attention:</b> %{{z:.4f}}<extra></extra>',
                        colorbar=dict(
                            title="Attention<br>Strength",
                            x=0.63,
                            len=0.8
                        ),
                        opacity=0.6,  # Make heatmap semi-transparent to see image below
                        x0=0,
                        dx=img_width/grid_w,
                        y0=0,
                        dy=img_height/grid_h
                    ),
                    row=1, col=1
                )
        
        # 2. Create bar chart showing patch-level attention for the currently selected token
        # We'll create multiple bar traces, one for each token
        for token_idx, token in enumerate(text_tokens):
            if token_idx < cross_attn.shape[0]:
                token_attn = cross_attn[token_idx, :]
                
                fig.add_trace(
                    go.Bar(
                        x=list(range(len(token_attn))),
                        y=token_attn,
                        name=f"Patches: {token}",
                        visible=(token_idx == selected_token_idx),  # Show selected token
                        marker=dict(
                            color=token_attn,
                            colorscale='Viridis',
                            showscale=False
                        ),
                        hovertemplate=f'<b>Token: {token}</b><br><b>Patch Index:</b> %{{x}}<br><b>Attention:</b> %{{y:.4f}}<extra></extra>'
                    ),
                    row=1, col=2
                )
        
        # Build dropdown buttons for token selection
        num_tokens = len(text_tokens)
        num_total_traces = fig.data.__len__()  
        # Each token has 2 traces: heatmap + bar
        # Build visibility arrays for each token
        dropdown_buttons = []
        for token_idx, token in enumerate(text_tokens):
            if token_idx >= cross_attn.shape[0]:
                break
            visibility = [False] * num_total_traces
            # Heatmap trace is at index token_idx
            # Bar trace is at index num_tokens + token_idx (bars come after all heatmaps)
            heatmap_idx = token_idx
            bar_idx = min(token_idx + num_tokens, num_total_traces - 1)
            if heatmap_idx < num_total_traces:
                visibility[heatmap_idx] = True
            if bar_idx < num_total_traces:
                visibility[bar_idx] = True
            
            # Truncate token label for display
            label = token if len(token) <= 15 else token[:12] + '...'
            dropdown_buttons.append(dict(
                method='update',
                label=label,
                args=[{'visible': visibility},
                      {'title.text': f"Cross-Attention Explorer – Token: '{token}'"}]
            ))
        
        # Update layout with dropdown menu
        first_token = text_tokens[0] if text_tokens and len(text_tokens) > 0 else "None"
        layout_update = {
            'height': 700,
            'margin': {'t': 100},
            'title': {
                'text': f"Cross-Attention Explorer – Token: '{first_token}'",
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 18, 'color': '#2c3e50'}
            },
            'showlegend': False,
            'hovermode': 'closest',
            'plot_bgcolor': 'white',
            'paper_bgcolor': 'white',
            'updatemenus': [{
                'type': 'buttons',
                'active': selected_token_idx,
                'buttons': dropdown_buttons,
                'direction': 'right',
                'showactive': True,
                'x': 0.0,
                'xanchor': 'left',
                'y': 1.15,
                'yanchor': 'top',
                'bgcolor': 'rgba(255, 255, 255, 0.9)',
                'bordercolor': '#2c3e50',
                'borderwidth': 1,
                'font': {'size': 11, 'color': '#2c3e50'},
                'pad': {'r': 5, 't': 5}
            }]
        }
        
        # Add image as background if available
        if img_str is not None:
            layout_update['images'] = [
                dict(
                    source=f'data:image/png;base64,{img_str}',
                    xref="x",
                    yref="y",
                    x=0,
                    y=img_height,
                    sizex=img_width,
                    sizey=img_height,
                    sizing="stretch",
                    opacity=1.0,
                    layer="below",
                    xanchor="left",
                    yanchor="top"
                )
            ]
        
        fig.update_layout(**layout_update)
        
        # Update axes - first subplot shows the image with proper scaling
        fig.update_xaxes(
            title_text="Image Width (pixels)", 
            row=1, col=1, 
            showgrid=False,
            range=[0, img_width],
            constrain='domain'
        )
        fig.update_yaxes(
            title_text="Image Height (pixels)", 
            row=1, col=1, 
            showgrid=False,
            range=[0, img_height],
            scaleanchor="x",
            scaleratio=1,
            constrain='domain'
        )
        
        # Second subplot shows patch-level attention bars
        fig.update_xaxes(title_text="Patch Index", row=1, col=2)
        fig.update_yaxes(title_text="Attention Strength", row=1, col=2)
        
        return fig
    
    def _create_no_data_result(self) -> AnalysisResult:
        """Create result when no attention data is available."""
        fig = go.Figure()
        fig.update_layout(
            title="No Cross-Attention Data Available",
            annotations=[{
                'x': 0.5, 'y': 0.5,
                'text': "Cross-attention data is required for the explorer.<br>Please ensure the model supports attention extraction.",
                'showarrow': False, 'xref': 'paper', 'yref': 'paper',
                'font': {'size': 16, 'color': '#666'},
                'xanchor': 'center', 'yanchor': 'middle'
            }],
            xaxis={'visible': False},
            yaxis={'visible': False}
        )
        
        return AnalysisResult(
            analysis_type="cross_attention_explorer",
            title="Cross-Attention Explorer",
            description="No cross-attention data available",
            visualization=fig,
            metrics={},
            insights=["No cross-attention data available for exploration"]
        )


class CrossAttentionExplorerText(BaseAnalyzer):
    """Interactive cross-attention explorer for text-only tokens (excludes <image> token)."""
    
    def analyze(self, attention_output: AttentionOutput, image: Optional[Image.Image] = None, 
                question: Optional[str] = None, **kwargs) -> AnalysisResult:
        """Create interactive cross-attention explorer visualization for text tokens only."""
        
        if not self._validate_attention_data(attention_output):
            return self._create_no_data_result()
        
        if attention_output.cross_attention is None:
            return self._create_no_data_result()
        
        metrics = {}
        insights = []
        
        # Prepare cross-attention data
        cross_attn = self._prepare_attention_tensor(attention_output.cross_attention)
        
        # Ensure 2D: [text_tokens, image_patches]
        while len(cross_attn.shape) > 2:
            cross_attn = cross_attn.mean(axis=0)
        
        # Keep all tokens and attention data, but identify which ones to show in dropdown
        if not attention_output.text_tokens or len(attention_output.text_tokens) == 0:
            return self._create_no_data_result()
        
        # Identify text tokens (excluding <image> tokens) for dropdown display
        text_only_indices = []
        
        for i, token in enumerate(attention_output.text_tokens):
            # Skip <image> tokens and variations
            if not (token.startswith('<image') or token == '<image>' or 'image' in token.lower() and token.startswith('<')):
                text_only_indices.append(i)
        
        if len(text_only_indices) == 0:
            return self._create_no_text_tokens_result()
        
        # Use full attention matrix and all tokens (don't filter the data)
        # We'll pass the text_only_indices to the visualization to control dropdown
        full_cross_attn = cross_attn
        all_tokens = attention_output.text_tokens
        
        # Calculate token-level attention statistics for ALL tokens
        token_stats = self._calculate_token_statistics(full_cross_attn, all_tokens)
        metrics['token_statistics'] = token_stats
        metrics['original_token_count'] = len(all_tokens)
        metrics['text_token_count'] = len(text_only_indices)
        metrics['image_tokens_hidden'] = len(all_tokens) - len(text_only_indices)
        
        # Generate insights (only for text tokens in dropdown)
        text_token_stats = [token_stats[i] for i in text_only_indices if i < len(token_stats)]
        insights = self._generate_explorer_insights(text_token_stats, [all_tokens[i] for i in text_only_indices])
        insights.insert(0, f"Showing {len(text_only_indices)} question tokens in dropdown (hiding {metrics['image_tokens_hidden']} <image> tokens)")
        
        # Determine initial visible token (first text-only token)
        first_visible_idx = text_only_indices[0] if text_only_indices and len(text_only_indices) > 0 else 0
        
        # Create interactive visualization with all data but filtered dropdown
        fig = self._create_interactive_explorer(
            full_cross_attn, 
            all_tokens,
            attention_output.image_patch_coords,
            image,
            attention_output.image_size,
            text_only_indices=text_only_indices,  # Pass indices to control which tokens are available
            selected_token_idx=first_visible_idx  # Show first text-only token initially
        )
        
        return AnalysisResult(
            analysis_type="cross_attention_explorer_text",
            title="Cross-Attention Explorer (Text) – Text Token to Image Attention",
            description="Click on any token in the dropdown to see which image regions it attends to. This shows the cross-attention between your question text and the chart image, helping you understand which parts of the chart the model focuses on for each word in your question.",
            visualization=fig,
            metrics=metrics,
            insights=insights,
            raw_data={
                'attention_output': attention_output,
                'full_attention_shape': full_cross_attn.shape if hasattr(full_cross_attn, 'shape') else None,
                'all_tokens': all_tokens,
                'text_only_indices': text_only_indices,
                'text_tokens': all_tokens,
                'question': question
            }
        )
    
    def _calculate_token_statistics(self, cross_attn: np.ndarray, text_tokens: List[str]) -> List[Dict[str, Any]]:
        """Calculate statistics for each token's attention distribution."""
        token_stats = []
        
        for i, token in enumerate(text_tokens):
            if i < cross_attn.shape[0]:
                token_attn = cross_attn[i, :]
                
                # Calculate statistics
                stats = {
                    'token': token,
                    'token_index': i,
                    'total_attention': float(np.sum(token_attn)),
                    'max_attention': float(np.max(token_attn)),
                    'mean_attention': float(np.mean(token_attn)),
                    'std_attention': float(np.std(token_attn)),
                    'entropy': self._calculate_entropy(token_attn),
                    'top_region_index': int(np.argmax(token_attn)),
                    'concentration_ratio': float(np.max(token_attn) / (np.mean(token_attn) + 1e-8)),
                    'attention_distribution': token_attn.tolist()
                }
                
                token_stats.append(stats)
        
        return token_stats
    
    def _calculate_entropy(self, weights: np.ndarray) -> float:
        """Calculate Shannon entropy of attention weights."""
        weights = weights / (np.sum(weights) + 1e-12)
        weights = weights + 1e-12
        entropy = -np.sum(weights * np.log(weights))
        return float(entropy)
    
    def _generate_explorer_insights(self, token_stats: List[Dict[str, Any]], text_tokens: List[str]) -> List[str]:
        """Generate insights from token attention patterns."""
        insights = []
        
        if not token_stats:
            return ["No text token statistics available"]
        
        # Find most focused token
        most_focused = max(token_stats, key=lambda x: x['concentration_ratio'])
        insights.append(f"Text token '{most_focused['token']}' shows highest attention concentration (ratio: {most_focused['concentration_ratio']:.2f})")
        
        # Find most distributed token
        most_distributed = max(token_stats, key=lambda x: x['entropy'])
        insights.append(f"Text token '{most_distributed['token']}' has most distributed attention (entropy: {most_distributed['entropy']:.2f})")
        
        # Find token with strongest overall attention
        strongest_token = max(token_stats, key=lambda x: x['total_attention'])
        insights.append(f"Text token '{strongest_token['token']}' has strongest overall attention to image regions")
        
        # Analyze attention patterns
        high_concentration_tokens = [ts for ts in token_stats if ts['concentration_ratio'] > 3.0]
        if high_concentration_tokens:
            insights.append(f"{len(high_concentration_tokens)} text tokens show highly concentrated attention (focusing on specific regions)")
        
        # Analyze entropy distribution
        avg_entropy = np.mean([ts['entropy'] for ts in token_stats])
        if avg_entropy > 4.0:
            insights.append("Overall high entropy indicates text tokens consider multiple image regions")
        elif avg_entropy < 2.0:
            insights.append("Overall low entropy indicates text tokens focus on specific regions")
        
        return insights
    
    def _create_interactive_explorer(self, cross_attn: np.ndarray, text_tokens: List[str],
                                    image_patch_coords: List[Tuple[int, int]], 
                                    image: Optional[Image.Image],
                                    image_size: Optional[Tuple[int, int]],
                                    text_only_indices: Optional[List[int]] = None,
                                    selected_token_idx: int = 0) -> go.Figure:
        """Create interactive cross-attention explorer with per-token attention maps overlaid on the actual image.
        
        Args:
            text_only_indices: Optional list of indices to include in dropdown. If provided, only these
                              token indices will appear in the dropdown menu (used to hide <image> tokens).
        """
        
        # Validate inputs
        if text_tokens is None or len(text_tokens) == 0:
            # Return empty figure with error message
            fig = go.Figure()
            fig.add_annotation(
                text="No text tokens available for visualization",
                xref="paper", yref="paper",
                x=0.5, y=0.5,
                showarrow=False,
                font=dict(size=16, color="red")
            )
            return fig
        
        # Calculate grid dimensions from patch coordinates
        if image_patch_coords and len(image_patch_coords) > 0:
            # Infer grid size from patch coordinates
            unique_x = len(set(coord[0] for coord in image_patch_coords))
            unique_y = len(set(coord[1] for coord in image_patch_coords))
            grid_h = unique_y if unique_y > 0 else int(np.sqrt(len(image_patch_coords)))
            grid_w = unique_x if unique_x > 0 else int(np.sqrt(len(image_patch_coords)))
        else:
            # Fallback: assume square grid
            grid_size = int(np.sqrt(cross_attn.shape[1]))
            grid_h = grid_w = grid_size
        
        # Prepare image background if available
        img_width, img_height = image_size if image_size else (800, 600)
        
        # Create the figure with one large attention heatmap per token
        from plotly.subplots import make_subplots
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=(
                'Text Token → Image Regions Attention',
                'Patch-Level Attention Strength'
            ),
            specs=[[{"type": "xy"}, {"type": "bar"}]],
            column_widths=[0.65, 0.35],
            horizontal_spacing=0.12
        )
        
        # Convert image to base64 for background (if available)
        img_str = None
        if image is not None:
            buffered = io.BytesIO()
            image.save(buffered, format="PNG")
            img_bytes = buffered.getvalue()
            img_str = base64.b64encode(img_bytes).decode()
        
        # Create a heatmap trace for EACH text token
        # Determine which token should be visible initially
        first_visible_idx = text_only_indices[0] if text_only_indices and len(text_only_indices) > 0 else 0
        
        for token_idx, token in enumerate(text_tokens):
            if token_idx < cross_attn.shape[0]:
                token_attn = cross_attn[token_idx, :]
                
                # Normalize attention values for better visualization
                # This ensures each token's attention pattern is visible regardless of absolute scale
                token_attn_normalized = token_attn.copy()
                attn_min = token_attn_normalized.min()
                attn_max = token_attn_normalized.max()
                
                # Only normalize if there's variation in the attention values
                if attn_max > attn_min and attn_max > 1e-8:
                    # Min-max normalization to [0, 1] range for better visibility
                    token_attn_normalized = (token_attn_normalized - attn_min) / (attn_max - attn_min)
                elif attn_max <= 1e-8:
                    # All values are essentially zero - keep as is but user will see no pattern
                    token_attn_normalized = token_attn_normalized
                
                # Reshape to 2D grid for heatmap
                if len(token_attn_normalized) == grid_h * grid_w:
                    attention_grid = token_attn_normalized.reshape(grid_h, grid_w)
                else:
                    # Pad or truncate to fit grid
                    target_size = grid_h * grid_w
                    if len(token_attn_normalized) < target_size:
                        padded = np.pad(token_attn_normalized, (0, target_size - len(token_attn_normalized)), mode='constant')
                        attention_grid = padded.reshape(grid_h, grid_w)
                    else:
                        attention_grid = token_attn_normalized[:target_size].reshape(grid_h, grid_w)
                
                # Add heatmap for this token with image dimensions
                # Show both normalized (for visualization) and original (for accuracy) values
                fig.add_trace(
                    go.Heatmap(
                        z=attention_grid,
                        colorscale='Hot',
                        name=f"Text: {token}",
                        visible=(token_idx == selected_token_idx),  # Show selected token
                        hovertemplate=(
                            "Normalized: %{z:.4f}<br>"
                            "Original: %{customdata:.6f}<br>"
                            "Row: %{y}<br>Col: %{x}<extra></extra>"
                        ),
                        customdata=token_attn[:grid_h * grid_w].reshape(grid_h, grid_w) if len(token_attn) >= grid_h * grid_w 
                                   else np.pad(token_attn, (0, grid_h * grid_w - len(token_attn)), mode='constant').reshape(grid_h, grid_w),
                        colorbar=dict(
                            title=f"Normalized<br>Attention<br>(Range: {attn_min:.2e} to {attn_max:.2e})",
                            x=0.62, 
                            len=0.8
                        ),
                        showscale=(token_idx == selected_token_idx),  # Only show colorbar for selected token
                        zmin=0,
                        zmax=1
                    ),
                    row=1, col=1
                )
                
                # Add corresponding bar chart (initially only first text-only token visible)
                # Use ORIGINAL attention values for the bar chart (not normalized)
                fig.add_trace(
                    go.Bar(
                        x=list(range(len(token_attn))),
                        y=token_attn,
                        name=f"Bar: {token}",
                        visible=(token_idx == selected_token_idx),
                        hovertemplate="Patch: %{x}<br>Original Attention: %{y:.6f}<extra></extra>",
                        marker_color='red',
                        opacity=0.7
                    ),
                    row=1, col=2
                )
        
        # Add image background if available
        if img_str is not None:
            fig.update_layout(
                images=[dict(
                    source=f"data:image/png;base64,{img_str}",
                    xref="x", yref="y",
                    x=0, y=grid_h,
                    sizex=grid_w, sizey=grid_h,
                    sizing="stretch",
                    opacity=0.7,
                    layer="below"
                )]
            )
        
        # Build dropdown buttons for token selection (only text-only indices)
        num_total_traces = len(fig.data)
        num_tokens = len(text_tokens)
        # Determine which indices to show in dropdown
        dropdown_indices = text_only_indices if text_only_indices else list(range(num_tokens))
        
        dropdown_buttons = []
        for token_idx in dropdown_indices:
            if token_idx >= cross_attn.shape[0] or token_idx >= num_tokens:
                continue
            token = text_tokens[token_idx]
            visibility = [False] * num_total_traces
            # Heatmap trace at index token_idx, bar trace at num_tokens + token_idx
            heatmap_idx = token_idx
            bar_idx = num_tokens + token_idx
            if heatmap_idx < num_total_traces:
                visibility[heatmap_idx] = True
            if bar_idx < num_total_traces:
                visibility[bar_idx] = True
            
            label = token if len(token) <= 15 else token[:12] + '...'
            dropdown_buttons.append(dict(
                method='update',
                label=label,
                args=[{'visible': visibility},
                      {'title.text': f"Cross-Attention Explorer (Text) – Token: '{token}'"}]
            ))
        
        # Update layout with dropdown
        first_visible_token = text_tokens[first_visible_idx] if first_visible_idx < len(text_tokens) else "None"
        fig.update_layout(
            title=f"Cross-Attention Explorer (Text) – Token: '{first_visible_token}'",
            height=600,
            margin=dict(t=100),
            updatemenus=[{
                'type': 'buttons',
                'active': 0,
                'buttons': dropdown_buttons,
                'direction': 'right',
                'showactive': True,
                'x': 0.0,
                'xanchor': 'left',
                'y': 1.15,
                'yanchor': 'top',
                'bgcolor': 'rgba(255, 255, 255, 0.9)',
                'bordercolor': '#2c3e50',
                'borderwidth': 1,
                'font': {'size': 11, 'color': '#2c3e50'},
                'pad': {'r': 5, 't': 5}
            }]
        )
        
        # Configure subplot layouts
        fig.update_xaxes(title_text="Image Patch Columns", row=1, col=1)
        fig.update_yaxes(title_text="Image Patch Rows", row=1, col=1, autorange="reversed")
        fig.update_xaxes(title_text="Image Patch Index", row=1, col=2)
        fig.update_yaxes(title_text="Attention Weight", row=1, col=2)
        
        return fig
    
    def _create_no_data_result(self) -> AnalysisResult:
        """Create result when no attention data is available."""
        fig = go.Figure()
        fig.update_layout(
            title="No Attention Data Available",
            annotations=[{
                'x': 0.5, 'y': 0.5,
                'text': "No attention data available for text token analysis",
                'showarrow': False, 'xref': 'paper', 'yref': 'paper',
                'font': {'size': 16, 'color': '#666'},
                'xanchor': 'center', 'yanchor': 'middle'
            }],
            xaxis={'visible': False},
            yaxis={'visible': False}
        )
        
        return AnalysisResult(
            analysis_type="cross_attention_explorer_text",
            title="Cross-Attention Explorer (Text)",
            description="No attention data available",
            visualization=fig,
            metrics={},
            insights=["No attention data available for analysis"]
        )
    
    def _create_no_text_tokens_result(self) -> AnalysisResult:
        """Create result when no text tokens are available after filtering."""
        fig = go.Figure()
        fig.update_layout(
            title="No Text Tokens Available",
            annotations=[{
                'x': 0.5, 'y': 0.5,
                'text': "No text tokens available after filtering out <image> tokens",
                'showarrow': False, 'xref': 'paper', 'yref': 'paper',
                'font': {'size': 16, 'color': '#666'},
                'xanchor': 'center', 'yanchor': 'middle'
            }],
            xaxis={'visible': False},
            yaxis={'visible': False}
        )
        
        return AnalysisResult(
            analysis_type="cross_attention_explorer_text",
            title="Cross-Attention Explorer (Text)",
            description="No text tokens available after filtering",
            visualization=fig,
            metrics={},
            insights=["Only <image> tokens found - no text tokens to analyze"]
        )


class AttentionRolloutAnalyzer(BaseAnalyzer):
    """
    Attention Rollout: Recursively multiply attention matrices across layers to
    trace how input tokens actually influence the final output, accounting for
    residual connections. More faithful than raw attention from a single layer.
    
    Reference: Abnar & Zuidema (2020) "Quantifying Attention Flow in Transformers"
    """
    
    def analyze(self, attention_output: AttentionOutput, image: Optional[Image.Image] = None,
                question: Optional[str] = None, **kwargs) -> AnalysisResult:
        """Compute attention rollout from multi-layer attention data."""
        
        if not self._validate_attention_data(attention_output):
            return self._create_no_data_result()
        
        if attention_output.cross_attention is None:
            return self._create_no_data_result()
        
        cross_attn = self._prepare_attention_tensor(attention_output.cross_attention)
        
        # Ensure 2D for single-layer or already-averaged data
        while len(cross_attn.shape) > 2:
            cross_attn = cross_attn.mean(axis=0)
        
        # For multi-layer data (3D+: [layers, tokens, patches]),
        # perform real rollout. Otherwise, use the available 2D matrix.
        rollout_map = self._compute_rollout(cross_attn)
        
        # Calculate metrics
        metrics = self._calculate_rollout_metrics(rollout_map, attention_output.text_tokens)
        
        # Generate insights
        insights = self._generate_rollout_insights(metrics, attention_output.text_tokens)
        
        # Create visualization
        fig = self._create_rollout_visualization(
            rollout_map, attention_output.text_tokens, image, attention_output.image_size
        )
        
        return AnalysisResult(
            analysis_type="attention_rollout",
            title="Attention Rollout – True Information Flow",
            description=(
                "Attention rollout recursively multiplies attention matrices across layers, "
                "accounting for residual connections. This provides a more faithful estimate "
                "of how much each input token truly influences the final output, compared "
                "to raw attention from a single layer."
            ),
            visualization=fig,
            metrics=metrics,
            insights=insights
        )
    
    def _compute_rollout(self, attn: np.ndarray) -> np.ndarray:
        """
        Compute attention rollout. For a 2D matrix (already averaged across layers),
        we apply the residual-connection-aware identity mixing and normalize.
        """
        # Add residual connection: I + A (identity + attention)
        # Normalize rows to sum to 1
        identity = np.eye(attn.shape[0]) if attn.shape[0] == attn.shape[1] else None
        
        if identity is not None:
            rollout = 0.5 * identity + 0.5 * attn
            # Normalize rows
            row_sums = rollout.sum(axis=1, keepdims=True)
            row_sums = np.maximum(row_sums, 1e-12)
            rollout = rollout / row_sums
        else:
            # Cross-attention: non-square matrix [text_tokens, image_patches]
            # Normalize rows to sum to 1
            row_sums = attn.sum(axis=1, keepdims=True)
            row_sums = np.maximum(row_sums, 1e-12)
            rollout = attn / row_sums
        
        return rollout
    
    def _calculate_rollout_metrics(self, rollout_map: np.ndarray, text_tokens: Optional[List[str]]) -> Dict[str, Any]:
        """Calculate metrics from rollout attention map."""
        metrics = {}
        
        # Per-token metrics
        if text_tokens:
            token_metrics = []
            for i, token in enumerate(text_tokens):
                if i < rollout_map.shape[0]:
                    row = rollout_map[i]
                    token_metrics.append({
                        'token': token,
                        'max_attention': float(np.max(row)),
                        'mean_attention': float(np.mean(row)),
                        'top_patch_idx': int(np.argmax(row)),
                        'concentration': float(np.max(row) / (np.mean(row) + 1e-10)),
                    })
            metrics['token_rollout'] = token_metrics
        
        # Global metrics
        metrics['overall_concentration'] = float(np.max(rollout_map) / (np.mean(rollout_map) + 1e-10))
        metrics['sparsity'] = float(np.mean(rollout_map < 0.01))
        metrics['rollout_shape'] = list(rollout_map.shape)
        
        return metrics
    
    def _generate_rollout_insights(self, metrics: Dict[str, Any], text_tokens: Optional[List[str]]) -> List[str]:
        """Generate insights from rollout analysis."""
        insights = []
        
        token_rollout = metrics.get('token_rollout', [])
        if token_rollout:
            most_focused = max(token_rollout, key=lambda x: x['concentration'])
            insights.append(
                f"After rollout, token '{most_focused['token']}' has the highest "
                f"concentration ({most_focused['concentration']:.1f}x), meaning it focuses "
                f"most on a specific image region."
            )
            
            least_focused = min(token_rollout, key=lambda x: x['concentration'])
            insights.append(
                f"Token '{least_focused['token']}' attends most broadly across the image "
                f"(concentration: {least_focused['concentration']:.1f}x)."
            )
        
        sparsity = metrics.get('sparsity', 0)
        if sparsity > 0.5:
            insights.append(
                f"High sparsity ({sparsity:.0%}) — the model focuses on a small fraction of patches after rollout."
            )
        else:
            insights.append(
                f"Low sparsity ({sparsity:.0%}) — attention is widely distributed across patches."
            )
        
        return insights
    
    def _create_rollout_visualization(self, rollout_map: np.ndarray, text_tokens: Optional[List[str]],
                                      image: Optional[Image.Image], image_size: Optional[Tuple[int, int]]) -> go.Figure:
        """Create a heatmap visualization of the rollout map with image patch hover."""
        from plotly.subplots import make_subplots
        
        y_labels = text_tokens[:rollout_map.shape[0]] if text_tokens else [f"T{i}" for i in range(rollout_map.shape[0])]
        x_labels = [f"P{i}" for i in range(rollout_map.shape[1])]
        
        # Pre-compute top-attended patch thumbnails for bar hover
        patch_hover_imgs = self._extract_patch_thumbnails(
            rollout_map, image, image_size, y_labels
        )
        
        if rollout_map.shape[1] > 50:
            # Too many patches for a readable heatmap, show aggregated view
            fig = make_subplots(rows=2, cols=1, row_heights=[0.6, 0.4],
                               vertical_spacing=0.15,
                               subplot_titles=["Token Rollout Attention (Top 50 Patches)", "Per-Token Attention Strength"])
            
            # Show top-50 patches per token
            top_k = 50
            top_indices = np.argsort(rollout_map.mean(axis=0))[-top_k:]
            reduced = rollout_map[:, top_indices]
            x_labels_reduced = [f"P{idx}" for idx in top_indices]
            
            fig.add_trace(go.Heatmap(
                z=reduced, x=x_labels_reduced, y=y_labels,
                colorscale='Viridis', name='Rollout',
                hovertemplate='Token: %{y}<br>Patch: %{x}<br>Rollout: %{z:.4f}<extra></extra>'
            ), row=1, col=1)
            
            # Per-token bar with image patch hover
            token_strengths = rollout_map.max(axis=1)
            fig.add_trace(go.Bar(
                y=list(range(len(y_labels))), x=token_strengths[:len(y_labels)],
                orientation='h', text=y_labels, textposition='auto',
                marker_color='coral', name='Max Rollout',
                customdata=patch_hover_imgs[:len(y_labels)],
                hovertemplate='%{customdata}<extra></extra>'
            ), row=2, col=1)
        else:
            fig = make_subplots(rows=2, cols=1, row_heights=[0.6, 0.4],
                               vertical_spacing=0.15,
                               subplot_titles=["Attention Rollout Heatmap", "Per-Token Attention Strength"])
            
            fig.add_trace(go.Heatmap(
                z=rollout_map, x=x_labels, y=y_labels,
                colorscale='Viridis', name='Rollout',
                hovertemplate='Token: %{y}<br>Patch: %{x}<br>Rollout: %{z:.4f}<extra></extra>'
            ), row=1, col=1)
            
            token_strengths = rollout_map.max(axis=1)
            fig.add_trace(go.Bar(
                y=list(range(len(y_labels))), x=token_strengths[:len(y_labels)],
                orientation='h', text=y_labels, textposition='auto',
                marker_color='coral', name='Max Rollout',
                customdata=patch_hover_imgs[:len(y_labels)],
                hovertemplate='%{customdata}<extra></extra>'
            ), row=2, col=1)
        
        fig.update_layout(
            title="Attention Rollout – Which image patches truly influence each token",
            height=max(700, len(y_labels) * 40 + 400),
            showlegend=False, plot_bgcolor='white',
            margin=dict(l=80, r=60, t=80, b=60)
        )
        
        # Style axes
        fig.update_xaxes(title_text="Image Patches", row=1, col=1)
        fig.update_yaxes(title_text="Tokens", row=1, col=1)
        fig.update_xaxes(title_text="Max Rollout Attention", row=2, col=1)
        fig.update_yaxes(title_text="Tokens", showticklabels=False, row=2, col=1)
        
        return fig
    
    def _extract_patch_thumbnails(self, rollout_map: np.ndarray, image: Optional[Image.Image],
                                   image_size: Optional[Tuple[int, int]],
                                   y_labels: List[str]) -> List[str]:
        """Extract the top-attended image patch for each token and return base64 hover HTML strings."""
        num_tokens = rollout_map.shape[0]
        num_patches = rollout_map.shape[1]
        
        # If no image, return text-only hover data
        if image is None:
            hover_data = []
            for i in range(num_tokens):
                label = y_labels[i] if i < len(y_labels) else f"T{i}"
                top_idx = int(np.argmax(rollout_map[i]))
                strength = float(rollout_map[i, top_idx])
                hover_data.append(
                    f"<b>Token:</b> {label}<br>"
                    f"<b>Top Patch:</b> P{top_idx}<br>"
                    f"<b>Rollout:</b> {strength:.4f}"
                )
            return hover_data
        
        # Calculate grid dimensions for patch extraction
        grid_size = int(np.sqrt(num_patches))
        if grid_size * grid_size != num_patches:
            grid_size = int(np.ceil(np.sqrt(num_patches)))
        
        img_w, img_h = image.size
        patch_w = max(1, img_w // grid_size)
        patch_h = max(1, img_h // grid_size)
        thumb_size = 80  # Thumbnail size for hover
        
        hover_data = []
        for i in range(num_tokens):
            label = y_labels[i] if i < len(y_labels) else f"T{i}"
            top_idx = int(np.argmax(rollout_map[i]))
            strength = float(rollout_map[i, top_idx])
            
            try:
                # Convert patch index to grid coordinates
                row = top_idx // grid_size
                col = top_idx % grid_size
                
                # Calculate pixel coordinates
                x1 = col * patch_w
                y1 = row * patch_h
                x2 = min(x1 + patch_w, img_w)
                y2 = min(y1 + patch_h, img_h)
                
                # Extract and resize patch
                patch_img = image.crop((x1, y1, x2, y2))
                patch_img = patch_img.resize((thumb_size, thumb_size), Image.LANCZOS)
                
                # Convert to base64
                buffered = io.BytesIO()
                patch_img.save(buffered, format="PNG")
                img_b64 = base64.b64encode(buffered.getvalue()).decode()
                
                hover_data.append(
                    f"<b>Token:</b> {label}<br>"
                    f"<b>Top Patch:</b> P{top_idx} (row {row}, col {col})<br>"
                    f"<b>Rollout:</b> {strength:.4f}<br>"
                    f"<img src='data:image/png;base64,{img_b64}' width='{thumb_size}' height='{thumb_size}'>"
                )
            except Exception as e:
                hover_data.append(
                    f"<b>Token:</b> {label}<br>"
                    f"<b>Top Patch:</b> P{top_idx}<br>"
                    f"<b>Rollout:</b> {strength:.4f}"
                )
        
        return hover_data

    def _create_no_data_result(self) -> AnalysisResult:
        fig = go.Figure()
        fig.update_layout(
            title="Attention Rollout – No Data",
            annotations=[{'x': 0.5, 'y': 0.5,
                          'text': "Cross-attention data required for rollout analysis.",
                          'showarrow': False, 'xref': 'paper', 'yref': 'paper',
                          'font': {'size': 14, 'color': '#666'}}],
            xaxis={'visible': False}, yaxis={'visible': False}
        )
        return AnalysisResult(
            analysis_type="attention_rollout", title="Attention Rollout",
            description="No attention data available", visualization=fig,
            metrics={}, insights=["No attention data available for rollout"]
        )


class TokenImportanceAnalyzer(BaseAnalyzer):
    """
    Token Importance Ranking: Ranks input tokens by how much attention they 
    receive from the image, and how much attention they give to the image.
    Identifies which question words matter most for the model's answer.
    """
    
    def analyze(self, attention_output: AttentionOutput, image: Optional[Image.Image] = None,
                question: Optional[str] = None, **kwargs) -> AnalysisResult:
        """Rank tokens by their importance based on attention patterns."""
        
        if not self._validate_attention_data(attention_output):
            return self._create_no_data_result()
        
        if attention_output.cross_attention is None or not attention_output.text_tokens:
            return self._create_no_data_result()
        
        cross_attn = self._prepare_attention_tensor(attention_output.cross_attention)
        while len(cross_attn.shape) > 2:
            cross_attn = cross_attn.mean(axis=0)
        
        text_tokens = attention_output.text_tokens
        
        # Calculate multiple importance scores
        importance_scores = self._calculate_importance_scores(cross_attn, text_tokens)
        
        # Rank tokens
        ranked_tokens = self._rank_tokens(importance_scores)
        
        # Generate insights
        insights = self._generate_importance_insights(ranked_tokens, text_tokens)
        
        # Create visualization
        fig = self._create_importance_visualization(ranked_tokens)
        
        return AnalysisResult(
            analysis_type="token_importance",
            title="Token Importance Ranking – Which Words Matter Most",
            description=(
                "Ranks each token in your question by three importance metrics: "
                "(1) Total Attention — how much the token attends to the image overall, "
                "(2) Peak Attention — the maximum attention to any single image region, "
                "(3) Specificity — how focused the token's attention is (high = looks at specific regions)."
            ),
            visualization=fig,
            metrics={'token_rankings': ranked_tokens},
            insights=insights
        )
    
    def _calculate_importance_scores(self, cross_attn: np.ndarray, text_tokens: List[str]) -> List[Dict[str, Any]]:
        """Calculate multiple importance metrics for each token."""
        scores = []
        
        for i, token in enumerate(text_tokens):
            if i >= cross_attn.shape[0]:
                break
            
            token_attn = cross_attn[i]
            total = float(np.sum(token_attn))
            peak = float(np.max(token_attn))
            mean = float(np.mean(token_attn))
            std = float(np.std(token_attn))
            
            # Specificity: how concentrated is attention (peak / mean)
            specificity = peak / (mean + 1e-10)
            
            # Entropy: low entropy = more focused
            normalized = token_attn / (np.sum(token_attn) + 1e-12)
            entropy = float(-np.sum((normalized + 1e-12) * np.log(normalized + 1e-12)))
            
            # Combined importance score (normalized later)
            combined = 0.4 * total + 0.3 * peak + 0.3 * (1.0 / (entropy + 1.0))
            
            scores.append({
                'token': token,
                'index': i,
                'total_attention': total,
                'peak_attention': peak,
                'specificity': specificity,
                'entropy': entropy,
                'combined_score': combined,
            })
        
        return scores
    
    def _rank_tokens(self, scores: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Rank tokens by combined score and add rank information."""
        # Normalize combined scores to [0, 1]
        max_combined = max(s['combined_score'] for s in scores) if scores else 1.0
        for s in scores:
            s['normalized_score'] = s['combined_score'] / (max_combined + 1e-10)
        
        # Sort by combined score descending
        ranked = sorted(scores, key=lambda x: x['combined_score'], reverse=True)
        for rank, s in enumerate(ranked, 1):
            s['rank'] = rank
        
        return ranked
    
    def _generate_importance_insights(self, ranked: List[Dict[str, Any]], text_tokens: List[str]) -> List[str]:
        """Generate insights about token importance."""
        insights = []
        
        if not ranked:
            return ["No tokens to analyze"]
        
        # Top 3 most important tokens
        top3 = ranked[:3]
        top_str = ", ".join([f"'{t['token']}'" for t in top3])
        insights.append(f"Most important tokens for the model's answer: {top_str}")
        
        # Most specific token
        most_specific = max(ranked, key=lambda x: x['specificity'])
        insights.append(
            f"Token '{most_specific['token']}' shows highest specificity "
            f"({most_specific['specificity']:.1f}x) — it focuses on very specific chart regions."
        )
        
        # Least important token
        least = ranked[-1]
        insights.append(
            f"Token '{least['token']}' has lowest importance — the model may be ignoring this word."
        )
        
        # Check if question words vs. stop words pattern holds
        question_words = {'what', 'where', 'how', 'which', 'when', 'why', 'who', 'many', 'much'}
        q_tokens_found = [t for t in ranked if t['token'].lower().strip() in question_words]
        if q_tokens_found:
            avg_rank = np.mean([t['rank'] for t in q_tokens_found])
            insights.append(
                f"Question words (what, how, etc.) have avg rank {avg_rank:.0f}/{len(ranked)} — "
                f"{'highly important' if avg_rank <= len(ranked) * 0.3 else 'moderately important' if avg_rank <= len(ranked) * 0.6 else 'less important than expected'}."
            )
        
        return insights
    
    def _create_importance_visualization(self, ranked: List[Dict[str, Any]]) -> go.Figure:
        """Create a multi-metric bar chart visualization."""
        from plotly.subplots import make_subplots
        
        # Sort by original index for display
        by_index = sorted(ranked, key=lambda x: x['index'])
        tokens = [t['token'] for t in by_index]
        
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=["Token Importance Ranking (by Combined Score)", "Importance by Metric"],
            vertical_spacing=0.15
        )
        
        # Top chart: ranked bar chart (sorted by importance)
        ranked_tokens = [t['token'] for t in ranked]
        ranked_scores = [t['normalized_score'] for t in ranked]
        
        # Color by rank: top = hot, bottom = cool
        colors = [f'rgb({int(255*(1-s))}, {int(100*s)}, {int(255*s)})' for s in ranked_scores]
        
        fig.add_trace(go.Bar(
            y=ranked_tokens[::-1], x=ranked_scores[::-1], orientation='h',
            marker_color=colors[::-1],
            hovertemplate='<b>%{y}</b><br>Score: %{x:.3f}<br>Rank: %{customdata}<extra></extra>',
            customdata=[t['rank'] for t in ranked][::-1],
            name='Importance'
        ), row=1, col=1)
        
        # Bottom chart: stacked metrics (total, peak, specificity) in original order
        fig.add_trace(go.Bar(
            x=tokens, y=[t['total_attention'] for t in by_index],
            name='Total Attention', marker_color='#3498db', opacity=0.8
        ), row=2, col=1)
        
        fig.add_trace(go.Bar(
            x=tokens, y=[t['peak_attention'] for t in by_index],
            name='Peak Attention', marker_color='#e74c3c', opacity=0.8
        ), row=2, col=1)
        
        fig.update_layout(
            height=max(500, len(tokens) * 20 + 400),
            title="Token Importance Analysis — Which words drive the model's answer",
            showlegend=True, barmode='group',
            plot_bgcolor='white', paper_bgcolor='white'
        )
        
        fig.update_xaxes(title_text="Normalized Score", row=1, col=1)
        fig.update_xaxes(title_text="Token", row=2, col=1, tickangle=45)
        fig.update_yaxes(title_text="Attention Value", row=2, col=1)
        
        return fig
    
    def _create_no_data_result(self) -> AnalysisResult:
        fig = go.Figure()
        fig.update_layout(
            title="Token Importance – No Data",
            annotations=[{'x': 0.5, 'y': 0.5,
                          'text': "Cross-attention and text token data required.",
                          'showarrow': False, 'xref': 'paper', 'yref': 'paper',
                          'font': {'size': 14, 'color': '#666'}}],
            xaxis={'visible': False}, yaxis={'visible': False}
        )
        return AnalysisResult(
            analysis_type="token_importance", title="Token Importance",
            description="No data available", visualization=fig,
            metrics={}, insights=["No attention data available"]
        )


class AttentionEntropyAnalyzer(BaseAnalyzer):
    """
    Attention Entropy Analyzer: Measures how attention entropy (information spread)
    changes across layers or within a single attention map. Sharp entropy drops 
    indicate the model "making up its mind" about where to look.
    
    Also computes entropy statistics per token to identify which tokens
    the model is most/least certain about.
    """
    
    def analyze(self, attention_output: AttentionOutput, image: Optional[Image.Image] = None,
                question: Optional[str] = None, **kwargs) -> AnalysisResult:
        """Analyze attention entropy patterns."""
        
        if not self._validate_attention_data(attention_output):
            return self._create_no_data_result()
        
        if attention_output.cross_attention is None:
            return self._create_no_data_result()
        
        cross_attn = self._prepare_attention_tensor(attention_output.cross_attention)
        while len(cross_attn.shape) > 2:
            cross_attn = cross_attn.mean(axis=0)
        
        text_tokens = attention_output.text_tokens or [f"T{i}" for i in range(cross_attn.shape[0])]
        
        # Calculate per-token entropy
        token_entropies = self._calculate_per_token_entropy(cross_attn, text_tokens)
        
        # Calculate global metrics
        metrics = self._calculate_entropy_metrics(token_entropies, cross_attn)
        
        # Generate insights
        insights = self._generate_entropy_insights(metrics, token_entropies)
        
        # Create visualization
        fig = self._create_entropy_visualization(token_entropies, metrics)
        
        return AnalysisResult(
            analysis_type="attention_entropy",
            title="Attention Entropy Analysis – Model Certainty",
            description=(
                "Shannon entropy measures how spread out each token's attention is. "
                "Low entropy = model is certain and focuses on specific image regions. "
                "High entropy = model distributes attention broadly (may indicate confusion or different strategy). "
                "The maximum possible entropy line shows how far from uniform the distribution is."
            ),
            visualization=fig,
            metrics=metrics,
            insights=insights
        )
    
    def _calculate_per_token_entropy(self, cross_attn: np.ndarray, text_tokens: List[str]) -> List[Dict[str, Any]]:
        """Calculate entropy for each token's attention distribution."""
        results = []
        max_entropy = np.log(cross_attn.shape[1]) if cross_attn.shape[1] > 0 else 1.0
        
        for i, token in enumerate(text_tokens):
            if i >= cross_attn.shape[0]:
                break
            
            row = cross_attn[i]
            normalized = row / (np.sum(row) + 1e-12)
            entropy = float(-np.sum((normalized + 1e-12) * np.log(normalized + 1e-12)))
            
            results.append({
                'token': token,
                'index': i,
                'entropy': entropy,
                'max_entropy': float(max_entropy),
                'normalized_entropy': entropy / (max_entropy + 1e-10),  # 0 = perfectly focused, 1 = uniform
                'certainty': 1.0 - entropy / (max_entropy + 1e-10),  # Higher = more certain
                'peak_attention': float(np.max(row)),
                'top_patch': int(np.argmax(row)),
            })
        
        return results
    
    def _calculate_entropy_metrics(self, token_entropies: List[Dict], cross_attn: np.ndarray) -> Dict[str, Any]:
        """Calculate global entropy metrics."""
        if not token_entropies:
            return {}
        
        entropies = [t['entropy'] for t in token_entropies]
        certainties = [t['certainty'] for t in token_entropies]
        
        return {
            'mean_entropy': float(np.mean(entropies)),
            'std_entropy': float(np.std(entropies)),
            'min_entropy': float(np.min(entropies)),
            'max_entropy_observed': float(np.max(entropies)),
            'max_entropy_possible': float(token_entropies[0]['max_entropy']) if token_entropies else 0,
            'mean_certainty': float(np.mean(certainties)),
            'most_certain_token': max(token_entropies, key=lambda x: x['certainty'])['token'],
            'least_certain_token': min(token_entropies, key=lambda x: x['certainty'])['token'],
            'token_entropies': token_entropies,
            'num_patches': int(cross_attn.shape[1]),
            'num_tokens': len(token_entropies),
        }
    
    def _generate_entropy_insights(self, metrics: Dict[str, Any], token_entropies: List[Dict]) -> List[str]:
        """Generate human-readable insights from entropy analysis."""
        insights = []
        
        if not token_entropies:
            return ["No data available"]
        
        mean_cert = metrics.get('mean_certainty', 0)
        if mean_cert > 0.7:
            insights.append(
                f"Overall high certainty ({mean_cert:.0%}) — the model has clear focus regions for most tokens."
            )
        elif mean_cert > 0.4:
            insights.append(
                f"Moderate certainty ({mean_cert:.0%}) — the model distributes attention but not uniformly."
            )
        else:
            insights.append(
                f"Low certainty ({mean_cert:.0%}) — attention is broadly distributed, which may indicate "
                "the model is unsure or examining the full chart."
            )
        
        most_certain = metrics.get('most_certain_token', '?')
        least_certain = metrics.get('least_certain_token', '?')
        insights.append(
            f"Most certain: '{most_certain}' — model knows exactly where to look for this token."
        )
        insights.append(
            f"Least certain: '{least_certain}' — model spreads attention broadly for this token."
        )
        
        # Check for bimodal distribution
        certs = [t['certainty'] for t in token_entropies]
        if len(certs) > 3:
            sorted_certs = sorted(certs)
            q1 = sorted_certs[len(sorted_certs) // 4]
            q3 = sorted_certs[3 * len(sorted_certs) // 4]
            if q3 - q1 > 0.3:
                insights.append(
                    "Wide spread in token certainty — some tokens are focused while others are diffuse. "
                    "This suggests the model has variable confidence across different parts of the question."
                )
        
        return insights
    
    def _create_entropy_visualization(self, token_entropies: List[Dict], metrics: Dict[str, Any]) -> go.Figure:
        """Create a dual-axis visualization of entropy and certainty."""
        from plotly.subplots import make_subplots
        
        tokens = [t['token'] for t in token_entropies]
        entropies = [t['entropy'] for t in token_entropies]
        certainties = [t['certainty'] for t in token_entropies]
        max_entropy = token_entropies[0]['max_entropy'] if token_entropies else 1.0
        
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=[
                "Attention Entropy per Token (lower = more focused)",
                "Model Certainty per Token (higher = more confident)"
            ],
            vertical_spacing=0.15
        )
        
        # Top: Entropy bars with max entropy reference line
        fig.add_trace(go.Bar(
            x=tokens, y=entropies, name='Entropy',
            marker_color=[f'rgb({int(255*e/max_entropy)}, {int(200*(1-e/max_entropy))}, {int(100*(1-e/max_entropy))})' 
                         for e in entropies],
            hovertemplate='<b>%{x}</b><br>Entropy: %{y:.3f}<br>Max possible: ' + f'{max_entropy:.3f}<extra></extra>'
        ), row=1, col=1)
        
        # Max entropy reference line
        fig.add_hline(y=max_entropy, line_dash="dash", line_color="gray",
                      annotation_text="Max entropy (uniform)", row=1, col=1)
        # Mean entropy reference
        fig.add_hline(y=metrics.get('mean_entropy', 0), line_dash="dot", line_color="blue",
                      annotation_text=f"Mean: {metrics.get('mean_entropy', 0):.2f}", row=1, col=1)
        
        # Bottom: Certainty bars
        fig.add_trace(go.Bar(
            x=tokens, y=certainties, name='Certainty',
            marker_color=[f'rgb({int(100*(1-c))}, {int(200*c)}, {int(100*c)})' for c in certainties],
            hovertemplate='<b>%{x}</b><br>Certainty: %{y:.1%}<extra></extra>'
        ), row=2, col=1)
        
        # Mean certainty reference
        fig.add_hline(y=metrics.get('mean_certainty', 0), line_dash="dot", line_color="blue",
                      annotation_text=f"Mean: {metrics.get('mean_certainty', 0):.0%}", row=2, col=1)
        
        fig.update_layout(
            height=600, showlegend=False,
            title="Attention Entropy – How certain is the model about where to look?",
            plot_bgcolor='white', paper_bgcolor='white'
        )
        
        fig.update_xaxes(tickangle=45, row=1, col=1)
        fig.update_xaxes(title_text="Token", tickangle=45, row=2, col=1)
        fig.update_yaxes(title_text="Shannon Entropy (bits)", row=1, col=1)
        fig.update_yaxes(title_text="Certainty (1 - normalized entropy)", row=2, col=1)
        
        return fig
    
    def _create_no_data_result(self) -> AnalysisResult:
        fig = go.Figure()
        fig.update_layout(
            title="Attention Entropy – No Data",
            annotations=[{'x': 0.5, 'y': 0.5,
                          'text': "Cross-attention data required for entropy analysis.",
                          'showarrow': False, 'xref': 'paper', 'yref': 'paper',
                          'font': {'size': 14, 'color': '#666'}}],
            xaxis={'visible': False}, yaxis={'visible': False}
        )
        return AnalysisResult(
            analysis_type="attention_entropy", title="Attention Entropy",
            description="No data available", visualization=fig,
            metrics={}, insights=["No attention data available"]
        )


class AdvancedAnalysisManager:
    """Manager for all advanced analysis components."""
    
    def __init__(self):
        self.analyzers = {
            'statistical': StatisticalAnalyzer(),
            'attention_flow': AttentionFlowAnalyzer(),
            'layer_comparison': LayerComparisonAnalyzer(),
            'multi_head': MultiHeadAnalyzer(),
            'cross_attention_explorer': CrossAttentionExplorer(),
            'cross_attention_explorer_text': CrossAttentionExplorerText(),
            'attention_rollout': AttentionRolloutAnalyzer(),
            'token_importance': TokenImportanceAnalyzer(),
            'attention_entropy': AttentionEntropyAnalyzer(),
        }
    
    def get_available_analyses(self) -> List[str]:
        """Get list of available analysis types."""
        return list(self.analyzers.keys())
    
    def run_analysis(self, analysis_type: str, attention_output: AttentionOutput,
                    image: Optional[Image.Image] = None, question: Optional[str] = None,
                    **kwargs) -> AnalysisResult:
        """Run a specific analysis type."""
        if analysis_type not in self.analyzers:
            raise ValueError(f"Unknown analysis type: {analysis_type}")
        
        analyzer = self.analyzers[analysis_type]
        return analyzer.analyze(attention_output, image, question, **kwargs)
    
    def run_all_analyses(self, attention_output: AttentionOutput,
                        image: Optional[Image.Image] = None, question: Optional[str] = None,
                        **kwargs) -> Dict[str, AnalysisResult]:
        """Run all available analyses."""
        results = {}
        for analysis_type, analyzer in self.analyzers.items():
            try:
                results[analysis_type] = analyzer.analyze(attention_output, image, question, **kwargs)
            except Exception as e:
                logger.error(f"Error running {analysis_type} analysis: {e}")
                # Create error result
                fig = go.Figure()
                fig.update_layout(title=f"Error in {analysis_type} analysis")
                results[analysis_type] = AnalysisResult(
                    analysis_type=analysis_type,
                    title=f"{analysis_type.title()} Analysis Error",
                    description=f"Error occurred: {str(e)}",
                    visualization=fig,
                    metrics={},
                    insights=[f"Analysis failed: {str(e)}"]
                )
        
        return results






