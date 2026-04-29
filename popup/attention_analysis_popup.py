"""
Attention Analysis Popup Component - Comprehensive attention visualization and analysis.
Provides multiple analysis modes for understanding model attention patterns.
"""
import dash_bootstrap_components as dbc
from dash import html, dcc, Input, Output, State, callback, callback_context, ALL
import plotly.graph_objects as go
import plotly.express as px
from typing import Optional, Dict, Any
import base64
import io
from PIL import Image
import torch
import numpy as np
import json

from components.attention_heatmap_overlay import AttentionHeatmapOverlay
from components.attention_statistics import AttentionStatistics
import logging

logger = logging.getLogger(__name__)


class MockAttentionOutput:
    """Mock AttentionOutput object for serialized attention data."""
    def __init__(self, data_dict):
        logger.info(f"🔍 MockAttentionOutput init with keys: {list(data_dict.keys())}")
        
        # Convert lists back to PyTorch tensors
        if 'cross_attention' in data_dict and data_dict['cross_attention'] is not None:
            logger.info(f"✅ Converting cross_attention from {type(data_dict['cross_attention'])}")
            self.cross_attention = torch.tensor(data_dict['cross_attention'])
            logger.info(f"✅ Cross-attention tensor created: {self.cross_attention.shape}")
        else:
            logger.warning("❌ No cross_attention data in dict")
            self.cross_attention = None
            
        if 'text_self_attention' in data_dict and data_dict['text_self_attention'] is not None:
            self.text_self_attention = torch.tensor(data_dict['text_self_attention'])
        else:
            self.text_self_attention = None
            
        if 'image_self_attention' in data_dict and data_dict['image_self_attention'] is not None:
            self.image_self_attention = torch.tensor(data_dict['image_self_attention'])
        else:
            self.image_self_attention = None
        
        # Copy simple attributes
        self.text_tokens = data_dict.get('text_tokens')
        self.image_patch_coords = data_dict.get('image_patch_coords')
        self.predicted_answer = data_dict.get('predicted_answer')
        self.confidence_score = data_dict.get('confidence_score')
        self.layer_count = data_dict.get('layer_count')
        self.head_count = data_dict.get('head_count')
        self.image_size = data_dict.get('image_size')
        self.patch_size = data_dict.get('patch_size')


class AttentionAnalysisPopup:
    """Comprehensive attention analysis popup with multiple visualization modes."""
    
    def __init__(self, model_manager=None):
        """Initialize the attention analysis popup component."""
        self.modal_id = "attention-analysis-modal"
        self.heatmap_overlay = AttentionHeatmapOverlay()
        self.statistics = AttentionStatistics()
        self.model_manager = model_manager
    
    def _prepare_attention_data(self, attention_data):
        """Convert serialized attention data to AttentionOutput-like object."""
        logger.info(f"🔍 _prepare_attention_data called with: {type(attention_data)}")
        
        if attention_data is None:
            logger.warning("❌ attention_data is None")
            return None
        
        # If it's already an object with attributes, return as is
        if hasattr(attention_data, 'cross_attention'):
            logger.info(f"✅ AttentionOutput object detected, cross_attention: {attention_data.cross_attention is not None}")
            return attention_data
        
        # If it's a dictionary, convert to mock object
        if isinstance(attention_data, dict):
            logger.info(f"🔍 Dict detected with keys: {list(attention_data.keys())}")
            if 'cross_attention' in attention_data:
                if attention_data['cross_attention'] is not None:
                    logger.info(f"✅ Cross-attention found in dict: {len(attention_data['cross_attention']) if isinstance(attention_data['cross_attention'], list) else 'tensor'}")
                else:
                    logger.warning("❌ Cross-attention in dict is None")
            else:
                logger.warning("❌ No cross_attention key in dict")
            return MockAttentionOutput(attention_data)
        
        logger.warning(f"❌ Unrecognized attention_data type: {type(attention_data)}")
        return None
    
    def create_popup_modal(self):
        """Create the main attention analysis modal."""
        return dbc.Modal([
            dbc.ModalHeader([
                html.H4([
                    html.I(className="fas fa-brain me-2"),
                    "Attention Analysis"
                ], className="mb-0")
            ], close_button=True),
            dbc.ModalBody([
                self._create_analysis_selector(),
                html.Hr(),
                html.Div(id="attention-analysis-content"),
                html.Hr(),
                dbc.Row([
                    dbc.Col([
                        html.Div(id="attention-summary-stats")
                    ], width=6),
                    dbc.Col([
                        html.Div(id="attention-detailed-analysis")
                    ], width=6)
                ])
            ], style={"maxHeight": "80vh", "overflowY": "auto"}),
            dbc.ModalFooter([
                dbc.Button([
                    html.I(className="fas fa-download me-2"),
                    "Export Analysis"
                ], id="export-attention-analysis", color="primary", outline=True),
                dbc.Button([
                    html.I(className="fas fa-times me-2"),
                    "Close"
                ], id="close-attention-popup-footer", color="secondary")
            ])
        ], id=self.modal_id, size="xl", is_open=False, className="attention-modal")
    
    def create_settings_tooltip(self):
        """Create settings tooltip for attention analysis controls."""
        return dbc.Tooltip([
            html.P("Analysis Settings:", className="fw-bold mb-2"),
            html.Ul([
                html.Li("Opacity: Controls heatmap transparency"),
                html.Li("Blur: Smooths attention boundaries"), 
                html.Li("Colors: Changes visualization palette"),
                html.Li("Scale: Adjusts analysis granularity")
            ], className="mb-0")
        ], target="attention-settings-icon", placement="top")
    
    def _create_analysis_selector(self):
        """Create the analysis type selector with mode cards."""
        return html.Div([
            html.H5("Choose Analysis Type", className="mb-3"),
            
            # Basic Analysis Row
            html.H6("Basic Analysis", className="text-muted mb-2"),
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H6([
                                html.I(className="fas fa-fire text-danger me-2"),
                                "Focus Heatmap"
                            ], className="card-title"),
                            html.P("Shows exactly where the model focused most while processing your question.", 
                                   className="card-text"),
                            dbc.Button("Analyze", id={"type": "analysis-btn", "mode": "focus_heatmap"}, 
                                     color="primary", size="sm", className="w-100")
                        ])
                    ], className="h-100 analysis-card")
                ], width=3),
                
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H6([
                                html.I(className="fas fa-bullseye text-warning me-2"),
                                "Intensity Map"
                            ], className="card-title"),
                            html.P("Highlights top attention regions with detailed annotations and scores.", 
                                   className="card-text"),
                            dbc.Button("Analyze", id={"type": "analysis-btn", "mode": "intensity_map"}, 
                                     color="warning", size="sm", className="w-100")
                        ])
                    ], className="h-100 analysis-card")
                ], width=3),
                
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H6([
                                html.I(className="fas fa-eye text-info me-2"),
                                "Token Importance"
                            ], className="card-title"),
                            html.P("Analyze the importance of different words in your question.", 
                                   className="card-text"),
                            dbc.Button("Analyze", id={"type": "analysis-btn", "mode": "token_importance"}, 
                                     color="info", size="sm", className="w-100")
                        ])
                    ], className="h-100 analysis-card")
                ], width=3),
                
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H6([
                                html.I(className="fas fa-chart-line text-success me-2"),
                                "Quick Stats"
                            ], className="card-title"),
                            html.P("Quick statistical overview of attention patterns.", 
                                   className="card-text"),
                            dbc.Button("Analyze", id={"type": "analysis-btn", "mode": "quick_stats"}, 
                                     color="success", size="sm", className="w-100")
                        ])
                    ], className="h-100 analysis-card")
                ], width=3)
            ], className="mb-4"),
            
            # Advanced Analysis Row
            html.Hr(),
            html.H6("Advanced Analysis", className="text-muted mb-2"),
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H6([
                                html.I(className="fas fa-chart-bar text-primary me-2"),
                                "Statistical Analysis"
                            ], className="card-title"),
                            html.P("Comprehensive statistical metrics including entropy, distribution, and concentration.", 
                                   className="card-text"),
                            dbc.Button("Analyze", id={"type": "analysis-btn", "mode": "statistical"}, 
                                     color="primary", size="sm", className="w-100")
                        ])
                    ], className="h-100 analysis-card")
                ], width=3),
                
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H6([
                                html.I(className="fas fa-stream text-info me-2"),
                                "Attention Flow"
                            ], className="card-title"),
                            html.P("Analysis of how attention flows between text tokens and image regions.", 
                                   className="card-text"),
                            dbc.Button("Analyze", id={"type": "analysis-btn", "mode": "attention_flow"}, 
                                     color="info", size="sm", className="w-100")
                        ])
                    ], className="h-100 analysis-card")
                ], width=3),
                
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H6([
                                html.I(className="fas fa-layer-group text-success me-2"),
                                "Layer Comparison"
                            ], className="card-title"),
                            html.P("Compare attention patterns across different model layers.", 
                                   className="card-text"),
                            dbc.Button("Analyze", id={"type": "analysis-btn", "mode": "layer_comparison"}, 
                                     color="success", size="sm", className="w-100")
                        ])
                    ], className="h-100 analysis-card")
                ], width=3),
                
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H6([
                                html.I(className="fas fa-sitemap text-warning me-2"),
                                "Multi-Head Analysis"
                            ], className="card-title"),
                            html.P("Analyze attention patterns across different attention heads.", 
                                   className="card-text"),
                            dbc.Button("Analyze", id={"type": "analysis-btn", "mode": "multi_head"}, 
                                     color="warning", size="sm", className="w-100")
                        ])
                    ], className="h-100 analysis-card")
                ], width=3)
            ], className="mb-3"),
            
            # Second row of advanced analysis
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H6([
                                html.I(className="fas fa-crosshairs text-danger me-2"),
                                "Cross-Attention Explorer"
                            ], className="card-title"),
                            html.P("Select tokens from your question to see which image patches they attend to. Interactive & dynamic!", 
                                   className="card-text"),
                            dbc.Button("Explore", id={"type": "analysis-btn", "mode": "cross_attention_explorer"}, 
                                     color="danger", size="sm", className="w-100")
                        ])
                    ], className="h-100 analysis-card")
                ], width=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H6([
                                html.I(className="fas fa-project-diagram text-dark me-2"),
                                "Attention Rollout"
                            ], className="card-title"),
                            html.P("Traces true information flow through all layers. More faithful than raw attention.", 
                                   className="card-text"),
                            dbc.Button("Analyze", id={"type": "analysis-btn", "mode": "attention_rollout"}, 
                                     color="dark", size="sm", className="w-100")
                        ])
                    ], className="h-100 analysis-card")
                ], width=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H6([
                                html.I(className="fas fa-sort-amount-down text-danger me-2"),
                                "Token Importance Ranking"
                            ], className="card-title"),
                            html.P("Ranks which words in your question matter most for the model's answer.", 
                                   className="card-text"),
                            dbc.Button("Rank", id={"type": "analysis-btn", "mode": "token_importance_ranking"}, 
                                     color="danger", size="sm", className="w-100")
                        ])
                    ], className="h-100 analysis-card")
                ], width=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H6([
                                html.I(className="fas fa-wave-square text-info me-2"),
                                "Attention Entropy"
                            ], className="card-title"),
                            html.P("Measures model certainty — how confident it is about where to look for each token.", 
                                   className="card-text"),
                            dbc.Button("Analyze", id={"type": "analysis-btn", "mode": "attention_entropy"}, 
                                     color="info", size="sm", className="w-100")
                        ])
                    ], className="h-100 analysis-card")
                ], width=3),
            ], className="mb-4"),

            # UniChart-Only Analysis Row
            html.Hr(),
            html.H6("Model-Specific Analysis", className="text-muted mb-2"),
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H6([
                                html.I(className="fas fa-route text-success me-2"),
                                "Reasoning Chain",
                                dbc.Badge("UniChart Only", color="success", className="ms-2", pill=True,
                                         style={"fontSize": "0.65rem", "verticalAlign": "middle"})
                            ], className="card-title"),
                            html.P("Shows how UniChart reasons: chart image → extracted data table → answer. "
                                   "Reveals the intermediate table the model constructs internally.",
                                   className="card-text"),
                            dbc.Button("Analyze", id={"type": "analysis-btn", "mode": "reasoning_chain"},
                                     color="success", size="sm", className="w-100")
                        ])
                    ], className="h-100 analysis-card")
                ], width=4),
            ], className="mb-4"),
            
            # Analysis settings
            dbc.Row([
                dbc.Col([
                    html.Label("Heatmap Opacity:", className="fw-bold"),
                    dcc.Slider(id="attention-opacity-slider", min=0.1, max=1.0, step=0.1, 
                             value=0.7, marks={i/10: str(i/10) for i in range(1, 11)})
                ], width=3),
                dbc.Col([
                    html.Label("Blur Radius:", className="fw-bold"),
                    dcc.Slider(id="attention-blur-slider", min=0, max=5, step=0.5, 
                             value=1.0, marks={i/2: str(i/2) for i in range(0, 11)})
                ], width=3),
                dbc.Col([
                    html.Label("Color Scheme:", className="fw-bold"),
                    dcc.Dropdown(id="attention-colorscheme-dropdown", 
                               options=[
                                   {"label": "Hot", "value": "hot"},
                                   {"label": "Viridis", "value": "viridis"},
                                   {"label": "Plasma", "value": "plasma"},
                                   {"label": "Turbo", "value": "turbo"}
                               ], value="hot")
                ], width=3),
                dbc.Col([
                    html.Label("Top Regions (Intensity Map):", className="fw-bold"),
                    dbc.Input(id="attention-top-regions-input", type="number",
                             min=1, max=30, step=1, value=10,
                             style={"maxWidth": "80px"})
                ], width=3)
            ])
        ])
    
    def register_callbacks(self, app):
        """Register all callbacks for the attention analysis popup."""
        
        # Toggle modal
        @app.callback(
            Output(self.modal_id, "is_open"),
            [Input("open-attention-analysis", "n_clicks"),
             Input("close-attention-popup-footer", "n_clicks")],
            [State(self.modal_id, "is_open")]
        )
        def toggle_attention_modal(open_clicks, close_footer_clicks, is_open):
            """Toggle the attention analysis modal."""
            if open_clicks or close_footer_clicks:
                return not is_open
            return is_open
        
        # Analysis content update
        @app.callback(
            [Output("attention-analysis-content", "children"),
             Output("attention-summary-stats", "children"),
             Output("attention-detailed-analysis", "children"),
             Output("attention-export-status", "children")],
            [Input({"type": "analysis-btn", "mode": ALL}, "n_clicks")],
            [State("current-attention-data", "data"),
             State("current-image-data", "data"),
             State("question-input", "value"),
             State("attention-opacity-slider", "value"),
             State("attention-blur-slider", "value"),
             State("attention-colorscheme-dropdown", "value"),
             State("attention-top-regions-input", "value"),
             State("model-dropdown", "value")]
        )
        def update_attention_analysis(n_clicks_list, attention_data, image_data, question,
                                    opacity, blur_radius, colorscheme, top_regions, model_id):
            """Update attention analysis content based on selected mode."""
            
            # Determine which button was clicked
            ctx = callback_context
            if not ctx or not any(n_clicks_list):
                return "", "", "", ""
            
            # Get the analysis type from triggered button
            triggered_id = ctx.triggered[0]["prop_id"]
            if not triggered_id or triggered_id == ".":
                return "", "", "", ""
            
            # Parse the button mode
            try:
                button_data = json.loads(triggered_id.split('.')[0])
                analysis_type = button_data.get("mode", "focus_heatmap")
            except (json.JSONDecodeError, KeyError, IndexError):
                analysis_type = "focus_heatmap"
            
            # Check if we have attention data
            if not attention_data:
                return [
                    dbc.Alert("No attention data available. Please run a model prediction first.", 
                             color="warning"),
                    "", "", ""
                ]
            
            # Check if attention data has any useful information
            logger.info(f"🔍 Attention data type: {type(attention_data)}")
            if isinstance(attention_data, dict):
                logger.info(f"🔍 Attention data keys: {list(attention_data.keys())}")
                if 'cross_attention' in attention_data:
                    if attention_data['cross_attention'] is not None:
                        logger.info(f"✅ Cross-attention available in attention_data")
                    else:
                        logger.warning("❌ Cross-attention is None in attention_data")
            
            try:
                # Create analysis content based on type
                if analysis_type == "focus_heatmap":
                    content = self._create_focus_heatmap_content(
                        attention_data, image_data, question, opacity, blur_radius, colorscheme
                    )
                elif analysis_type == "intensity_map":
                    content = self._create_intensity_map_content(
                        attention_data, image_data, question, top_regions=top_regions
                    )
                elif analysis_type == "token_importance":
                    content = self._create_token_importance_content(
                        attention_data, image_data, question
                    )
                elif analysis_type == "quick_stats":
                    content = self._create_quick_stats_content(attention_data, question)
                elif analysis_type == "statistical":
                    content = self._create_advanced_statistical_content(
                        attention_data, image_data, question
                    )
                elif analysis_type == "attention_flow":
                    content = self._create_attention_flow_content(
                        attention_data, image_data, question
                    )
                elif analysis_type == "layer_comparison":
                    content = self._create_layer_comparison_content(
                        attention_data, image_data, question
                    )
                elif analysis_type == "multi_head":
                    content = self._create_multi_head_content(
                        attention_data, image_data, question
                    )
                elif analysis_type == "cross_attention_explorer":
                    content = self._create_cross_attention_explorer_content(
                        attention_data, image_data, question
                    )

                elif analysis_type == "attention_rollout":
                    content = self._create_generic_advanced_content(
                        attention_data, image_data, question,
                        analysis_key="attention_rollout",
                        icon="fas fa-project-diagram",
                        title="Attention Rollout – True Information Flow"
                    )
                elif analysis_type == "token_importance_ranking":
                    content = self._create_generic_advanced_content(
                        attention_data, image_data, question,
                        analysis_key="token_importance",
                        icon="fas fa-sort-amount-down",
                        title="Token Importance Ranking"
                    )
                elif analysis_type == "attention_entropy":
                    content = self._create_generic_advanced_content(
                        attention_data, image_data, question,
                        analysis_key="attention_entropy",
                        icon="fas fa-wave-square",
                        title="Attention Entropy – Model Certainty"
                    )
                elif analysis_type == "reasoning_chain":
                    # UniChart-only feature
                    if model_id and model_id in ("unichart", "unichart-chartqa"):
                        content = self._create_reasoning_chain_content(
                            attention_data, image_data, question, model_id
                        )
                    else:
                        content = dbc.Alert([
                            html.Div([
                                html.I(className="fas fa-info-circle fa-2x me-3 text-info"),
                                html.Div([
                                    html.H5("UniChart Only Feature", className="alert-heading mb-2"),
                                    html.P([
                                        "The Reasoning Chain analysis is only available for ",
                                        html.Strong("UniChart"), " and ", html.Strong("UniChart ChartQA"),
                                        " models. These models support chart-to-table extraction, "
                                        "which enables visualizing the reasoning path from visual elements "
                                        "to table cells to the final answer."
                                    ], className="mb-2"),
                                    html.P([
                                        "Please select a UniChart model from the dropdown to use this feature."
                                    ], className="mb-0 fw-bold")
                                ])
                            ], className="d-flex align-items-start")
                        ], color="info")
                else:
                    content = dbc.Alert("Analysis type not implemented yet.", color="info")
                
                # Generate summary stats and detailed analysis
                summary_stats = self._create_summary_statistics(attention_data)
                detailed_analysis = self._create_detailed_analysis(attention_data, analysis_type)
                
                return content, summary_stats, detailed_analysis, ""
                
            except Exception as e:
                logger.error(f"Error in attention analysis: {e}")
                return (
                    dbc.Alert(f"Error creating analysis: {str(e)}", color="danger"),
                    "", "", ""
                )
        
        # Export functionality
        @app.callback(
            Output("attention-export-status", "children", allow_duplicate=True),
            Input("export-attention-analysis", "n_clicks"),
            [State("current-attention-data", "data"),
             State("attention-analysis-content", "children")],
            prevent_initial_call=True
        )
        def export_attention_analysis(n_clicks, attention_data, analysis_content):
            """Export attention analysis results with comprehensive data."""
            if n_clicks and attention_data:
                try:
                    # Import export utilities
                    from utils.analysis_export import analysis_exporter
                    
                    # Prepare export data
                    export_data = {
                        'analysis_type': 'attention_analysis',
                        'title': 'Attention Analysis Results',
                        'description': 'Comprehensive attention analysis from ChartViz',
                        'metrics': attention_data,
                        'insights': ['Attention analysis completed successfully'],
                        'timestamp': attention_data.get('timestamp') if isinstance(attention_data, dict) else None
                    }
                    
                    # Export as JSON (default)
                    export_result = analysis_exporter.export_analysis_results(
                        export_data, 
                        export_format='json'
                    )
                    
                    if export_result.get('success'):
                        return dbc.Alert([
                            html.I(className="fas fa-check-circle me-2"),
                            f"Analysis exported successfully as {export_result['filename']}"
                        ], color="success", duration=5000)
                    else:
                        return dbc.Alert([
                            html.I(className="fas fa-exclamation-triangle me-2"),
                            f"Export failed: {export_result.get('error', 'Unknown error')}"
                        ], color="danger", duration=5000)
                        
                except Exception as e:
                    logger.error(f"Export error: {e}")
                    return dbc.Alert([
                        html.I(className="fas fa-exclamation-triangle me-2"),
                        f"Export failed: {str(e)}"
                    ], color="danger", duration=5000)
            
            return ""
        
        # Token importance interactive callback (clientside for instant response)
        app.clientside_callback(
            """
            function(n_clicks_list, store_data) {
                if (!store_data || !store_data.heatmaps) {
                    return [window.dash_clientside.no_update, window.dash_clientside.no_update];
                }
                
                // Find which button was clicked
                var ctx = window.dash_clientside.callback_context;
                if (!ctx || !ctx.triggered || ctx.triggered.length === 0) {
                    return [window.dash_clientside.no_update, window.dash_clientside.no_update];
                }
                
                var triggered = ctx.triggered[0];
                if (!triggered || triggered.value === 0) {
                    return [window.dash_clientside.no_update, window.dash_clientside.no_update];
                }
                
                // Parse the button index from the triggered prop_id
                var prop_id = triggered.prop_id;
                var idx = -1;
                try {
                    var parsed = JSON.parse(prop_id.split('.')[0]);
                    idx = parsed.index;
                } catch(e) {
                    return [window.dash_clientside.no_update, window.dash_clientside.no_update];
                }
                
                var idx_str = String(idx);
                var heatmap_b64 = store_data.heatmaps[idx_str];
                
                if (heatmap_b64) {
                    var img_src = "data:image/png;base64," + heatmap_b64;
                    var token_name = (store_data.tokens && store_data.tokens[idx]) ? store_data.tokens[idx] : "token " + idx;
                    var score = (store_data.scores && store_data.scores[idx] !== undefined) ? store_data.scores[idx].toFixed(4) : "N/A";
                    var info_text = "Showing attention map for: " + token_name + " (importance: " + score + ")";
                    return [img_src, info_text];
                }
                
                // Fallback to original image
                if (store_data.original) {
                    return ["data:image/png;base64," + store_data.original, "Click a token above to see its attention map on the image."];
                }
                
                return [window.dash_clientside.no_update, window.dash_clientside.no_update];
            }
            """,
            [Output("token-importance-heatmap-img", "src"),
             Output("token-importance-selected-info", "children")],
            [Input({"type": "token-importance-btn", "index": ALL}, "n_clicks")],
            [State("token-importance-heatmap-store", "data")],
            prevent_initial_call=True
        )
    
    def _create_focus_heatmap_content(self, attention_data, image_data, question, 
                                    opacity, blur_radius, colorscheme):
        """Create focus heatmap visualization content with real attention data."""
        try:
            if not attention_data:
                return self._create_no_data_message("focus heatmap")
            
            # Convert attention data to proper format
            attention_output = self._prepare_attention_data(attention_data)
            if not attention_output:
                return self._create_no_data_message("focus heatmap (invalid data)")
            
            # Process image data if available
            if image_data and 'contents' in image_data:
                # Remove data:image/jpeg;base64, prefix if present
                image_content = image_data['contents']
                if ',' in image_content:
                    image_content = image_content.split(',')[1]
                
                # Decode base64 image
                image_bytes = base64.b64decode(image_content)
                image = Image.open(io.BytesIO(image_bytes))
                
                # Create actual heatmap using attention analysis components
                fig = self.heatmap_overlay.create_focus_heatmap(
                    attention_output=attention_output,
                    image=image,
                    question=question,
                    opacity=opacity,
                    blur_radius=blur_radius
                )
                fig.update_layout(height=500)
                
                return html.Div([
                    html.H5("Model Focus Heatmap", className="mb-3"),
                    html.P("This visualization shows exactly where the model focused most while "
                          "processing your question. Brighter areas indicate higher attention.", 
                          className="text-muted mb-4"),
                    
                    dcc.Graph(
                        figure=fig,
                        config={"displayModeBar": True, "toImageButtonOptions": {"format": "png"}}
                    ),
                    
                    # Settings info
                    dbc.Row([
                        dbc.Col([
                            dbc.Card([
                                dbc.CardBody([
                                    html.H6("Current Settings"),
                                    html.P([
                                        f"Opacity: {opacity:.1f} | ",
                                        f"Blur: {blur_radius:.1f} | ",
                                        f"Colors: {colorscheme}"
                                    ], className="mb-0 small")
                                ])
                            ])
                        ], width=12)
                    ], className="mt-3")
                ])
            else:
                return self._create_no_data_message("focus heatmap (no image data)")
                
        except Exception as e:
            logger.error(f"Error creating focus heatmap: {e}")
            # Check if it's a cross-attention error
            if "Cross-attention data required" in str(e):
                return dbc.Alert([
                    html.H5("Cross-Attention Not Available", className="alert-heading"),
                    html.P("The model's attention extraction did not produce cross-attention data, "
                          "which is required for focus heatmaps."),
                    html.Hr(),
                    html.P([
                        "This can happen when:",
                        html.Ul([
                            html.Li("The model architecture doesn't support cross-attention extraction"),
                            html.Li("The attention patterns are too sparse or diffuse to extract reliably"),
                            html.Li("The model uses flash attention or other optimized attention mechanisms")
                        ])
                    ], className="mb-0"),
                    html.Hr(),
                    html.P("Try other visualizations like 'Statistical Analysis' or 'Quick Stats' which use different attention data.",
                          className="mb-0 fw-bold")
                ], color="warning")
            else:
                return dbc.Alert(f"Error creating focus heatmap: {str(e)}", color="danger")
    
    def _create_statistics_content(self, attention_data, question):
        """Create statistics analysis content with real data."""
        try:
            if not attention_data:
                return self._create_no_data_message("statistics")
            
            # Convert attention data to proper format
            attention_output = self._prepare_attention_data(attention_data)
            if not attention_output:
                return self._create_no_data_message("statistics (invalid data)")
            
            # Create actual statistics using attention statistics component
            fig = self.statistics.create_attention_distribution_analysis(
                attention_output=attention_output,
                question=question
            )
            
            return html.Div([
                html.H5("Attention Statistics Analysis", className="mb-3"),
                html.P("Comprehensive statistical analysis of attention patterns including "
                      "distribution metrics, entropy, and concentration measures.", 
                      className="text-muted mb-4"),
                
                dcc.Graph(
                    figure=fig,
                    config={"displayModeBar": True, "toImageButtonOptions": {"format": "png"}}
                )
            ])
            
        except Exception as e:
            logger.error(f"Error creating statistics: {e}")
            return dbc.Alert(f"Error creating statistics analysis: {str(e)}", color="danger")
    
    def _create_intensity_map_content(self, attention_data, image_data, question, top_regions=10):
        """Create intensity mapping content with real data."""
        try:
            if not attention_data or not image_data:
                return self._create_no_data_message("intensity mapping")
            
            # Validate top_regions
            try:
                top_regions = max(1, min(30, int(top_regions or 10)))
            except (TypeError, ValueError):
                top_regions = 10
            
            # Convert attention data to proper format
            attention_output = self._prepare_attention_data(attention_data)
            if not attention_output:
                return self._create_no_data_message("intensity mapping (invalid data)")
            
            # Process image data
            if 'contents' in image_data:
                image_content = image_data['contents']
                if ',' in image_content:
                    image_content = image_content.split(',')[1]
                
                image_bytes = base64.b64decode(image_content)
                image = Image.open(io.BytesIO(image_bytes))
                
                # Create actual intensity map
                fig = self.heatmap_overlay.create_attention_intensity_map(
                    attention_output=attention_output,
                    image=image,
                    question=question,
                    show_top_regions=top_regions
                )
                
                return html.Div([
                    html.H5("Attention Intensity Mapping", className="mb-3"),
                    html.P("Highlights the top attention regions with detailed annotations. "
                          "Each colored box represents a high-attention area with intensity scores.", 
                          className="text-muted mb-4"),
                    
                    dcc.Graph(
                        figure=fig,
                        config={"displayModeBar": True, "toImageButtonOptions": {"format": "png"}}
                    )
                ])
            else:
                return self._create_no_data_message("intensity mapping (no image)")
                
        except Exception as e:
            logger.error(f"Error creating intensity map: {e}")
            return dbc.Alert(f"Error creating intensity map: {str(e)}", color="danger")
    
    def _create_multi_head_content(self, attention_data, image_data, question):
        """Create multi-head comparison content using the new analysis framework."""
        try:
            if not attention_data:
                return self._create_no_data_message("multi-head comparison")
            
            # Import the advanced analysis framework
            from components.advanced_analysis import AdvancedAnalysisManager
            analysis_manager = AdvancedAnalysisManager()
            
            # Convert attention data to proper format
            attention_output = self._prepare_attention_data(attention_data)
            if not attention_output:
                return self._create_no_data_message("multi-head comparison (invalid data)")
            
            # Process image if available
            image = None
            if image_data and 'contents' in image_data:
                image_content = image_data['contents']
                if ',' in image_content:
                    image_content = image_content.split(',')[1]
                
                image_bytes = base64.b64decode(image_content)
                image = Image.open(io.BytesIO(image_bytes))
            
            # Run multi-head analysis
            analysis_result = analysis_manager.run_analysis(
                analysis_type="multi_head",
                attention_output=attention_output,
                image=image,
                question=question
            )
            
            return html.Div([
                html.H5("Multi-Head Attention Analysis", className="mb-3"),
                html.P(analysis_result.description, className="text-muted mb-4"),
                
                dcc.Graph(
                    figure=analysis_result.visualization,
                    config={"displayModeBar": True, "toImageButtonOptions": {"format": "png"}}
                ),
                
                # Show key insights
                html.Hr(),
                html.H6("Head Specialization Insights", className="mb-2"),
                html.Ul([html.Li(insight) for insight in analysis_result.insights])
            ])
                
        except Exception as e:
            logger.error(f"Error creating multi-head comparison: {e}")
            return dbc.Alert(f"Error creating multi-head comparison: {str(e)}", color="danger")
    
    def _create_token_importance_content(self, attention_data, image_data, question):
        """Create interactive token importance analysis: click any token to see its attention heatmap."""
        try:
            if not attention_data:
                return self._create_no_data_message("token importance")
            
            # Convert attention data to proper format
            attention_output = self._prepare_attention_data(attention_data)
            if not attention_output:
                return self._create_no_data_message("token importance (invalid data)")
            
            # Calculate token importance
            if attention_output.cross_attention is None or not attention_output.text_tokens:
                return dbc.Alert("No token or attention data available for importance analysis", color="warning")
            
            cross_attn = attention_output.cross_attention
            if hasattr(cross_attn, 'detach'):
                cross_attn = cross_attn.detach().cpu().numpy()
            else:
                cross_attn = np.array(cross_attn)
            
            while len(cross_attn.shape) > 2:
                cross_attn = cross_attn.mean(axis=0)
            
            # cross_attn shape: (num_text_tokens, num_image_patches)
            token_importance = np.sum(cross_attn, axis=1)
            token_importance_norm = token_importance / (np.sum(token_importance) + 1e-10)
            
            tokens = attention_output.text_tokens[:len(token_importance_norm)]
            importance_scores = token_importance_norm[:len(tokens)].tolist()
            
            # --- Pre-compute ALL token heatmaps as base64 ---
            token_heatmaps = {}  # {token_idx: base64_string}
            image = None
            original_img_b64 = None
            
            if image_data and 'contents' in image_data:
                image_content = image_data['contents']
                if ',' in image_content:
                    image_content = image_content.split(',')[1]
                image_bytes = base64.b64decode(image_content)
                image = Image.open(io.BytesIO(image_bytes))
                
                # Store original image as base64 for the "no selection" state
                orig_thumb = image.copy()
                orig_thumb.thumbnail((600, 500))
                buf = io.BytesIO()
                orig_thumb.save(buf, format='PNG')
                original_img_b64 = base64.b64encode(buf.getvalue()).decode('utf-8')
            
            if image is not None:
                import cv2
                img_w, img_h = image.size
                
                # Get patch grid info
                patch_size = attention_output.patch_size
                if patch_size is None:
                    pw, ph = 14, 14
                elif isinstance(patch_size, (int, float)):
                    pw = ph = max(1, int(patch_size))
                elif isinstance(patch_size, (list, tuple)) and len(patch_size) >= 2:
                    pw, ph = max(1, int(patch_size[0])), max(1, int(patch_size[1]))
                else:
                    pw, ph = 14, 14
                
                grid_w = max(1, img_w // pw)
                grid_h = max(1, img_h // ph)
                expected_patches = grid_w * grid_h
                
                # Pre-compute heatmap for EVERY token
                for tok_idx in range(min(len(tokens), cross_attn.shape[0])):
                    tok_attn = cross_attn[tok_idx].copy()
                    
                    # Handle size mismatch
                    if len(tok_attn) > expected_patches:
                        tok_attn = tok_attn[:expected_patches]
                    elif len(tok_attn) < expected_patches:
                        padded = np.zeros(expected_patches)
                        padded[:len(tok_attn)] = tok_attn
                        tok_attn = padded
                    
                    # Reshape and normalize
                    heatmap = tok_attn.reshape(grid_h, grid_w)
                    if heatmap.max() > heatmap.min():
                        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
                    
                    # Upscale to image size
                    heatmap_full = cv2.resize(
                        heatmap.astype(np.float32), (img_w, img_h),
                        interpolation=cv2.INTER_CUBIC
                    )
                    heatmap_full = cv2.GaussianBlur(heatmap_full, (13, 13), 2.0)
                    # Re-normalize after blur
                    if heatmap_full.max() > heatmap_full.min():
                        heatmap_full = (heatmap_full - heatmap_full.min()) / (heatmap_full.max() - heatmap_full.min())
                    
                    # Blend with image
                    img_array = np.array(image).astype(np.float32)
                    cmap = np.zeros((*heatmap_full.shape, 3), dtype=np.float32)
                    cmap[:, :, 0] = 255
                    cmap[:, :, 1] = 255 * (1.0 - heatmap_full * 0.7)
                    cmap[:, :, 2] = 255 * (1.0 - heatmap_full)
                    
                    alpha = heatmap_full * 0.55
                    alpha_3d = np.stack([alpha] * 3, axis=-1)
                    blended = img_array * (1 - alpha_3d) + cmap * alpha_3d
                    blended = np.clip(blended, 0, 255).astype(np.uint8)
                    
                    # Convert to base64 (resize for reasonable payload)
                    thumb = Image.fromarray(blended)
                    thumb.thumbnail((600, 500))
                    buf = io.BytesIO()
                    thumb.save(buf, format='PNG')
                    token_heatmaps[str(tok_idx)] = base64.b64encode(buf.getvalue()).decode('utf-8')
            
            # --- Build clickable token badges ---
            max_score = max(importance_scores) if importance_scores else 1.0
            token_badges = []
            for i, (token, score) in enumerate(zip(tokens, importance_scores)):
                intensity = score / (max_score + 1e-10)
                # Color gradient: low importance = light grey, high importance = deep blue
                bg_r = int(230 * (1 - intensity) + 30 * intensity)
                bg_g = int(230 * (1 - intensity) + 80 * intensity)
                bg_b = int(240 * (1 - intensity) + 200 * intensity)
                text_color = "white" if intensity > 0.4 else "#333"
                
                token_badges.append(
                    html.Button(
                        token,
                        id={"type": "token-importance-btn", "index": i},
                        n_clicks=0,
                        style={
                            "backgroundColor": f"rgb({bg_r},{bg_g},{bg_b})",
                            "color": text_color,
                            "border": "2px solid transparent",
                            "borderRadius": "6px",
                            "padding": "6px 14px",
                            "margin": "3px",
                            "cursor": "pointer",
                            "fontSize": "0.95rem",
                            "fontWeight": "600" if intensity > 0.5 else "400",
                            "transition": "all 0.15s ease",
                            "boxShadow": "0 1px 3px rgba(0,0,0,0.1)",
                        },
                        className="token-importance-btn"
                    )
                )
            
            # Store all heatmaps in a dcc.Store for clientside switching
            heatmap_store_data = {
                "heatmaps": token_heatmaps,
                "original": original_img_b64,
                "tokens": tokens,
                "scores": importance_scores,
            }
            
            # Default image: original (no token selected)
            default_src = f"data:image/png;base64,{original_img_b64}" if original_img_b64 else ""
            
            return html.Div([
                html.H5("Token Importance Analysis", className="mb-2"),
                html.P("Click any token to see where on the image the model focuses for that word. "
                      "Darker/warmer badges indicate higher importance.",
                      className="text-muted mb-3"),
                
                # Clickable token strip
                html.Div(
                    token_badges,
                    style={
                        "display": "flex", "flexWrap": "wrap", 
                        "gap": "2px", "padding": "10px",
                        "backgroundColor": "#f8f9fa", "borderRadius": "8px",
                        "border": "1px solid #dee2e6", "marginBottom": "16px"
                    }
                ),
                
                # Selected token info
                html.Div(
                    id="token-importance-selected-info",
                    children=[
                        html.P("Click a token above to see its attention map on the image.",
                              className="text-muted text-center", style={"fontStyle": "italic"})
                    ],
                    style={"minHeight": "30px"}
                ),
                
                # Attention heatmap display
                html.Div(
                    html.Img(
                        id="token-importance-heatmap-img",
                        src=default_src,
                        style={
                            "maxWidth": "100%", "maxHeight": "500px",
                            "display": "block", "margin": "0 auto",
                            "borderRadius": "8px",
                            "boxShadow": "0 2px 8px rgba(0,0,0,0.12)"
                        }
                    ),
                    style={"textAlign": "center", "marginTop": "10px"}
                ),
                
                # Hidden store for heatmap data
                dcc.Store(
                    id="token-importance-heatmap-store",
                    data=heatmap_store_data
                ),
            ])
            
        except Exception as e:
            logger.error(f"Error creating token importance: {e}")
            import traceback
            traceback.print_exc()
            return dbc.Alert(f"Error creating token importance analysis: {str(e)}", color="danger")
    
    def _create_quick_stats_content(self, attention_data, question):
        """Create comprehensive attention analysis overview with actionable insights."""
        try:
            if not attention_data:
                return self._create_no_data_message("attention overview")
            
            attention_output = self._prepare_attention_data(attention_data)
            if not attention_output:
                return self._create_no_data_message("attention overview (invalid data)")
            
            if attention_output.cross_attention is None:
                return dbc.Alert("No attention data available for analysis", color="warning")
            
            # Convert to numpy efficiently — avoid double conversion via torch
            cross_attn = attention_output.cross_attention
            if hasattr(cross_attn, 'detach'):
                cross_attn = cross_attn.detach().cpu().numpy()
            elif isinstance(cross_attn, list):
                cross_attn = np.array(cross_attn)  # Direct list → numpy (skip torch)
            else:
                cross_attn = np.array(cross_attn)
            
            while len(cross_attn.shape) > 2:
                cross_attn = cross_attn.mean(axis=0)
            
            # --- Token-level importance ---
            tokens = attention_output.text_tokens or []
            token_importance = np.sum(cross_attn, axis=1)  # sum over image patches
            token_importance_norm = token_importance / (np.sum(token_importance) + 1e-10)
            tokens = tokens[:len(token_importance_norm)]
            scores = token_importance_norm[:len(tokens)]
            
            # --- Image-level focus ---
            image_attention = np.sum(cross_attn, axis=0)  # sum over text tokens
            image_attention_norm = image_attention / (np.sum(image_attention) + 1e-10)
            
            # --- Compute useful metrics ---
            flat_attn = cross_attn.flatten()
            
            # Entropy (how spread out is attention?)
            p = flat_attn / (np.sum(flat_attn) + 1e-10)
            p = p[p > 0]
            entropy = -np.sum(p * np.log2(p + 1e-10))
            max_entropy = np.log2(len(flat_attn))
            entropy_ratio = entropy / (max_entropy + 1e-10)  # 0=focused, 1=uniform
            
            # Gini coefficient (concentration measure)
            sorted_attn = np.sort(flat_attn)
            n = len(sorted_attn)
            gini = (2 * np.sum((np.arange(1, n+1)) * sorted_attn)) / (n * np.sum(sorted_attn) + 1e-10) - (n + 1) / n
            gini = max(0, min(1, gini))  # clamp
            
            # Sparsity (% of attention values near zero)
            threshold = np.mean(flat_attn) * 0.1
            sparsity = np.sum(flat_attn < threshold) / len(flat_attn) * 100
            
            # Top-k image region concentration
            top5_image = np.sort(image_attention_norm)[-5:]
            top5_concentration = np.sum(top5_image) * 100
            
            # --- Token importance rankings ---
            sorted_token_indices = np.argsort(scores)[::-1]
            top_tokens = [(tokens[i], scores[i]) for i in sorted_token_indices[:5] if i < len(tokens)]
            bottom_tokens = [(tokens[i], scores[i]) for i in sorted_token_indices[-3:] if i < len(tokens)]
            
            # --- Interpretation ---
            if entropy_ratio < 0.4:
                focus_label = "Highly Focused"
                focus_color = "success"
                focus_desc = "The model concentrates on a small number of specific tokens/regions."
            elif entropy_ratio < 0.7:
                focus_label = "Moderately Focused"
                focus_color = "info"
                focus_desc = "The model distributes attention across several tokens and regions."
            else:
                focus_label = "Diffuse"
                focus_color = "warning"
                focus_desc = "Attention is spread broadly — the model may be uncertain or using global context."
            
            # --- Build token importance bar chart ---
            max_score = max(scores) if len(scores) > 0 else 1.0
            bar_colors = []
            for s in scores:
                intensity = s / (max_score + 1e-10)
                r = int(200 * (1 - intensity) + 30 * intensity)
                g = int(220 * (1 - intensity) + 80 * intensity)
                b = int(255 * (1 - intensity) + 200 * intensity)
                bar_colors.append(f'rgb({r},{g},{b})')
            
            fig_tokens = go.Figure(data=go.Bar(
                x=list(tokens),
                y=scores.tolist(),
                marker_color=bar_colors,
                marker_line_color='rgb(80,80,80)',
                marker_line_width=0.5,
                hovertemplate='<b>%{x}</b><br>Importance: %{y:.4f}<extra></extra>'
            ))
            fig_tokens.update_layout(
                title="Token Importance Distribution",
                xaxis_title="Tokens",
                yaxis_title="Normalized Importance",
                height=300,
                margin=dict(l=50, r=20, t=40, b=60),
                plot_bgcolor='rgba(0,0,0,0)',
                yaxis=dict(gridcolor='rgba(200,200,200,0.3)'),
            )
            
            # --- Build attention distribution histogram ---
            fig_hist = go.Figure(data=go.Histogram(
                x=flat_attn,
                nbinsx=50,
                marker_color='rgba(70, 130, 180, 0.7)',
                marker_line_color='rgba(50,50,50,0.3)',
                marker_line_width=0.5,
            ))
            fig_hist.update_layout(
                title="Attention Value Distribution",
                xaxis_title="Attention Weight",
                yaxis_title="Count",
                height=250,
                margin=dict(l=50, r=20, t=40, b=40),
                plot_bgcolor='rgba(0,0,0,0)',
                yaxis=dict(gridcolor='rgba(200,200,200,0.3)'),
            )
            
            return html.Div([
                html.H5("Attention Overview", className="mb-3"),
                html.P("Comprehensive analysis of how the model distributes its attention across tokens and image regions.",
                      className="text-muted mb-3"),
                
                # Focus interpretation banner
                dbc.Alert([
                    html.Div([
                        html.Strong(f"Attention Pattern: {focus_label}"),
                        html.Span(f" — {focus_desc}", className="ms-1")
                    ])
                ], color=focus_color, className="mb-3"),
                
                # Key metrics row
                dbc.Row([
                    dbc.Col([
                        dbc.Card([dbc.CardBody([
                            html.H4(f"{entropy_ratio:.0%}", className="text-primary mb-1"),
                            html.P("Entropy Ratio", className="mb-0 small text-muted"),
                            html.Small("0% = laser-focused, 100% = uniform", className="text-muted")
                        ])], className="h-100")
                    ], width=3),
                    dbc.Col([
                        dbc.Card([dbc.CardBody([
                            html.H4(f"{gini:.2f}", className="text-success mb-1"),
                            html.P("Concentration (Gini)", className="mb-0 small text-muted"),
                            html.Small("Higher = more concentrated", className="text-muted")
                        ])], className="h-100")
                    ], width=3),
                    dbc.Col([
                        dbc.Card([dbc.CardBody([
                            html.H4(f"{sparsity:.0f}%", className="text-info mb-1"),
                            html.P("Sparsity", className="mb-0 small text-muted"),
                            html.Small("% of near-zero attention", className="text-muted")
                        ])], className="h-100")
                    ], width=3),
                    dbc.Col([
                        dbc.Card([dbc.CardBody([
                            html.H4(f"{top5_concentration:.0f}%", className="text-warning mb-1"),
                            html.P("Top-5 Region Focus", className="mb-0 small text-muted"),
                            html.Small("% of attention in top 5 patches", className="text-muted")
                        ])], className="h-100")
                    ], width=3),
                ], className="mb-3 g-2"),
                
                # Token importance chart
                dcc.Graph(
                    figure=fig_tokens,
                    config={"displayModeBar": True, "toImageButtonOptions": {"format": "png"}}
                ),
                
                # Top and bottom tokens
                dbc.Row([
                    dbc.Col([
                        dbc.Card([dbc.CardBody([
                            html.H6("Most Important Tokens", className="mb-2"),
                            html.Div([
                                html.Div([
                                    html.Span(f"#{i+1} ", className="text-muted"),
                                    html.Code(tok, className="me-2"),
                                    html.Span(f"{score:.4f}", className="text-primary fw-bold")
                                ], className="mb-1")
                                for i, (tok, score) in enumerate(top_tokens)
                            ])
                        ])])
                    ], width=6),
                    dbc.Col([
                        dbc.Card([dbc.CardBody([
                            html.H6("Least Important Tokens", className="mb-2"),
                            html.Div([
                                html.Div([
                                    html.Code(tok, className="me-2"),
                                    html.Span(f"{score:.4f}", className="text-muted")
                                ], className="mb-1")
                                for tok, score in bottom_tokens
                            ])
                        ])])
                    ], width=6),
                ], className="mb-3 g-2"),
                
                # Attention distribution histogram
                dcc.Graph(
                    figure=fig_hist,
                    config={"displayModeBar": False}
                ),
            ])
            
        except Exception as e:
            logger.error(f"Error creating quick stats: {e}")
            return dbc.Alert(f"Error creating attention overview: {str(e)}", color="danger")
    
    def _create_advanced_statistical_content(self, attention_data, image_data, question):
        """Create advanced statistical analysis content using the new analysis framework."""
        try:
            if not attention_data:
                return self._create_no_data_message("advanced statistical analysis")
            
            # Import the advanced analysis framework
            from components.advanced_analysis import AdvancedAnalysisManager
            analysis_manager = AdvancedAnalysisManager()
            
            # Convert attention data to proper format
            attention_output = self._prepare_attention_data(attention_data)
            if not attention_output:
                return self._create_no_data_message("advanced statistical analysis (invalid data)")
            
            # Process image if available
            image = None
            if image_data and 'contents' in image_data:
                image_content = image_data['contents']
                if ',' in image_content:
                    image_content = image_content.split(',')[1]
                
                image_bytes = base64.b64decode(image_content)
                image = Image.open(io.BytesIO(image_bytes))
            
            # Run statistical analysis
            analysis_result = analysis_manager.run_analysis(
                analysis_type="statistical",
                attention_output=attention_output,
                image=image,
                question=question
            )
            
            return html.Div([
                html.H5("Advanced Statistical Analysis", className="mb-3"),
                html.P(analysis_result.description, className="text-muted mb-4"),
                
                dcc.Graph(
                    figure=analysis_result.visualization,
                    config={"displayModeBar": True, "toImageButtonOptions": {"format": "png"}}
                ),
                
                # Show key insights
                html.Hr(),
                html.H6("Key Insights", className="mb-2"),
                html.Ul([html.Li(insight) for insight in analysis_result.insights])
            ])
            
        except Exception as e:
            logger.error(f"Error creating advanced statistical analysis: {e}")
            return dbc.Alert(f"Error creating advanced statistical analysis: {str(e)}", color="danger")
    
    def _create_attention_flow_content(self, attention_data, image_data, question):
        """Create attention flow analysis content using the new analysis framework."""
        try:
            if not attention_data:
                return self._create_no_data_message("attention flow analysis")
            
            # Import the advanced analysis framework
            from components.advanced_analysis import AdvancedAnalysisManager
            analysis_manager = AdvancedAnalysisManager()
            
            # Convert attention data to proper format
            attention_output = self._prepare_attention_data(attention_data)
            if not attention_output:
                return self._create_no_data_message("attention flow analysis (invalid data)")
            
            # Process image if available
            image = None
            if image_data and 'contents' in image_data:
                image_content = image_data['contents']
                if ',' in image_content:
                    image_content = image_content.split(',')[1]
                
                image_bytes = base64.b64decode(image_content)
                image = Image.open(io.BytesIO(image_bytes))
            
            # Run attention flow analysis
            analysis_result = analysis_manager.run_analysis(
                analysis_type="attention_flow",
                attention_output=attention_output,
                image=image,
                question=question
            )
            
            return html.Div([
                html.H5("Attention Flow Analysis", className="mb-3"),
                html.P(analysis_result.description, className="text-muted mb-4"),
                
                dcc.Graph(
                    figure=analysis_result.visualization,
                    config={"displayModeBar": True, "toImageButtonOptions": {"format": "png"}}
                ),
                
                # Show key insights
                html.Hr(),
                html.H6("Flow Insights", className="mb-2"),
                html.Ul([html.Li(insight) for insight in analysis_result.insights])
            ])
            
        except Exception as e:
            logger.error(f"Error creating attention flow analysis: {e}")
            return dbc.Alert(f"Error creating attention flow analysis: {str(e)}", color="danger")
    
    def _create_layer_comparison_content(self, attention_data, image_data, question):
        """Create layer comparison analysis content using the new analysis framework."""
        try:
            if not attention_data:
                return self._create_no_data_message("layer comparison analysis")
            
            # Import the advanced analysis framework
            from components.advanced_analysis import AdvancedAnalysisManager
            analysis_manager = AdvancedAnalysisManager()
            
            # Convert attention data to proper format
            attention_output = self._prepare_attention_data(attention_data)
            if not attention_output:
                return self._create_no_data_message("layer comparison analysis (invalid data)")
            
            # Process image if available
            image = None
            if image_data and 'contents' in image_data:
                image_content = image_data['contents']
                if ',' in image_content:
                    image_content = image_content.split(',')[1]
                
                image_bytes = base64.b64decode(image_content)
                image = Image.open(io.BytesIO(image_bytes))
            
            # Run layer comparison analysis
            analysis_result = analysis_manager.run_analysis(
                analysis_type="layer_comparison",
                attention_output=attention_output,
                image=image,
                question=question
            )
            
            return html.Div([
                html.H5("Layer Comparison Analysis", className="mb-3"),
                html.P(analysis_result.description, className="text-muted mb-4"),
                
                dcc.Graph(
                    figure=analysis_result.visualization,
                    config={"displayModeBar": True, "toImageButtonOptions": {"format": "png"}}
                ),
                
                # Show key insights
                html.Hr(),
                html.H6("Layer Insights", className="mb-2"),
                html.Ul([html.Li(insight) for insight in analysis_result.insights])
            ])
            
        except Exception as e:
            logger.error(f"Error creating layer comparison analysis: {e}")
            return dbc.Alert(f"Error creating layer comparison analysis: {str(e)}", color="danger")
    
    def _create_cross_attention_explorer_content(self, attention_data, image_data, question):
        """Create cross-attention explorer content with interactive token-to-image visualization."""
        try:
            if not attention_data:
                return self._create_no_data_message("cross-attention explorer")
            
            # Import the advanced analysis framework
            from components.advanced_analysis import AdvancedAnalysisManager
            analysis_manager = AdvancedAnalysisManager()
            
            # Convert attention data to proper format
            attention_output = self._prepare_attention_data(attention_data)
            if not attention_output:
                return self._create_no_data_message("cross-attention explorer (invalid data)")
            
            # Check if cross-attention is available
            if attention_output.cross_attention is None:
                return dbc.Alert([
                    html.H5("Cross-Attention Not Available", className="alert-heading"),
                    html.P("This analysis requires cross-modal attention data between text tokens and image patches."),
                    html.Hr(),
                    html.P("Possible reasons:", className="mb-2 fw-bold"),
                    html.Ul([
                        html.Li("GPU out of memory during attention extraction (most common for LLaVA-NeXT)"),
                        html.Li("The model architecture doesn't support attention extraction"),
                        html.Li("CUDA error during forward pass with attention"),
                        html.Li("The model requires more GPU memory than available (~23GB for LLaVA-NeXT-7B)")
                    ]),
                    html.Hr(),
                    html.P("Solutions:", className="mb-2 fw-bold"),
                    html.Ul([
                        html.Li("Try a smaller model (e.g., LLaVA-v1.5 requires less memory)"),
                        html.Li("Use a machine with more GPU memory (24GB+ recommended)"),
                        html.Li("Check GPU memory availability with nvidia-smi"),
                        html.Li("Restart the application to clear GPU memory")
                    ]),
                    html.Hr(),
                    html.P("Other analyses like 'Statistical Analysis' and 'Quick Stats' may still work.",
                          className="mb-0 text-success fw-bold")
                ], color="warning")
            
            # Process image if available
            image = None
            if image_data and 'contents' in image_data:
                image_content = image_data['contents']
                if ',' in image_content:
                    image_content = image_content.split(',')[1]
                
                image_bytes = base64.b64decode(image_content)
                image = Image.open(io.BytesIO(image_bytes))
            
            # Run cross-attention explorer analysis
            analysis_result = analysis_manager.run_analysis(
                analysis_type="cross_attention_explorer",
                attention_output=attention_output,
                image=image,
                question=question
            )
            
            return html.Div([
                html.H5([
                    html.I(className="fas fa-crosshairs me-2"),
                    "Cross-Attention Explorer"
                ], className="mb-3"),
                html.P(analysis_result.description, className="text-muted mb-4"),
                
                dcc.Graph(
                    figure=analysis_result.visualization,
                    config={
                        "displayModeBar": True, 
                        "toImageButtonOptions": {"format": "png", "height": 900, "width": 1400}
                    },
                    style={"height": "900px"}
                ),
                
                # Show key insights
                html.Hr(),
                html.H6("Token Attention Insights", className="mb-2"),
                html.Ul([html.Li(insight) for insight in analysis_result.insights]),
                
                # Show metrics if available
                html.Hr(),
                html.H6("Token Statistics", className="mb-2"),
                html.Div([
                    html.P([
                        html.Strong("Total Tokens: "),
                        str(len(analysis_result.metrics.get('token_statistics', [])))
                    ]),
                    html.P([
                        html.I(className="fas fa-info-circle me-2"),
                        html.Em("Click the dropdown menu above the visualization to select different tokens and see their attention patterns")
                    ], className="text-info")
                ])
            ])
                
        except Exception as e:
            logger.error(f"Error creating cross-attention explorer: {e}")
            import traceback
            traceback.print_exc()
            return dbc.Alert(f"Error creating cross-attention explorer: {str(e)}", color="danger")
    
    def _create_cross_attention_explorer_text_content(self, attention_data, image_data, question):
        """Create cross-attention explorer content with only question tokens (text-only mode)."""
        try:
            if not attention_data:
                return self._create_no_data_message("cross-attention explorer (question tokens only)")
            
            # Import the advanced analysis framework
            from components.advanced_analysis import AdvancedAnalysisManager
            analysis_manager = AdvancedAnalysisManager()
            
            # Convert attention data to proper format
            attention_output = self._prepare_attention_data(attention_data)
            if not attention_output:
                return self._create_no_data_message("cross-attention explorer (invalid data)")
            
            # Check if cross-attention is available
            if attention_output.cross_attention is None:
                return dbc.Alert([
                    html.H5("Cross-Attention Not Available", className="alert-heading"),
                    html.P("This analysis requires cross-modal attention data between text tokens and image patches."),
                    html.Hr(),
                    html.P("Possible reasons:", className="mb-2 fw-bold"),
                    html.Ul([
                        html.Li("GPU out of memory during attention extraction (most common for LLaVA-NeXT)"),
                        html.Li("The model architecture doesn't support attention extraction"),
                        html.Li("CUDA error during forward pass with attention"),
                        html.Li("The model requires more GPU memory than available (~23GB for LLaVA-NeXT-7B)")
                    ]),
                    html.Hr(),
                    html.P("Solutions:", className="mb-2 fw-bold"),
                    html.Ul([
                        html.Li("Try a smaller model (e.g., LLaVA-v1.5 requires less memory)"),
                        html.Li("Use a machine with more GPU memory (24GB+ recommended)"),
                        html.Li("Check GPU memory availability with nvidia-smi"),
                        html.Li("Restart the application to clear GPU memory")
                    ]),
                    html.Hr(),
                    html.P("Other analyses like 'Statistical Analysis' and 'Quick Stats' may still work.",
                          className="mb-0 text-success fw-bold")
                ], color="warning")
            
            # Process image if available
            image = None
            if image_data and 'contents' in image_data:
                image_content = image_data['contents']
                if ',' in image_content:
                    image_content = image_content.split(',')[1]
                
                image_bytes = base64.b64decode(image_content)
                image = Image.open(io.BytesIO(image_bytes))
            
            # Run cross-attention explorer analysis (text-only mode)
            analysis_result = analysis_manager.run_analysis(
                analysis_type="cross_attention_explorer_text",
                attention_output=attention_output,
                image=image,
                question=question
            )
            
            return html.Div([
                html.H5([
                    html.I(className="fas fa-comments me-2"),
                    "Cross-Attention Explorer (Question Tokens Only)"
                ], className="mb-3"),
                html.P(analysis_result.description, className="text-muted mb-4"),
                
                dcc.Graph(
                    figure=analysis_result.visualization,
                    config={
                        "displayModeBar": True, 
                        "toImageButtonOptions": {"format": "png", "height": 900, "width": 1400}
                    },
                    style={"height": "900px"}
                ),
                
                # Show key insights
                html.Hr(),
                html.H6("Question Token Attention Insights", className="mb-2"),
                html.Ul([html.Li(insight) for insight in analysis_result.insights]),
                
                # Show metrics if available
                html.Hr(),
                html.H6("Question Token Statistics", className="mb-2"),
                html.Div([
                    html.P([
                        html.Strong("Question Tokens: "),
                        str(len(analysis_result.metrics.get('token_statistics', [])))
                    ]),
                    html.P([
                        html.I(className="fas fa-info-circle me-2"),
                        html.Em("This view shows only the tokens from your input question, focusing on how they attend to the image regions.")
                    ], className="text-info")
                ])
            ])
                
        except Exception as e:
            logger.error(f"Error creating cross-attention explorer (text-only): {e}")
            import traceback
            traceback.print_exc()
            return dbc.Alert(f"Error creating cross-attention explorer (text-only): {str(e)}", color="danger")
    
    def _create_summary_statistics(self, attention_data):
        """Create summary statistics panel with real calculated metrics."""
        try:
            if not attention_data:
                return html.Div([
                    html.H6("Key Metrics", className="mb-3"),
                    dbc.Alert("No attention data available for statistics", color="info")
                ])
            
            # Convert attention data to proper format
            attention_output = self._prepare_attention_data(attention_data)
            if not attention_output:
                return html.Div([
                    html.H6("Key Metrics", className="mb-3"),
                    dbc.Alert("Invalid attention data format", color="warning")
                ])
            
            # Get attention weights from the prepared object
            cross_attn = attention_output.cross_attention
                
            if cross_attn is None:
                return html.Div([
                    html.H6("Key Metrics", className="mb-3"),
                    dbc.Alert("No cross-attention data available", color="warning")
                ])
            
            # Process attention data - handle tensor or numpy array
            if hasattr(cross_attn, 'dim'):
                # PyTorch tensor
                while cross_attn.dim() > 2:
                    cross_attn = cross_attn.mean(dim=0)
                attn_weights = cross_attn.detach().cpu().numpy()
            else:
                # NumPy array or other
                attn_weights = np.array(cross_attn)
                while len(attn_weights.shape) > 2:
                    attn_weights = attn_weights.mean(axis=0)
            
            flat_weights = attn_weights.flatten()
            
            # Calculate entropy
            normalized_weights = flat_weights / np.sum(flat_weights)
            entropy = -np.sum(normalized_weights * np.log(normalized_weights + 1e-12))
            
            # Calculate Gini coefficient (concentration)
            sorted_weights = np.sort(flat_weights)
            n = len(sorted_weights)
            gini = (2 * np.sum((np.arange(n) + 1) * sorted_weights)) / (n * np.sum(sorted_weights)) - (n + 1) / n
            
            # Calculate top region coverage (top 10% of patches)
            top_10_percent = int(len(flat_weights) * 0.1)
            top_indices = np.argsort(flat_weights)[-top_10_percent:]
            top_coverage = np.sum(flat_weights[top_indices]) / np.sum(flat_weights) * 100
            
            # Get number of heads from the prepared object
            num_heads = attention_output.head_count if attention_output.head_count else 1
            
            return html.Div([
                html.H6("Key Metrics", className="mb-3"),
                dbc.Row([
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.H4(f"{entropy:.3f}", className="text-primary"),
                                html.P("Attention Entropy", className="mb-0 small")
                            ])
                        ])
                    ], width=3),
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.H4(f"{gini:.3f}", className="text-success"),
                                html.P("Focus Concentration", className="mb-0 small")
                            ])
                        ])
                    ], width=3),
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.H4(f"{top_coverage:.1f}%", className="text-warning"),
                                html.P("Top Region Coverage", className="mb-0 small")
                            ])
                        ])
                    ], width=3),
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.H4(f"{num_heads}", className="text-info"),
                                html.P("Attention Heads", className="mb-0 small")
                            ])
                        ])
                    ], width=3)
                ])
            ])
            
        except Exception as e:
            logger.error(f"Error calculating statistics: {e}")
            return html.Div([
                html.H6("Key Metrics", className="mb-3"),
                dbc.Alert(f"Error calculating statistics: {str(e)}", color="danger")
            ])
    
    def _create_detailed_analysis(self, attention_data, analysis_type):
        """Create detailed analysis panel with real insights."""
        try:
            if not attention_data:
                return html.Div([
                    html.H6("Detailed Insights", className="mb-3"),
                    dbc.Alert("No attention data available", color="info")
                ])
            
            # Convert attention data to proper format
            attention_output = self._prepare_attention_data(attention_data)
            if not attention_output:
                return html.Div([
                    html.H6("Detailed Insights", className="mb-3"),
                    dbc.Alert("Invalid attention data format", color="warning")
                ])
            
            # Get attention weights from the prepared object
            cross_attn = attention_output.cross_attention
                
            if cross_attn is None:
                return html.Div([
                    html.H6("Detailed Insights", className="mb-3"),
                    dbc.Alert("No cross-attention data available", color="warning")
                ])
            
            # Process attention for analysis - handle tensor or numpy array
            if hasattr(cross_attn, 'dim'):
                # PyTorch tensor
                while cross_attn.dim() > 2:
                    cross_attn = cross_attn.mean(dim=0)
                attn_weights = cross_attn.detach().cpu().numpy()
            else:
                # NumPy array or other
                attn_weights = np.array(cross_attn)
                while len(attn_weights.shape) > 2:
                    attn_weights = attn_weights.mean(axis=0)
            
            # Calculate insights
            max_attention = np.max(attn_weights)
            mean_attention = np.mean(attn_weights)
            std_attention = np.std(attn_weights)
            
            # Find peak attention locations
            peak_idx = np.unravel_index(np.argmax(attn_weights), attn_weights.shape)
            
            insights = [
                f"Peak attention strength: {max_attention:.4f}",
                f"Average attention: {mean_attention:.4f}",
                f"Attention variance: {std_attention:.4f}",
                f"Peak location: ({peak_idx[0]}, {peak_idx[1]})"
            ]
            
            return html.Div([
                html.H6("Detailed Insights", className="mb-3"),
                html.Ul([
                    html.Li(insight) for insight in insights
                ])
            ])
            
        except Exception as e:
            logger.error(f"Error creating detailed analysis: {e}")
            return html.Div([
                html.H6("Detailed Insights", className="mb-3"),
                dbc.Alert(f"Error generating insights: {str(e)}", color="danger")
            ])
    
    def _create_generic_advanced_content(self, attention_data, image_data, question,
                                         analysis_key, icon, title):
        """Generic handler for new AdvancedAnalysisManager-based analyses."""
        try:
            if not attention_data:
                return self._create_no_data_message(title)
            
            from components.advanced_analysis import AdvancedAnalysisManager
            analysis_manager = AdvancedAnalysisManager()
            
            attention_output = self._prepare_attention_data(attention_data)
            if not attention_output:
                return self._create_no_data_message(f"{title} (invalid data)")
            
            # Process image if available
            image = None
            if image_data and 'contents' in image_data:
                image_content = image_data['contents']
                if ',' in image_content:
                    image_content = image_content.split(',')[1]
                image_bytes = base64.b64decode(image_content)
                image = Image.open(io.BytesIO(image_bytes))
            
            analysis_result = analysis_manager.run_analysis(
                analysis_type=analysis_key,
                attention_output=attention_output,
                image=image,
                question=question
            )
            
            return html.Div([
                html.H5([
                    html.I(className=f"{icon} me-2"),
                    title
                ], className="mb-3"),
                html.P(analysis_result.description, className="text-muted mb-4"),
                
                dcc.Graph(
                    figure=analysis_result.visualization,
                    config={"displayModeBar": True, "toImageButtonOptions": {"format": "png"}}
                ),
                
                html.Hr(),
                html.H6("Key Insights", className="mb-2"),
                html.Ul([html.Li(insight) for insight in analysis_result.insights])
            ])
            
        except Exception as e:
            logger.error(f"Error creating {title}: {e}")
            return dbc.Alert(f"Error creating {title}: {str(e)}", color="danger")
    
    def _create_no_data_message(self, analysis_type):
        """Create a message for when no attention data is available."""
        return dbc.Alert([
            html.H4("No Attention Data Available", className="alert-heading"),
            html.P(f"To view {analysis_type} analysis, please:"),
            html.Ol([
                html.Li("Select a model that supports attention extraction"),
                html.Li("Upload an image or select a dataset sample"),
                html.Li("Enter a question"),
                html.Li("Run a prediction to generate attention data")
            ]),
            html.Hr(),
            html.P("Once you have attention data, this analysis will show detailed insights into where the model focused while answering your question.", className="mb-0")
        ], color="info")
    
    def _create_reasoning_chain_content(self, attention_data, image_data, question, model_id):
        """Create the Reasoning Chain visualization for UniChart models.
        Shows: chart image → extracted data table → model answer."""
        try:
            if not image_data or 'contents' not in image_data:
                return self._create_no_data_message("reasoning chain (no image)")
            
            if not attention_data:
                return self._create_no_data_message("reasoning chain")
            
            # Decode the image
            image_content = image_data['contents']
            if ',' in image_content:
                image_content = image_content.split(',')[1]
            image_bytes = base64.b64decode(image_content)
            image = Image.open(io.BytesIO(image_bytes))
            
            # Use the existing model manager to run table extraction
            mgr = self.model_manager
            if mgr is None:
                from models import ModelManager
                mgr = ModelManager()
            
            # Use unichart-base-960 for table extraction (supports <extract_data_table>)
            table_extraction_model = "unichart"
            extraction_note = ""
            
            try:
                base_status = mgr.get_model_status(table_extraction_model)
                if not base_status.get("available", False):
                    extracted_table = ("Error: UniChart base model (unichart-base-960) is required for "
                                     "table extraction but is not available.")
                else:
                    if model_id != table_extraction_model:
                        extraction_note = ("Note: Table extracted using unichart-base-960 "
                                         "(the ChartQA-finetuned model doesn't support table extraction)")
                    extracted_table = mgr.extract_data_table(table_extraction_model, image)
            except Exception as e:
                logger.error(f"Table extraction failed: {e}")
                extracted_table = f"Error extracting table: {str(e)}"
            
            # Get the predicted answer from attention data
            predicted_answer = None
            confidence = None
            if isinstance(attention_data, dict):
                predicted_answer = attention_data.get('predicted_answer')
                confidence = attention_data.get('confidence_score')
            
            # Parse the extracted table into rows for display
            table_rows = []
            highlight_cells = []
            if extracted_table and not extracted_table.startswith("Error") and not extracted_table.startswith("No table"):
                # DePlot and UniChart output pipe-separated tables; parse into rows
                lines = extracted_table.replace(' | ', '|').split('\n')
                for line in lines:
                    if '|' in line:
                        cells = [c.strip() for c in line.split('|') if c.strip()]
                        if cells:
                            table_rows.append(cells)
                    elif line.strip():
                        # Single-line format: split by common delimiters
                        table_rows.append([line.strip()])
                
                # Highlight cells that match the answer
                if predicted_answer:
                    answer_lower = predicted_answer.lower().strip()
                    for row_idx, row in enumerate(table_rows):
                        for col_idx, cell in enumerate(row):
                            if answer_lower in cell.lower() or cell.lower() in answer_lower:
                                highlight_cells.append((row_idx, col_idx))
            
            # Build the table HTML
            if table_rows:
                # Determine max columns
                max_cols = max(len(row) for row in table_rows)
                
                header_row = table_rows[0] if table_rows else []
                data_rows = table_rows[1:] if len(table_rows) > 1 else []
                
                table_header = html.Thead(
                    html.Tr([
                        html.Th(cell, style={
                            "backgroundColor": "#e8f5e9" if (0, ci) in highlight_cells else "#f8f9fa",
                            "fontWeight": "bold",
                            "border": "2px solid #2e7d32" if (0, ci) in highlight_cells else "1px solid #dee2e6"
                        }) for ci, cell in enumerate(header_row)
                    ])
                )
                
                table_body_rows = []
                for ri, row in enumerate(data_rows, start=1):
                    cells = []
                    for ci, cell in enumerate(row):
                        is_highlight = (ri, ci) in highlight_cells
                        cells.append(html.Td(cell, style={
                            "backgroundColor": "#c8e6c9" if is_highlight else "white",
                            "fontWeight": "bold" if is_highlight else "normal",
                            "border": "2px solid #2e7d32" if is_highlight else "1px solid #dee2e6",
                            "color": "#1b5e20" if is_highlight else "inherit"
                        }))
                    # Pad row if needed
                    while len(cells) < max_cols:
                        cells.append(html.Td(""))
                    table_body_rows.append(html.Tr(cells))
                
                table_element = dbc.Table(
                    [table_header, html.Tbody(table_body_rows)],
                    bordered=True, hover=True, responsive=True, size="sm",
                    style={"fontSize": "0.85rem"}
                )
            else:
                # Display raw text if parsing failed
                table_element = html.Pre(
                    extracted_table or "No table extracted",
                    style={
                        "backgroundColor": "#f8f9fa",
                        "padding": "15px",
                        "borderRadius": "8px",
                        "fontSize": "0.85rem",
                        "whiteSpace": "pre-wrap",
                        "maxHeight": "300px",
                        "overflowY": "auto"
                    }
                )
            
            # Build the reasoning chain visualization
            return html.Div([
                html.H5([
                    html.I(className="fas fa-route text-success me-2"),
                    "Reasoning Chain Analysis"
                ], className="mb-3"),
                html.P([
                    "This analysis shows how UniChart reasons about the chart. "
                    "The model first extracts the underlying data table, then uses it "
                    "(along with cross-attention over the image) to arrive at the answer."
                ], className="text-muted mb-4"),
                
                # Step-by-step reasoning chain
                dbc.Row([
                    # Step 1: Chart Image
                    dbc.Col([
                        dbc.Card([
                            dbc.CardHeader([
                                html.Span("①", className="me-2", style={"fontSize": "1.2rem", "fontWeight": "bold"}),
                                "Chart Image"
                            ], className="bg-primary text-white"),
                            dbc.CardBody([
                                html.Img(
                                    src=image_data['contents'],
                                    style={"maxWidth": "100%", "maxHeight": "200px", "objectFit": "contain"}
                                )
                            ], className="text-center p-2")
                        ])
                    ], width=3),
                    
                    # Arrow
                    dbc.Col([
                        html.Div([
                            html.I(className="fas fa-arrow-right fa-2x text-muted")
                        ], className="d-flex align-items-center justify-content-center h-100")
                    ], width=1),
                    
                    # Step 2: Extracted Table
                    dbc.Col([
                        dbc.Card([
                            dbc.CardHeader([
                                html.Span("②", className="me-2", style={"fontSize": "1.2rem", "fontWeight": "bold"}),
                                "Extracted Data Table"
                            ], className="bg-info text-white"),
                            dbc.CardBody([
                                html.Div(table_element, style={"maxHeight": "200px", "overflowY": "auto"})
                            ], className="p-2")
                        ])
                    ], width=4),
                    
                    # Arrow
                    dbc.Col([
                        html.Div([
                            html.I(className="fas fa-arrow-right fa-2x text-muted")
                        ], className="d-flex align-items-center justify-content-center h-100")
                    ], width=1),
                    
                    # Step 3: Answer
                    dbc.Col([
                        dbc.Card([
                            dbc.CardHeader([
                                html.Span("③", className="me-2", style={"fontSize": "1.2rem", "fontWeight": "bold"}),
                                "Model Answer"
                            ], className="bg-success text-white"),
                            dbc.CardBody([
                                html.Div([
                                    html.P([
                                        html.Strong("Q: "),
                                        question or "N/A"
                                    ], className="mb-2", style={"fontSize": "0.85rem"}),
                                    html.Hr(className="my-2"),
                                    html.P([
                                        html.Strong("A: "),
                                        html.Span(
                                            predicted_answer or "N/A",
                                            className="text-success",
                                            style={"fontSize": "1.1rem", "fontWeight": "bold"}
                                        )
                                    ], className="mb-1"),
                                    html.Small(
                                        f"Confidence: {confidence:.1%}" if confidence else "",
                                        className="text-muted"
                                    )
                                ])
                            ], className="p-2")
                        ])
                    ], width=3)
                ], className="mb-4 align-items-stretch"),
                
                html.Hr(),
                
                # Full extracted table
                html.H6([
                    html.I(className="fas fa-table me-2"),
                    "Full Extracted Data Table"
                ], className="mb-3"),
                html.P([
                    html.Small(extraction_note, className="text-info") if extraction_note else "",
                    " " if extraction_note else "",
                    html.Span(
                        "Green-highlighted cells match the model's answer.",
                        className="text-success fw-bold"
                    ) if highlight_cells else ""
                ], className="text-muted small mb-2"),
                table_element,
                
                # Insights
                html.Hr(),
                html.H6([
                    html.I(className="fas fa-lightbulb text-warning me-2"),
                    "Reasoning Insights"
                ], className="mb-3"),
                dbc.ListGroup([
                    dbc.ListGroupItem([
                        html.I(className="fas fa-check-circle text-success me-2"),
                        f"Table has {len(table_rows)} rows × {max(len(r) for r in table_rows) if table_rows else 0} columns"
                    ]) if table_rows else dbc.ListGroupItem([
                        html.I(className="fas fa-exclamation-circle text-warning me-2"),
                        "Table extraction produced unstructured output (shown as raw text)"
                    ]),
                    dbc.ListGroupItem([
                        html.I(className="fas fa-check-circle text-success me-2"),
                        f"Answer '{predicted_answer}' found in {len(highlight_cells)} table cell(s)"
                    ]) if highlight_cells else dbc.ListGroupItem([
                        html.I(className="fas fa-info-circle text-info me-2"),
                        f"Answer '{predicted_answer}' not directly found in table cells — model may have performed reasoning/computation"
                    ]) if predicted_answer else None,
                    dbc.ListGroupItem([
                        html.I(className="fas fa-info-circle text-info me-2"),
                        f"Model: {model_id} | Cross-attention is used to ground table cells to visual chart elements"
                    ])
                ], flush=True)
            ])
            
        except Exception as e:
            logger.error(f"Error creating reasoning chain: {e}")
            import traceback
            traceback.print_exc()
            return dbc.Alert(f"Error creating reasoning chain analysis: {str(e)}", color="danger")
