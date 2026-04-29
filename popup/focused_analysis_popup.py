"""
Focused Analysis Popup Component - Individual popups for specific analysis types.
Provides quick access to individual analysis modes without the full options menu.
"""
import dash_bootstrap_components as dbc
from dash import html, dcc, Input, Output, State, callback, callback_context
import logging

from popup.attention_analysis_popup import AttentionAnalysisPopup

logger = logging.getLogger(__name__)


class FocusedAnalysisPopup:
    """Create focused popups for individual analysis types."""
    
    def __init__(self):
        """Initialize the focused analysis popup component."""
        self.attention_popup = AttentionAnalysisPopup()
        
        # Define analysis types and their configurations
        self.analysis_configs = {
            "focus_heatmap": {
                "title": "Focus Heatmap Analysis",
                "icon": "fas fa-fire",
                "color": "danger",
                "description": "Shows exactly where the model focused most while processing your question."
            },
            "intensity_map": {
                "title": "Intensity Map Analysis",
                "icon": "fas fa-bullseye",
                "color": "warning",
                "description": "Highlights top attention regions with detailed annotations and scores."
            },
            "token_importance": {
                "title": "Token Importance Analysis",
                "icon": "fas fa-eye",
                "color": "info",
                "description": "Analyze the importance of different words in your question."
            },
            "quick_stats": {
                "title": "Quick Statistics",
                "icon": "fas fa-chart-line",
                "color": "success",
                "description": "Quick statistical overview of attention patterns."
            },
            "statistical": {
                "title": "Statistical Analysis",
                "icon": "fas fa-chart-bar",
                "color": "primary",
                "description": "Comprehensive statistical metrics including entropy, distribution, and concentration."
            },
            "attention_flow": {
                "title": "Attention Flow Analysis",
                "icon": "fas fa-stream",
                "color": "info",
                "description": "Analysis of how attention flows between text tokens and image regions."
            },
            "layer_comparison": {
                "title": "Layer Comparison",
                "icon": "fas fa-layer-group",
                "color": "success",
                "description": "Compare attention patterns across different model layers."
            },
            "multi_head": {
                "title": "Multi-Head Analysis",
                "icon": "fas fa-sitemap",
                "color": "warning",
                "description": "Analyze attention patterns across different attention heads."
            },
            "cross_attention_explorer": {
                "title": "Cross-Attention Explorer",
                "icon": "fas fa-crosshairs",
                "color": "danger",
                "description": "Select tokens to see which image patches they attend to. Interactive & dynamic!"
            },
            "cross_attention_explorer_text": {
                "title": "Cross-Attention Explorer (Question Tokens)",
                "icon": "fas fa-comments",
                "color": "secondary",
                "description": "View cross-attention with image and question tokens only."
            }
        }
    
    def create_focused_modal(self, analysis_type):
        """Create a focused modal for a specific analysis type."""
        config = self.analysis_configs.get(analysis_type, {
            "title": "Analysis",
            "icon": "fas fa-chart-bar",
            "color": "primary",
            "description": "Analysis"
        })
        
        modal_id = f"focused-{analysis_type}-modal"
        
        return dbc.Modal([
            dbc.ModalHeader([
                html.H4([
                    html.I(className=f"{config['icon']} me-2"),
                    config['title']
                ], className="mb-0")
            ], close_button=True),
            dbc.ModalBody([
                # Description
                html.P(config['description'], className="text-muted mb-3"),
                
                # Settings (only for heatmap-based analyses)
                html.Div([
                    dbc.Row([
                        dbc.Col([
                            html.Label("Heatmap Opacity:", className="fw-bold"),
                            dcc.Slider(
                                id=f"focused-{analysis_type}-opacity-slider",
                                min=0.1, max=1.0, step=0.1,
                                value=0.7,
                                marks={i/10: str(i/10) for i in range(1, 11)}
                            )
                        ], width=4),
                        dbc.Col([
                            html.Label("Blur Radius:", className="fw-bold"),
                            dcc.Slider(
                                id=f"focused-{analysis_type}-blur-slider",
                                min=0, max=5, step=0.5,
                                value=1.0,
                                marks={i/2: str(i/2) for i in range(0, 11)}
                            )
                        ], width=4),
                        dbc.Col([
                            html.Label("Color Scheme:", className="fw-bold"),
                            dcc.Dropdown(
                                id=f"focused-{analysis_type}-colorscheme-dropdown",
                                options=[
                                    {"label": "Hot", "value": "hot"},
                                    {"label": "Viridis", "value": "viridis"},
                                    {"label": "Plasma", "value": "plasma"},
                                    {"label": "Turbo", "value": "turbo"}
                                ],
                                value="hot"
                            )
                        ], width=4)
                    ], className="mb-4")
                ], id=f"focused-{analysis_type}-settings", 
                   style={"display": "block" if analysis_type in ["focus_heatmap", "intensity_map"] else "none"}),
                
                html.Hr(),
                
                # Content area
                html.Div(id=f"focused-{analysis_type}-content"),
                
                # Summary statistics
                html.Hr(),
                dbc.Row([
                    dbc.Col([
                        html.Div(id=f"focused-{analysis_type}-summary-stats")
                    ], width=6),
                    dbc.Col([
                        html.Div(id=f"focused-{analysis_type}-detailed-analysis")
                    ], width=6)
                ])
            ], style={"maxHeight": "80vh", "overflowY": "auto"}),
            dbc.ModalFooter([
                dbc.Button([
                    html.I(className="fas fa-download me-2"),
                    "Export Analysis"
                ], id=f"export-focused-{analysis_type}", color="primary", outline=True),
                dbc.Button([
                    html.I(className="fas fa-times me-2"),
                    "Close"
                ], id=f"close-focused-{analysis_type}", color="secondary")
            ])
        ], id=modal_id, size="xl", is_open=False, className="attention-modal")
    
    def create_all_focused_modals(self):
        """Create all focused modals for each analysis type."""
        modals = []
        for analysis_type in self.analysis_configs.keys():
            modals.append(self.create_focused_modal(analysis_type))
        return html.Div(modals)
    
    def register_callbacks(self, app):
        """Register callbacks for all focused analysis popups."""
        
        # Register callbacks for each analysis type
        for analysis_type in self.analysis_configs.keys():
            self._register_modal_callbacks(app, analysis_type)
    
    def _register_modal_callbacks(self, app, analysis_type):
        """Register callbacks for a specific analysis type modal."""
        modal_id = f"focused-{analysis_type}-modal"
        open_btn_id = f"quick-{analysis_type.replace('_', '-')}-btn"
        close_btn_id = f"close-focused-{analysis_type}"
        content_id = f"focused-{analysis_type}-content"
        summary_id = f"focused-{analysis_type}-summary-stats"
        detailed_id = f"focused-{analysis_type}-detailed-analysis"
        
        # Toggle modal
        @app.callback(
            Output(modal_id, "is_open"),
            [Input(open_btn_id, "n_clicks"),
             Input(close_btn_id, "n_clicks")],
            [State(modal_id, "is_open")],
            prevent_initial_call=True
        )
        def toggle_focused_modal(open_clicks, close_clicks, is_open):
            """Toggle the focused analysis modal."""
            ctx = callback_context
            if not ctx.triggered:
                return is_open
            
            button_id = ctx.triggered[0]["prop_id"].split(".")[0]
            if button_id in [open_btn_id, close_btn_id]:
                return not is_open
            return is_open
        
        # Update content when modal opens
        @app.callback(
            [Output(content_id, "children"),
             Output(summary_id, "children"),
             Output(detailed_id, "children")],
            [Input(modal_id, "is_open"),
             Input(f"focused-{analysis_type}-opacity-slider", "value") if analysis_type in ["focus_heatmap", "intensity_map"] else Input(modal_id, "is_open"),
             Input(f"focused-{analysis_type}-blur-slider", "value") if analysis_type in ["focus_heatmap", "intensity_map"] else Input(modal_id, "is_open"),
             Input(f"focused-{analysis_type}-colorscheme-dropdown", "value") if analysis_type in ["focus_heatmap", "intensity_map"] else Input(modal_id, "is_open")],
            [State("current-attention-data", "data"),
             State("current-image-data", "data"),
             State("question-input", "value")],
            prevent_initial_call=True
        )
        def update_focused_content(is_open, opacity_or_open, blur_or_open, colorscheme_or_open,
                                   attention_data, image_data, question):
            """Update the focused analysis content."""
            if not is_open:
                return "", "", ""
            
            # Get actual values based on analysis type
            if analysis_type in ["focus_heatmap", "intensity_map"]:
                opacity = opacity_or_open if opacity_or_open is not None else 0.7
                blur_radius = blur_or_open if blur_or_open is not None else 1.0
                colorscheme = colorscheme_or_open if colorscheme_or_open else "hot"
            else:
                opacity = 0.7
                blur_radius = 1.0
                colorscheme = "hot"
            
            if not attention_data:
                return [
                    dbc.Alert("No attention data available. Please run a model prediction first.", 
                             color="warning"),
                    "", ""
                ]
            
            try:
                # Create analysis content based on type
                if analysis_type == "focus_heatmap":
                    content = self.attention_popup._create_focus_heatmap_content(
                        attention_data, image_data, question, opacity, blur_radius, colorscheme
                    )
                elif analysis_type == "intensity_map":
                    content = self.attention_popup._create_intensity_map_content(
                        attention_data, image_data, question
                    )
                elif analysis_type == "token_importance":
                    content = self.attention_popup._create_token_importance_content(
                        attention_data, image_data, question
                    )
                elif analysis_type == "quick_stats":
                    content = self.attention_popup._create_quick_stats_content(attention_data, question)
                elif analysis_type == "statistical":
                    content = self.attention_popup._create_advanced_statistical_content(
                        attention_data, image_data, question
                    )
                elif analysis_type == "attention_flow":
                    content = self.attention_popup._create_attention_flow_content(
                        attention_data, image_data, question
                    )
                elif analysis_type == "layer_comparison":
                    content = self.attention_popup._create_layer_comparison_content(
                        attention_data, image_data, question
                    )
                elif analysis_type == "multi_head":
                    content = self.attention_popup._create_multi_head_content(
                        attention_data, image_data, question
                    )
                elif analysis_type == "cross_attention_explorer":
                    content = self.attention_popup._create_cross_attention_explorer_content(
                        attention_data, image_data, question
                    )
                elif analysis_type == "cross_attention_explorer_text":
                    content = self.attention_popup._create_cross_attention_explorer_text_content(
                        attention_data, image_data, question
                    )
                else:
                    content = dbc.Alert("Analysis type not implemented yet.", color="info")
                
                # Generate summary stats and detailed analysis
                summary_stats = self.attention_popup._create_summary_statistics(attention_data)
                detailed_analysis = self.attention_popup._create_detailed_analysis(attention_data, analysis_type)
                
                return content, summary_stats, detailed_analysis
                
            except Exception as e:
                logger.error(f"Error in focused {analysis_type} analysis: {e}")
                import traceback
                traceback.print_exc()
                return (
                    dbc.Alert(f"Error creating analysis: {str(e)}", color="danger"),
                    "", ""
                )

