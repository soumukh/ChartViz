"""
Component for handling analysis results popup and visualization.
"""
import base64
import io
import logging

import dash
import dash_bootstrap_components as dbc
from dash import dcc, html, Input, Output, State, callback, no_update
import plotly.graph_objects as go
from PIL import Image

logger = logging.getLogger(__name__)


def create_analysis_modal():
    """Create the analysis results modal layout."""
    return dbc.Modal([
        dbc.ModalHeader([
            html.H4([
                html.I(className="fas fa-brain me-2"),
                "Analysis Results"
            ], className="mb-0")
        ], close_button=True),
        dbc.ModalBody([
            # Analysis type selector
            html.Div([
                html.H6("Analysis Type", className="mb-2"),
                dbc.ButtonGroup([
                    dbc.Button("Basic Analysis", id="basic-analysis-tab", color="primary", outline=True, size="sm"),
                    dbc.Button("Statistical", id="statistical-analysis-tab", color="info", outline=True, size="sm"),
                    dbc.Button("Attention Flow", id="flow-analysis-tab", color="success", outline=True, size="sm"),
                    dbc.Button("Layer Comparison", id="layer-analysis-tab", color="warning", outline=True, size="sm"),
                    dbc.Button("Multi-Head", id="multihead-analysis-tab", color="danger", outline=True, size="sm")
                ], className="mb-3")
            ]),
            
            dcc.Loading(
                id="analysis-loading",
                children=html.Div(id="analysis-modal-content"),
                type="default"
            )
        ], className="analysis-modal-body"),
        dbc.ModalFooter([
            dbc.ButtonGroup([
                dbc.Button([
                    html.I(className="fas fa-microscope me-1"),
                    "Advanced Analysis"
                ], id="open-advanced-analysis-btn", color="primary"),
                dbc.Button([
                    html.I(className="fas fa-download me-1"),
                    "Export Results"
                ], id="export-results-btn", color="secondary", outline=True),
                dbc.Button("Close", id="close-analysis-modal", color="secondary", className="ms-2")
            ])
        ])
    ], id="analysis-modal", size="xl", centered=True, backdrop="static")


def create_analysis_content(model_id, question, prediction_answer, confidence, processing_time, viz_type, visualization_figure=None):
    """Create the content for the analysis modal."""
    return html.Div([
        # Stats row
        html.Div([
            dbc.Row([
                dbc.Col([
                    html.Div([
                        html.Span(prediction_answer, className="fs-5 fw-bold text-primary"),
                        html.Br(),
                        html.Span("Model Prediction", className="stat-label")
                    ], className="stats-panel text-start")
                ], width=8),
                dbc.Col([
                    html.Div([
                        html.Span(f"{confidence:.1%}", className="stat-value"),
                        html.Br(),
                        html.Span("Confidence", className="stat-label")
                    ], className="stats-panel")
                ], width=2),
                dbc.Col([
                    html.Div([
                        html.Span(f"{processing_time:.1f}s", className="stat-value"),
                        html.Br(),
                        html.Span("Time", className="stat-label")
                    ], className="stats-panel")
                ], width=2)
            ], className="mb-4")
        ], className="analysis-stats-grid"),
        
        # Model and Question Information
        dbc.Card([
            dbc.CardBody([
                html.H6("Analysis Details", className="mb-3"),
                html.P([
                    html.Strong("Model: "), model_id
                ], className="mb-2"),
                html.P([
                    html.Strong("Question: "), question
                ], className="mb-2"),
                html.P([
                    html.Strong("Visualization Type: "), viz_type.replace('_', ' ').title()
                ], className="mb-0"),
            ])
        ], className="mb-4", color="light"),
        
        # Visualization
        html.Div([
            html.H5([
                html.I(className="fas fa-eye me-2"),
                f"{viz_type.replace('_', ' ').title() if viz_type else 'Attention'} Visualization"
            ], className="mb-3"),
            
            # Visualization graph
            dcc.Graph(
                figure=visualization_figure or create_no_data_placeholder(viz_type),
                style={"height": "500px"}
            )
        ], className="analysis-chart-container")
    ])


def create_sample_visualization(viz_type):
    """Create a 'no data' visualization when no real attention data is available."""
    # NOTE: Previously this returned fake hardcoded data (e.g. [[1,20,30],...])
    # which could mislead users. Now it clearly shows no data is available.
    
    type_labels = {
        "heatmap": "Attention Heatmap",
        "token_importance": "Token Importance",
        "attention_flow": "Attention Flow",
        "multi_head": "Multi-Head Attention",
        "layer_comparison": "Layer Comparison",
    }
    
    label = type_labels.get(viz_type, "Attention Visualization")
    
    fig = go.Figure()
    fig.add_annotation(
        text=f"No real attention data available for {label}.<br>"
             "Run a prediction with attention extraction first.",
        xref="paper", yref="paper",
        x=0.5, y=0.5,
        showarrow=False,
        font=dict(size=16, color="gray"),
        align="center"
    )
    fig.update_layout(
        title=f"{label} — No Data",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        plot_bgcolor="white"
    )
    
    return fig


def create_no_data_placeholder(viz_type):
    """Create a placeholder when no attention data is available."""
    fig = go.Figure()
    fig.update_layout(
        title=f"{viz_type.replace('_', ' ').title() if viz_type else 'Attention'} Analysis",
        annotations=[{
            'x': 0.5, 'y': 0.5, 
            'text': "Run model prediction to generate attention data<br>Then use the 'Advanced Analysis' button for detailed visualization",
            'showarrow': False, 'xref': 'paper', 'yref': 'paper',
            'font': {'size': 16, 'color': '#666'},
            'xanchor': 'center', 'yanchor': 'middle'
        }],
        xaxis={'visible': False},
        yaxis={'visible': False},
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)'
    )
    return fig


def create_advanced_analysis_content(analysis_type: str, analysis_result: dict, 
                                   model_id: str, question: str):
    """Create content for advanced analysis results."""
    
    # Analysis type info
    type_info_map = {
        'statistical': {
            'icon': 'fas fa-chart-bar',
            'color': 'info',
            'title': 'Statistical Analysis',
            'description': 'Comprehensive statistical metrics and distribution analysis'
        },
        'attention_flow': {
            'icon': 'fas fa-stream',
            'color': 'success',
            'title': 'Attention Flow Analysis',
            'description': 'Analysis of attention flow between text tokens and image regions'
        },
        'layer_comparison': {
            'icon': 'fas fa-layer-group',
            'color': 'warning',
            'title': 'Layer Comparison Analysis',
            'description': 'Comparison of attention patterns across model layers'
        },
        'multi_head': {
            'icon': 'fas fa-sitemap',
            'color': 'danger',
            'title': 'Multi-Head Analysis',
            'description': 'Analysis of attention patterns across different attention heads'
        }
    }
    
    type_info = type_info_map.get(analysis_type, {
        'icon': 'fas fa-brain',
        'color': 'primary',
        'title': 'Advanced Analysis',
        'description': 'Advanced model analysis results'
    })
    
    # Check if this is a cross-attention explorer that needs hoverable tokens
    is_cross_attention_explorer = analysis_type in ['cross_attention_explorer', 'cross_attention_explorer_text']
    raw_data = analysis_result.get('raw_data', {})
    text_tokens = raw_data.get('text_tokens') or raw_data.get('all_tokens')
    
    # For cross-attention explorers, prefer the detailed description from the analysis result
    if is_cross_attention_explorer and 'description' in analysis_result:
        header_description = analysis_result.get('description') or type_info['description']
    else:
        header_description = type_info['description']
    
    # Create question token display if this is a cross-attention explorer
    question_tokens_display = None
    if is_cross_attention_explorer and text_tokens:
        token_spans = []
        for idx, token in enumerate(text_tokens):
            token_spans.append(
                html.Span(
                    token,
                    id=f"token-span-{analysis_type}-{idx}",
                    className="token-span",
                    style={
                        "padding": "4px 8px",
                        "margin": "2px",
                        "borderRadius": "4px",
                        # All tokens in plain black text on white background
                        "backgroundColor": "#ffffff",
                        "color": "black",
                        "cursor": "pointer",
                        "display": "inline-block",
                        "transition": "all 0.2s",
                        "border": "1px solid transparent",
                        "fontWeight": "normal"
                    },
                    n_clicks=0
                )
            )
            token_spans.append(" ")  # Add space between tokens
        
        question_tokens_display = html.Div([
            html.P([
                html.Strong("Your Question: "),
            ], className="mb-2"),
            html.Div(
                token_spans,
                id=f"token-container-{analysis_type}",
                style={
                    "fontSize": "16px", 
                    "lineHeight": "2", 
                    "marginTop": "5px",
                    "marginBottom": "10px",
                    "wordBreak": "break-word",
                    "padding": "10px",
                    "backgroundColor": "#ffffff",
                    "borderRadius": "4px",
                    "border": "1px solid #dee2e6"
                }
            ),
            html.P("Click on any token above to see its attention pattern", 
                  className="text-muted small mb-0")
        ], style={"marginTop": "15px"})
    
    content = [
        # Analysis type header
        dbc.Alert([
            html.Div([
                html.I(className=f"{type_info['icon']} fa-2x me-3"),
                html.Div([
                    html.H5(type_info['title'], className="mb-2"),
                    # Use the detailed description for cross-attention explorers so the
                    # question tokens appear directly beneath this paragraph
                    html.P(header_description, className="mb-0 small"),
                    question_tokens_display if question_tokens_display else None
                ], style={"flex": "1"})
            ], className="d-flex align-items-start")
        ], color=type_info['color'], className="mb-4"),
        
        # Model and question info
        dbc.Card([
            dbc.CardBody([
                html.H6("Analysis Context", className="mb-3"),
                html.P([html.Strong("Model: "), model_id], className="mb-2"),
                html.P([html.Strong("Question: "), question], className="mb-0")
            ])
        ], className="mb-4", color="light"),
    ]
    
    # Add metrics if available
    if analysis_result.get('metrics'):
        metrics = analysis_result['metrics']
        metric_cards = []
        
        # Create metric cards for key metrics
        key_metrics = [
            ('attention_mean', 'Average Attention', 'fas fa-chart-line'),
            ('attention_entropy', 'Attention Entropy', 'fas fa-random'),
            ('attention_gini', 'Concentration', 'fas fa-bullseye'),
            ('attention_sparsity', 'Sparsity', 'fas fa-th-large')
        ]
        
        for metric_key, metric_label, icon in key_metrics:
            if metric_key in metrics:
                value = metrics[metric_key]
                display_value = f"{value:.3f}" if isinstance(value, float) else str(value)
                
                metric_cards.append(
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.Div([
                                    html.I(className=f"{icon} fa-2x text-muted mb-2"),
                                    html.H4(display_value, className="text-primary"),
                                    html.P(metric_label, className="mb-0 small text-muted")
                                ], className="text-center")
                            ])
                        ])
                    ], width=3)
                )
        
        if metric_cards:
            content.append(
                html.Div([
                    html.H5("Key Metrics", className="mb-3"),
                    dbc.Row(metric_cards)
                ], className="mb-4")
            )
    
    # Add visualization if available
    if analysis_result.get('visualization_data'):
        try:
            # Convert visualization data back to plotly figure
            fig_dict = analysis_result['visualization_data']
            fig = go.Figure(fig_dict)
            
            if is_cross_attention_explorer and text_tokens:
                # Store for hover tracking
                graph_id = f"explorer-graph-{analysis_type}"
                store_id = f"explorer-store-{analysis_type}"
                
                content.append(
                    html.Div([
                        html.H5("Analysis Visualization", className="mb-3"),
                        dcc.Store(id=store_id, data={"selected_token_idx": 0, "figure_data": fig_dict, "num_tokens": len(text_tokens)}),
                        dcc.Graph(
                            id=graph_id,
                            figure=fig,
                            config={
                                "displayModeBar": True,
                                "toImageButtonOptions": {"format": "png", "filename": f"{analysis_type}_analysis"}
                            }
                        )
                    ], className="mb-4")
                )
            else:
                # Regular visualization without hover
                content.append(
                    html.Div([
                        html.H5("Analysis Visualization", className="mb-3"),
                        dcc.Graph(
                            figure=fig,
                            config={
                                "displayModeBar": True,
                                "toImageButtonOptions": {"format": "png", "filename": f"{analysis_type}_analysis"}
                            }
                        )
                    ], className="mb-4")
                )
        except Exception as e:
            logger.error(f"Error creating visualization: {e}")
            content.append(
                dbc.Alert(f"Error creating visualization: {str(e)}", color="warning", className="mb-4")
            )
    
    # Add insights if available
    if analysis_result.get('insights'):
        insights = analysis_result['insights']
        insight_items = []
        
        for insight in insights:
            insight_items.append(
                dbc.ListGroupItem([
                    html.Div([
                        html.I(className="fas fa-lightbulb text-warning me-2"),
                        html.Span(insight)
                    ])
                ])
            )
        
        content.append(
            html.Div([
                html.H5("Analysis Insights", className="mb-3"),
                dbc.ListGroup(insight_items, flush=True)
            ], className="mb-4")
        )
    
    return html.Div(content)


def register_callbacks(app, model_manager=None):
    """Register callbacks for the analysis results component."""
    
    @app.callback(
        [Output("analysis-modal", "is_open"),
         Output("analysis-modal-content", "children")],
        [Input("close-analysis-modal", "n_clicks"),
         Input("basic-analysis-tab", "n_clicks"),
         Input("statistical-analysis-tab", "n_clicks"),
         Input("flow-analysis-tab", "n_clicks"),
         Input("layer-analysis-tab", "n_clicks"),
         Input("multihead-analysis-tab", "n_clicks")],
        [State("model-dropdown", "value"),
         State("data-source-dropdown", "value"),
         State("current-image-data", "data"),
         State("question-input", "value"),
         State("dataset-dropdown", "value"),
         State("dataset-sample-input", "value"),
         State("current-attention-data", "data"),
         State("analysis-modal", "is_open")],
        prevent_initial_call=True
    )
    def handle_analysis_modal(close_clicks, basic_clicks, stat_clicks, 
                            flow_clicks, layer_clicks, head_clicks, model_id, data_source, 
                            image_data, question, dataset_name, sample_id, attention_data, is_open):
        """Handle opening and closing the analysis modal with proper analysis."""
        ctx = dash.callback_context
        if not ctx.triggered:
            return False, ""
        
        trigger_id = ctx.triggered[0]["prop_id"].split(".")[0]
        
        # Close modal
        if trigger_id == "close-analysis-modal":
            return False, ""
        
        # Determine analysis type
        analysis_type_map = {
            "basic-analysis-tab": "basic",
            "statistical-analysis-tab": "statistical",
            "flow-analysis-tab": "attention_flow",
            "layer-analysis-tab": "layer_comparison",
            "multihead-analysis-tab": "multi_head"
        }
        
        analysis_type = analysis_type_map.get(trigger_id, "basic")
        
        # Open modal and run analysis
        if trigger_id in analysis_type_map:
            # Validation
            if not model_id:
                error_content = dbc.Alert("Please select a model first.", color="warning")
                return True, error_content
            
            if not image_data or not question.strip():
                error_content = dbc.Alert("Please ensure you have an image loaded and a question entered.", color="warning")
                return True, error_content
            
            try:
                # Use the passed global model_manager or fallback 
                if model_manager is None:
                    from models import ModelManager
                    current_model_manager = ModelManager()
                else:
                    current_model_manager = model_manager
                
                # Load the selected model
                try:
                    model = current_model_manager.load_model(model_id)
                except Exception as e:
                    error_msg = dbc.Alert([
                        html.I(className="fas fa-exclamation-circle me-2"),
                        f"Failed to load model '{model_id}': {str(e)}"
                    ], color="danger")
                    return False, error_msg
                
                # Convert image data to PIL Image
                import base64
                import io
                from PIL import Image
                
                # Decode base64 image
                image_data_clean = image_data["contents"].split(",")[1]  # Remove data:image/...;base64, prefix
                image_bytes = base64.b64decode(image_data_clean)
                image = Image.open(io.BytesIO(image_bytes))
                
                # Handle different analysis types
                if analysis_type == "basic":
                    # Basic analysis - make prediction and show basic results
                    prediction = model.predict(image, question)
                    
                    prediction_answer = prediction.answer
                    confidence = prediction.confidence
                    processing_time = prediction.processing_time
                    
                    # Create visualization based on type
                    viz_figure = create_no_data_placeholder("heatmap")
                    
                    # Create analysis content
                    modal_content = create_analysis_content(
                        model_id=model_id,
                        question=question,
                        prediction_answer=prediction_answer,
                        confidence=confidence,
                        processing_time=processing_time,
                        viz_type="heatmap",
                        visualization_figure=viz_figure
                    )
                
                else:
                    # Advanced analysis types
                    if not hasattr(model, 'run_advanced_analysis'):
                        error_content = dbc.Alert(f"Model '{model_id}' does not support advanced analysis.", color="warning")
                        return True, error_content
                    
                    if not attention_data:
                        error_content = dbc.Alert("No attention data available. Please run a basic prediction first.", color="warning")
                        return True, error_content
                    
                    try:
                        # Run advanced analysis
                        analysis_result = model.run_advanced_analysis(
                            analysis_type=analysis_type,
                            image=image,
                            question=question
                        )
                        
                        # Create advanced analysis content
                        modal_content = create_advanced_analysis_content(
                            analysis_type=analysis_type,
                            analysis_result=analysis_result,
                            model_id=model_id,
                            question=question
                        )
                        
                    except Exception as e:
                        logger.error(f"Advanced analysis failed: {e}")
                        error_content = dbc.Alert([
                            html.H4("Advanced Analysis Error", className="alert-heading"),
                            html.P(f"An error occurred during advanced analysis: {str(e)}")
                        ], color="danger")
                        return True, error_content
                
                # Store attention data for potential export
                from datetime import datetime
                attention_data = {
                    "model_id": model_id,
                    "question": question,
                    "prediction": prediction_answer,
                    "confidence": confidence,
                    "viz_type": "heatmap",
                    "timestamp": datetime.now().isoformat()
                }
                
                return True, modal_content
                
            except Exception as e:
                logger.error(f"Error during analysis: {e}")
                error_content = dbc.Alert([
                    html.H4("Analysis Error", className="alert-heading"),
                    html.P(f"An error occurred during analysis: {str(e)}")
                ], color="danger")
                
                return True, error_content
        
        return is_open, no_update
    
    @app.callback(
        Output("export-results-btn", "n_clicks"),
        Input("export-results-btn", "n_clicks"),
        State("current-attention-data", "data"),
        prevent_initial_call=True
    )
    def export_analysis_results(n_clicks, attention_data):
        """Handle exporting analysis results (placeholder for now)."""
        if n_clicks and attention_data:
            logger.info(f"Export requested for analysis: {attention_data}")
            # TODO: Implement actual export functionality
        return 0
    
    # Helper function to create token click callback for an explorer type
    def _create_explorer_callback(explorer_type):
        """Create a callback handler for token clicks in cross-attention explorer."""
        inputs = [Input(f"token-span-{explorer_type}-{i}", "n_clicks") for i in range(20)]
        
        @app.callback(
            [
                Output(f"explorer-graph-{explorer_type}", "figure"),
                Output(f"explorer-store-{explorer_type}", "data"),
            ],
            inputs,
            State(f"explorer-store-{explorer_type}", "data"),
            prevent_initial_call=True
        )
        def update_explorer_on_token_click(*args):
            ctx = dash.callback_context
            if not ctx.triggered:
                return dash.no_update, dash.no_update
            
            # Find which token was clicked
            trigger_id = ctx.triggered[0]['prop_id']
            token_idx = None
            for i in range(20):
                if f"token-span-{explorer_type}-{i}" in trigger_id:
                    token_idx = i
                    break
            
            if token_idx is None:
                return dash.no_update, dash.no_update
            
            # Get store data (last argument is the State)
            store_data = args[-1] if args else None
            if not store_data or not store_data.get('figure_data'):
                return dash.no_update, dash.no_update
            
            figure_data = store_data['figure_data']
            fig = go.Figure(figure_data)
            
            # Update visibility: each token has 2 traces (heatmap + bar)
            visibility = [False] * len(fig.data)
            showscale_array = [False] * len(fig.data)
            
            # Set selected token's traces to visible
            if token_idx * 2 < len(fig.data):
                visibility[token_idx * 2] = True  # Heatmap
                showscale_array[token_idx * 2] = True
            if token_idx * 2 + 1 < len(fig.data):
                visibility[token_idx * 2 + 1] = True  # Bar chart
            
            # Update all traces
            for i, trace in enumerate(fig.data):
                trace.visible = visibility[i]
                if hasattr(trace, 'showscale') and i < len(showscale_array):
                    trace.showscale = showscale_array[i]
            
            # Update store
            store_data = store_data.copy()  # Create a copy to avoid mutation issues
            store_data['selected_token_idx'] = token_idx
            
            return fig, store_data
        
        return update_explorer_on_token_click
    
    # Register callbacks for both explorer types
    _create_explorer_callback('cross_attention_explorer')
    _create_explorer_callback('cross_attention_explorer_text')





