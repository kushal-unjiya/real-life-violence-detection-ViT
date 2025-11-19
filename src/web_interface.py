#!/usr/bin/env python3
"""
Violence Detection Web Interface
==============================
A simple web interface using Gradio for testing violence detection on videos.

Install requirements:
    pip install gradio

Usage:
    python web_interface.py
"""

import os
import sys
import tempfile
import gradio as gr
from pathlib import Path

# Add src to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from inference import VideoInference


class ViolenceDetectionApp:
    """Web application for violence detection"""
    
    def __init__(self):
        """Initialize the web app"""
        try:
            print("🌐 Initializing Violence Detection Web Interface...")
            self.detector = VideoInference()
            print("✅ Model loaded successfully!")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            self.detector = None
    
    def predict_video(self, video_file):
        """
        Predict violence in uploaded video
        
        Args:
            video_file: Gradio file upload object
            
        Returns:
            tuple: (result_text, confidence_plot)
        """
        if self.detector is None:
            return "❌ Model not loaded. Please check the model files.", None
        
        if video_file is None:
            return "❌ Please upload a video file.", None
        
        try:
            # Get the uploaded file path
            video_path = video_file.name
            
            print(f"🎬 Processing uploaded video: {os.path.basename(video_path)}")
            
            # Run inference
            result = self.detector.predict(video_path, show_confidence=False)
            
            # Format results
            result_text = self._format_results(result)
            
            # Create confidence plot data
            plot_data = self._create_plot_data(result)
            
            return result_text, plot_data
            
        except Exception as e:
            error_msg = f"❌ Error processing video: {str(e)}"
            print(error_msg)
            return error_msg, None
    
    def _format_results(self, result):
        """Format prediction results for display"""
        
        video_name = os.path.basename(result['video_path'])
        prediction = result['predicted_class']
        confidence = result['confidence']
        is_violent = result['is_violent']
        
        # Main result
        if is_violent:
            status_emoji = "🚨"
            status_text = "VIOLENCE DETECTED"
            risk_level = self._get_risk_level(confidence)
        else:
            status_emoji = "✅"
            status_text = "NO VIOLENCE DETECTED"
            risk_level = "SAFE"
        
        # Format output
        output = f"""
# {status_emoji} {status_text}

**📁 Video:** {video_name}
**🎯 Prediction:** {prediction}
**📊 Confidence:** {confidence:.1%}
**⚠️ Risk Level:** {risk_level}

## 📈 Detailed Probabilities:
- 🟢 **NonViolence:** {result['all_probabilities']['NonViolence']:.1%}
- 🔴 **Violence:** {result['all_probabilities']['Violence']:.1%}

## 📋 Interpretation:
"""
        
        if is_violent:
            if confidence > 0.8:
                output += "🚨 **HIGH CONFIDENCE** - Strong indicators of violence detected."
            elif confidence > 0.6:
                output += "⚠️ **MEDIUM CONFIDENCE** - Some indicators of violence detected."
            else:
                output += "⚡ **LOW CONFIDENCE** - Weak indicators of violence detected."
        else:
            output += "✅ **SAFE CONTENT** - No significant indicators of violence detected."
        
        return output
    
    def _get_risk_level(self, confidence):
        """Get risk level based on confidence"""
        if confidence > 0.8:
            return "🚨 HIGH"
        elif confidence > 0.6:
            return "⚠️ MEDIUM" 
        else:
            return "⚡ LOW"
    
    def _create_plot_data(self, result):
        """Create data for confidence plot"""
        import matplotlib.pyplot as plt
        import numpy as np
        
        # Create a simple bar plot
        classes = ['NonViolence', 'Violence']
        probabilities = [
            result['all_probabilities']['NonViolence'],
            result['all_probabilities']['Violence']
        ]
        colors = ['green', 'red']
        
        fig, ax = plt.subplots(figsize=(8, 6))
        bars = ax.bar(classes, probabilities, color=colors, alpha=0.7)
        
        # Customize plot
        ax.set_ylabel('Probability')
        ax.set_title('Violence Detection Confidence Scores')
        ax.set_ylim(0, 1)
        
        # Add percentage labels on bars
        for bar, prob in zip(bars, probabilities):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{prob:.1%}', ha='center', va='bottom', fontweight='bold')
        
        # Add grid
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        return fig


def create_interface():
    """Create Gradio interface"""
    
    app = ViolenceDetectionApp()
    
    # Define interface
    with gr.Blocks(
        title="Violence Detection System",
        theme=gr.themes.Soft(),
        css="""
        .gradio-container {
            font-family: 'Arial', sans-serif;
        }
        .main-header {
            text-align: center;
            padding: 20px;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            color: white;
            border-radius: 10px;
            margin-bottom: 20px;
        }
        """
    ) as demo:
        
        # Header
        with gr.Row():
            gr.HTML("""
            <div class="main-header">
                <h1>🎬 Real-Life Violence Detection System</h1>
                <p>Upload a video to analyze for violent content using AI</p>
            </div>
            """)
        
        with gr.Row():
            with gr.Column(scale=1):
                # Input section
                gr.Markdown("## 📤 Upload Video")
                video_input = gr.Video(
                    label="Select Video File",
                    height=300,
                    format="mp4"
                )
                
                predict_btn = gr.Button(
                    "🔍 Analyze Video",
                    variant="primary",
                    size="lg"
                )
                
                # Instructions
                gr.Markdown("""
                ### 📋 Instructions:
                1. Upload a video file (MP4, AVI, MOV, etc.)
                2. Click "Analyze Video" to start detection
                3. View results and confidence scores
                
                ### ⚠️ Note:
                - Supported formats: MP4, AVI, MOV, MKV, WMV
                - Maximum file size: 200MB
                - Processing time depends on video length
                """)
            
            with gr.Column(scale=2):
                # Output section
                gr.Markdown("## 📊 Analysis Results")
                
                with gr.Row():
                    result_output = gr.Markdown(
                        value="Upload a video and click 'Analyze Video' to see results.",
                        label="Detection Results"
                    )
                
                with gr.Row():
                    confidence_plot = gr.Plot(
                        label="Confidence Scores",
                        visible=False
                    )
        
        # Event handlers
        predict_btn.click(
            fn=app.predict_video,
            inputs=[video_input],
            outputs=[result_output, confidence_plot],
            show_progress=True
        )
        
        # Update plot visibility when results are generated
        def update_plot_visibility(plot):
            return gr.update(visible=plot is not None)
        
        confidence_plot.change(
            fn=update_plot_visibility,
            inputs=[confidence_plot],
            outputs=[confidence_plot]
        )
    
    return demo


def main():
    """Main function to launch the web interface"""
    print("🌐 Starting Violence Detection Web Interface...")
    
    try:
        # Create and launch interface
        demo = create_interface()
        
        print("✅ Interface ready!")
        print("🚀 Launching web interface...")
        
        # Launch with options
        demo.launch(
            server_name="127.0.0.1",  # Local access only
            server_port=7860,
            share=False,  # Set to True if you want to share publicly
            debug=False,
            show_error=True
        )
        
    except Exception as e:
        print(f"❌ Error launching interface: {e}")
        print("💡 Make sure you have Gradio installed: pip install gradio")


if __name__ == "__main__":
    main()
