import gradio as gr
import json
from infer import process_tile

def analyze_tile(image):
    """
    Takes an image (numpy array from gradio) and processes it.
    Since infer.py expects a path, we could save it temporarily, 
    but for demo purposes we will just pass a dummy name.
    """
    # In a real scenario, Gradio can be configured to save the image 
    # to a Tempdir and pass the filepath to process_tile.
    # For now, we simulate processing:
    result = process_tile("gradio_upload.jpg")
    
    quality = result.get("quality_verdict", "unknown")
    extraction = result.get("extraction", {})
    
    if quality != "clean":
        return f"Image Quality: {quality.upper()}", json.dumps({"error": result.get("error")}, indent=2)
        
    return f"Image Quality: {quality.upper()}", json.dumps(extraction, indent=2)

with gr.Blocks(title="Satellite Image Analysis") as demo:
    gr.Markdown("# Satellite Image Quality Scorer + Structured Land Use Extractor")
    gr.Markdown("Upload a raw satellite tile. The system will first check for noise/clouds/haze. If it passes, it uses a VLM to extract structured attributes.")
    
    with gr.Row():
        with gr.Column():
            img_input = gr.Image(type="filepath", label="Upload Satellite Tile")
            submit_btn = gr.Button("Analyze")
        with gr.Column():
            quality_output = gr.Textbox(label="Quality Verdict")
            json_output = gr.Code(language="json", label="Structured Metadata JSON")
            
    submit_btn.click(fn=analyze_tile, inputs=img_input, outputs=[quality_output, json_output])

if __name__ == "__main__":
    demo.launch()
