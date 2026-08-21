# CNN Image Classifier — Interactive Visualizer

An interactive React app that classifies uploaded images using a pretrained Vision Transformer (ViT) model, with an animated visualization of how a CNN pipeline processes an image layer by layer.

## Features
- Drag-and-drop or upload any image
- Real-time image classification via Hugging Face Inference API (google/vit-base-patch16-224)
- Animated CNN pipeline visualization (Input → Conv2D → ReLU → Pooling → Flatten → Dense → Output)
- Confidence score display with top prediction + alternative possibilities
- Clean, modern dark-themed UI

## Tech Stack
- React 19 + Vite
- Hugging Face Inference API (Vision Transformer model)
- Custom CSS animations

## How to Run
\`\`\`bash
npm install
npm run dev
\`\`\`
Add your Hugging Face API token to a `.env` file:
\`\`\`
VITE_HF_TOKEN=your_token_here
\`\`\`

## Author
**Ratul** — CSE Student, Chittagong Independent University