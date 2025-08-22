# Video Watermarking System - Usage Guide

## 🚀 Quick Start

### 1. Installation
```bash
cd VideoWatermark
pip install -r requirements.txt
```

### 2. Basic Test (Recommended First Step)
```bash
python test_basic.py
```
This will verify that all components are working correctly.

### 3. Run Full Demo
```bash
python demo.py
```
Or use the platform-specific scripts:
- Windows: `run_demo.bat`
- Linux/Mac: `./run_demo.sh`

## 📋 Demo Options

When you run the demo, you'll see:
```
Video Watermarking System Demo
Choose an option:
1. Run complete demo with sample video
2. Use your own video file
```

### Option 1: Sample Video Demo
- Creates a synthetic video with moving objects
- Perfect for testing and demonstration
- Shows all features including motion analysis

### Option 2: Your Own Video
- Use any MP4, AVI, MOV, or MKV video
- Recommended: 5-30 seconds duration
- Resolution: 480p-1080p works best

## 🎯 What the Demo Does

### Step 1: Video Analysis
- Analyzes motion between frames
- Selects optimal frames for watermarking
- Creates motion visualization

### Step 2: Watermark Embedding
- Embeds binary watermark using DWT-DCT-SVD
- Processes selected frames only
- Maintains video quality

### Step 3: Attack Simulation
- **Compression**: Reduces video quality
- **Scaling**: Changes resolution
- **Noise**: Adds Gaussian noise
- **Rotation**: Applies geometric transformation
- **Frame Rate**: Modifies temporal properties

### Step 4: Watermark Extraction
- Extracts watermarks from all attacked videos
- Uses both blind and non-blind extraction
- Calculates confidence scores

### Step 5: Robustness Evaluation
- Calculates multiple metrics (BER, NCC, PSNR, Correlation)
- Creates comparison visualizations
- Generates comprehensive report

## 📊 Understanding the Results

### Generated Files
```
demo_results/
├── sample_video.mp4              # Original/input video
├── watermarked_video.mp4         # Video with embedded watermark
├── attacks/                      # Attacked videos
│   ├── compressed.mp4
│   ├── scaled.mp4
│   ├── noise.mp4
│   ├── rotated.mp4
│   └── framerate.mp4
├── visualizations/               # Analysis plots
│   ├── original_watermark.png
│   ├── motion_analysis.png
│   ├── watermark_comparison.png
│   └── robustness_comparison.png
└── comprehensive_report.json     # Detailed results
```

### Key Metrics Explained

1. **Robustness Score (0-1)**: Overall performance metric
   - > 0.8: Excellent robustness
   - 0.6-0.8: Good robustness
   - 0.4-0.6: Moderate robustness
   - < 0.4: Poor robustness

2. **Bit Error Rate (BER)**: Percentage of incorrect bits
   - Lower is better
   - < 10%: Excellent
   - 10-25%: Good
   - > 25%: Poor

3. **Correlation**: Statistical similarity to original watermark
   - Closer to 1.0 is better
   - > 0.7: Strong correlation
   - 0.4-0.7: Moderate correlation
   - < 0.4: Weak correlation

## 🔧 Advanced Usage

### Custom Watermark
```python
from video_watermark_system import VideoWatermarkSystem
from utils import create_text_watermark

# Create text watermark
watermark = create_text_watermark("COPYRIGHT", (64, 64))

# Or load from image
watermark = create_logo_watermark("logo.png", (64, 64))
```

### Parameter Tuning
```python
# High robustness (more visible)
system = VideoWatermarkSystem(alpha=0.15, motion_threshold=25.0)

# High imperceptibility (less robust)
system = VideoWatermarkSystem(alpha=0.05, motion_threshold=35.0)

# Balanced (recommended)
system = VideoWatermarkSystem(alpha=0.1, motion_threshold=30.0)
```

### Batch Processing
```python
from utils import batch_process_videos

results = batch_process_videos(
    video_dir="input_videos/",
    watermark=watermark,
    output_dir="watermarked_videos/",
    watermark_system=system
)
```

## 🎓 For Academic Presentation

### Key Points to Highlight

1. **Technical Innovation**
   - Motion-based frame selection (novel approach)
   - DWT-DCT-SVD hybrid embedding
   - Comprehensive attack simulation

2. **Quantitative Results**
   - Multiple evaluation metrics
   - Statistical analysis
   - Robustness comparison tables

3. **Professional Implementation**
   - Modular, well-documented code
   - Comprehensive testing
   - Automated demonstration

### Demo Presentation Flow

1. **Introduction** (2 min)
   - Problem statement
   - Technical approach overview

2. **Live Demo** (5 min)
   - Run `python demo.py`
   - Show motion analysis
   - Display attack results

3. **Results Analysis** (3 min)
   - Explain robustness metrics
   - Compare with other methods
   - Discuss trade-offs

4. **Technical Deep Dive** (5 min)
   - Code walkthrough
   - Algorithm explanation
   - Implementation challenges

## 🐛 Troubleshooting

### Common Issues

1. **FFmpeg not found**
   ```bash
   # Windows (using chocolatey)
   choco install ffmpeg
   
   # Ubuntu/Debian
   sudo apt install ffmpeg
   
   # macOS (using homebrew)
   brew install ffmpeg
   ```

2. **Memory issues with large videos**
   - Use smaller videos (< 30 seconds)
   - Increase `frame_skip` parameter
   - Reduce watermark size

3. **Poor extraction results**
   - Increase `alpha` parameter
   - Check video quality
   - Verify attack parameters

### Performance Tips

- Use videos with moderate motion for best results
- Keep watermark size reasonable (32x32 to 128x128)
- Process shorter videos for faster results
- Use frame skipping for efficiency

## 📞 Support

For issues or questions:
1. Check the comprehensive documentation in README.md
2. Review the test results from `test_basic.py`
3. Examine the generated report JSON for detailed metrics
4. Modify parameters based on your specific requirements

## 🎯 Expected Faculty Questions & Answers

**Q: Why motion-based selection?**
A: Static frames offer poor imperceptibility, while high-motion frames reduce robustness. Our approach finds the optimal balance.

**Q: How does it compare to existing methods?**
A: Our hybrid DWT-DCT-SVD approach combines the benefits of multiple transform domains, while motion analysis is rarely used in student projects.

**Q: What's the computational complexity?**
A: O(N log N) for transforms, O(MN) for SVD, where N is frame size and M is number of processed frames.

**Q: Can it handle real-time applications?**
A: Current implementation is designed for offline processing. Real-time would require GPU acceleration and optimized algorithms.
