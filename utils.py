"""
Utility functions for video watermarking system
Additional helper functions for advanced operations
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from skimage.metrics import structural_similarity as ssim
import os


def calculate_psnr(original, watermarked):
    """
    Calculate Peak Signal-to-Noise Ratio between two images
    
    Args:
        original: Original image
        watermarked: Watermarked image
        
    Returns:
        psnr_value: PSNR in dB
    """
    mse = np.mean((original.astype(np.float64) - watermarked.astype(np.float64)) ** 2)
    if mse == 0:
        return float('inf')
    
    max_pixel = 255.0
    psnr_value = 20 * np.log10(max_pixel / np.sqrt(mse))
    return psnr_value


def calculate_ssim(original, watermarked):
    """
    Calculate Structural Similarity Index between two images
    
    Args:
        original: Original image
        watermarked: Watermarked image
        
    Returns:
        ssim_value: SSIM value
    """
    if len(original.shape) == 3:
        # Convert to grayscale for SSIM calculation
        original_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        watermarked_gray = cv2.cvtColor(watermarked, cv2.COLOR_BGR2GRAY)
    else:
        original_gray = original
        watermarked_gray = watermarked
    
    ssim_value = ssim(original_gray, watermarked_gray, data_range=255)
    return ssim_value


def create_text_watermark(text, size=(64, 64), font_scale=0.5):
    """
    Create a text-based binary watermark
    
    Args:
        text: Text to embed
        size: Watermark size
        font_scale: Font scale factor
        
    Returns:
        watermark: Binary watermark array
    """
    watermark = np.zeros(size, dtype=np.uint8)
    
    # Calculate text size and position
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_size = cv2.getTextSize(text, font, font_scale, 1)[0]
    
    # Center the text
    text_x = (size[1] - text_size[0]) // 2
    text_y = (size[0] + text_size[1]) // 2
    
    # Create temporary image for text rendering
    temp_img = np.zeros((size[0], size[1], 3), dtype=np.uint8)
    cv2.putText(temp_img, text, (text_x, text_y), font, font_scale, (255, 255, 255), 1)
    
    # Convert to binary watermark
    watermark = cv2.cvtColor(temp_img, cv2.COLOR_BGR2GRAY)
    watermark = (watermark > 127).astype(np.uint8)
    
    return watermark


def create_logo_watermark(logo_path, size=(64, 64)):
    """
    Create watermark from logo image
    
    Args:
        logo_path: Path to logo image
        size: Target watermark size
        
    Returns:
        watermark: Binary watermark array
    """
    if not os.path.exists(logo_path):
        print(f"Logo file not found: {logo_path}")
        return create_sample_pattern_watermark(size)
    
    # Load and resize logo
    logo = cv2.imread(logo_path, cv2.IMREAD_GRAYSCALE)
    logo = cv2.resize(logo, size)
    
    # Convert to binary
    _, watermark = cv2.threshold(logo, 127, 1, cv2.THRESH_BINARY)
    
    return watermark


def create_sample_pattern_watermark(size=(64, 64)):
    """
    Create a sample pattern watermark
    
    Args:
        size: Watermark size
        
    Returns:
        watermark: Binary watermark array
    """
    watermark = np.zeros(size, dtype=np.uint8)
    
    center_x, center_y = size[0] // 2, size[1] // 2
    
    # Create concentric circles pattern
    for i in range(size[0]):
        for j in range(size[1]):
            distance = np.sqrt((i - center_x)**2 + (j - center_y)**2)
            if distance % 8 < 4:  # Create ring pattern
                watermark[i, j] = 1
    
    # Add cross pattern
    watermark[center_x-2:center_x+3, :] = 1
    watermark[:, center_y-2:center_y+3] = 1
    
    return watermark


def analyze_video_properties(video_path):
    """
    Analyze comprehensive video properties
    
    Args:
        video_path: Path to video file
        
    Returns:
        properties: Dictionary of video properties
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        return None
    
    properties = {
        'fps': cap.get(cv2.CAP_PROP_FPS),
        'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'duration': cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS),
        'codec': int(cap.get(cv2.CAP_PROP_FOURCC)),
        'bitrate': cap.get(cv2.CAP_PROP_BITRATE) if hasattr(cv2, 'CAP_PROP_BITRATE') else 'N/A'
    }
    
    # Calculate file size
    if os.path.exists(video_path):
        properties['file_size_mb'] = os.path.getsize(video_path) / (1024 * 1024)
    
    # Sample frames for quality analysis
    frame_qualities = []
    sample_frames = min(10, properties['frame_count'])
    
    for i in range(0, properties['frame_count'], properties['frame_count'] // sample_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if ret:
            # Calculate frame quality metrics
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            laplacian_var = cv2.Laplacian(gray_frame, cv2.CV_64F).var()
            frame_qualities.append(laplacian_var)
    
    properties['average_sharpness'] = np.mean(frame_qualities) if frame_qualities else 0
    properties['sharpness_std'] = np.std(frame_qualities) if frame_qualities else 0
    
    cap.release()
    return properties


def create_advanced_attacks():
    """
    Create additional advanced attack functions
    
    Returns:
        attack_functions: Dictionary of attack functions
    """
    
    def histogram_equalization_attack(frame):
        """Apply histogram equalization"""
        yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
        yuv[:,:,0] = cv2.equalizeHist(yuv[:,:,0])
        return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
    
    def median_filter_attack(frame, kernel_size=3):
        """Apply median filtering"""
        return cv2.medianBlur(frame, kernel_size)
    
    def sharpening_attack(frame):
        """Apply sharpening filter"""
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        return cv2.filter2D(frame, -1, kernel)
    
    def gamma_correction_attack(frame, gamma=1.5):
        """Apply gamma correction"""
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255
                         for i in np.arange(0, 256)]).astype("uint8")
        return cv2.LUT(frame, table)
    
    def cropping_attack(frame, crop_ratio=0.1):
        """Apply cropping attack"""
        h, w = frame.shape[:2]
        crop_h, crop_w = int(h * crop_ratio), int(w * crop_ratio)
        cropped = frame[crop_h:h-crop_h, crop_w:w-crop_w]
        return cv2.resize(cropped, (w, h))
    
    return {
        'histogram_equalization': histogram_equalization_attack,
        'median_filter': median_filter_attack,
        'sharpening': sharpening_attack,
        'gamma_correction': gamma_correction_attack,
        'cropping': cropping_attack
    }


def visualize_frequency_domain(image, title="Frequency Domain"):
    """
    Visualize frequency domain representation
    
    Args:
        image: Input image
        title: Plot title
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Compute FFT
    f_transform = np.fft.fft2(image)
    f_shift = np.fft.fftshift(f_transform)
    magnitude_spectrum = 20 * np.log(np.abs(f_shift) + 1)
    
    plt.figure(figsize=(12, 4))
    
    plt.subplot(131)
    plt.imshow(image, cmap='gray')
    plt.title('Original Image')
    plt.axis('off')
    
    plt.subplot(132)
    plt.imshow(magnitude_spectrum, cmap='gray')
    plt.title('Magnitude Spectrum')
    plt.axis('off')
    
    plt.subplot(133)
    plt.imshow(np.log(np.abs(f_shift) + 1), cmap='hot')
    plt.title('Log Magnitude')
    plt.axis('off')
    
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


def batch_process_videos(video_dir, watermark, output_dir, watermark_system):
    """
    Process multiple videos in batch
    
    Args:
        video_dir: Directory containing videos
        watermark: Watermark to embed
        output_dir: Output directory
        watermark_system: VideoWatermarkSystem instance
        
    Returns:
        results: Batch processing results
    """
    os.makedirs(output_dir, exist_ok=True)
    
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv']
    video_files = []
    
    for ext in video_extensions:
        video_files.extend([f for f in os.listdir(video_dir) if f.lower().endswith(ext)])
    
    results = {}
    
    for video_file in video_files:
        input_path = os.path.join(video_dir, video_file)
        output_path = os.path.join(output_dir, f"watermarked_{video_file}")
        
        try:
            print(f"Processing: {video_file}")
            embedding_report = watermark_system.embed_watermark_video(
                input_path, watermark, output_path
            )
            results[video_file] = {
                'status': 'success',
                'embedding_report': embedding_report
            }
        except Exception as e:
            print(f"Error processing {video_file}: {e}")
            results[video_file] = {
                'status': 'error',
                'error': str(e)
            }
    
    return results


def create_watermark_strength_analysis(video_path, watermark, alphas=[0.05, 0.1, 0.15, 0.2]):
    """
    Analyze the effect of different watermark strengths
    
    Args:
        video_path: Input video path
        watermark: Watermark to embed
        alphas: List of alpha values to test
        
    Returns:
        analysis_results: Results for different alpha values
    """
    from video_watermark_system import VideoWatermarkSystem
    
    results = {}
    
    for alpha in alphas:
        print(f"Testing alpha = {alpha}")
        
        # Create system with specific alpha
        system = VideoWatermarkSystem(alpha=alpha)
        
        # Embed watermark
        output_path = f"temp_watermarked_alpha_{alpha}.mp4"
        embedding_report = system.embed_watermark_video(video_path, watermark, output_path)
        
        # Extract watermark
        extracted_wm, extraction_report = system.extract_watermark_video(
            output_path, watermark.shape, video_path
        )
        
        # Calculate quality metrics
        cap_orig = cv2.VideoCapture(video_path)
        cap_wm = cv2.VideoCapture(output_path)
        
        psnr_values = []
        ssim_values = []
        
        # Sample a few frames for quality analysis
        for frame_idx in range(0, min(50, embedding_report['total_frames']), 10):
            cap_orig.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            cap_wm.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            
            ret1, orig_frame = cap_orig.read()
            ret2, wm_frame = cap_wm.read()
            
            if ret1 and ret2:
                psnr_val = calculate_psnr(orig_frame, wm_frame)
                ssim_val = calculate_ssim(orig_frame, wm_frame)
                
                psnr_values.append(psnr_val)
                ssim_values.append(ssim_val)
        
        cap_orig.release()
        cap_wm.release()
        
        # Calculate watermark similarity
        correlation = np.corrcoef(watermark.flatten(), extracted_wm.flatten())[0, 1]
        
        results[alpha] = {
            'psnr': np.mean(psnr_values) if psnr_values else 0,
            'ssim': np.mean(ssim_values) if ssim_values else 0,
            'watermark_correlation': correlation if not np.isnan(correlation) else 0,
            'extraction_confidence': extraction_report['average_confidence']
        }
        
        # Clean up temporary file
        if os.path.exists(output_path):
            os.remove(output_path)
    
    return results


if __name__ == "__main__":
    # Test utility functions
    print("Video Watermarking Utilities")
    
    # Create sample watermarks
    text_wm = create_text_watermark("TEST", (64, 64))
    pattern_wm = create_sample_pattern_watermark((64, 64))
    
    print(f"Text watermark shape: {text_wm.shape}")
    print(f"Pattern watermark shape: {pattern_wm.shape}")
    
    # Test advanced attacks
    attacks = create_advanced_attacks()
    print(f"Available advanced attacks: {list(attacks.keys())}")
