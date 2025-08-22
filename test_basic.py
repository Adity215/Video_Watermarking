"""
Basic test script for Video Watermarking System
Quick verification of core functionality
"""

import numpy as np
import cv2
import os
from video_watermark_system import VideoWatermarkSystem, create_sample_watermark


def test_watermark_creation():
    """Test watermark creation"""
    print("Testing watermark creation...")
    watermark = create_sample_watermark((32, 32))
    assert watermark.shape == (32, 32)
    assert watermark.dtype == np.uint8
    assert np.all((watermark == 0) | (watermark == 1))
    print("✅ Watermark creation test passed")


def test_system_initialization():
    """Test system initialization"""
    print("Testing system initialization...")
    system = VideoWatermarkSystem(alpha=0.1, motion_threshold=30.0, frame_skip=5)
    assert system.alpha == 0.1
    assert system.motion_threshold == 30.0
    assert system.frame_skip == 5
    print("✅ System initialization test passed")


def test_dwt_dct_svd_operations():
    """Test DWT-DCT-SVD operations on a sample frame"""
    print("Testing DWT-DCT-SVD operations...")
    
    # Create sample frame
    frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
    watermark = create_sample_watermark((16, 16))
    
    system = VideoWatermarkSystem(alpha=0.05)
    
    # Test embedding
    watermarked_frame, embed_info = system.dwt_dct_svd_embed(frame, watermark)
    assert watermarked_frame.shape == frame.shape
    assert 'embedding_strength' in embed_info
    
    # Test extraction
    extracted_wm, confidence = system.dwt_dct_svd_extract(watermarked_frame, watermark.shape, frame)
    assert extracted_wm.shape == watermark.shape
    assert 0 <= confidence <= 1
    
    print("✅ DWT-DCT-SVD operations test passed")


def test_motion_detection():
    """Test motion detection between frames"""
    print("Testing motion detection...")
    
    # Create two similar frames with slight differences
    frame1 = np.ones((100, 100, 3), dtype=np.uint8) * 128
    frame2 = frame1.copy()
    frame2[40:60, 40:60] = 200  # Add a small change
    
    system = VideoWatermarkSystem()
    motion_score = system.detect_motion(frame1, frame2)
    
    assert motion_score >= 0
    print(f"Motion score: {motion_score}")
    print("✅ Motion detection test passed")


def create_minimal_test_video():
    """Create a minimal test video for testing"""
    output_path = "test_video.mp4"
    
    # Create a simple 2-second video
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, 10.0, (160, 120))
    
    for i in range(20):  # 20 frames at 10 fps = 2 seconds
        frame = np.ones((120, 160, 3), dtype=np.uint8) * (100 + i * 5)
        # Add a moving circle
        center = (80 + i * 2, 60)
        cv2.circle(frame, center, 10, (255, 255, 255), -1)
        out.write(frame)
    
    out.release()
    return output_path


def test_video_processing():
    """Test basic video processing functionality"""
    print("Testing video processing...")
    
    # Create test video
    video_path = create_minimal_test_video()
    
    try:
        system = VideoWatermarkSystem(alpha=0.05, frame_skip=2)
        watermark = create_sample_watermark((8, 8))
        
        # Test frame selection
        selected_frames = system.select_optimal_frames(video_path, max_frames=5)
        assert len(selected_frames) > 0
        print(f"Selected {len(selected_frames)} frames for watermarking")
        
        print("✅ Video processing test passed")
        
    finally:
        # Clean up
        if os.path.exists(video_path):
            os.remove(video_path)


def run_all_tests():
    """Run all basic tests"""
    print("="*50)
    print("RUNNING BASIC FUNCTIONALITY TESTS")
    print("="*50)
    
    try:
        test_watermark_creation()
        test_system_initialization()
        test_dwt_dct_svd_operations()
        test_motion_detection()
        test_video_processing()
        
        print("\n" + "="*50)
        print("✅ ALL TESTS PASSED SUCCESSFULLY!")
        print("The video watermarking system is ready to use.")
        print("Run 'python demo.py' for the full demonstration.")
        print("="*50)
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        print("Please check the installation and dependencies.")
        return False
    
    return True


if __name__ == "__main__":
    run_all_tests()
