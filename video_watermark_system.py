"""
Advanced Video Watermarking System with Motion-Based Robustness
Implements DWT-DCT-SVD hybrid watermarking with temporal redundancy handling
"""

import cv2
import numpy as np
import pywt
from scipy.fftpack import dct, idct
from sklearn.metrics import normalized_mutual_info_score
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import json
from datetime import datetime


class VideoWatermarkSystem:
    def __init__(self, alpha=0.1, motion_threshold=30.0, frame_skip=5):
        """
        Initialize the video watermarking system
        
        Args:
            alpha: Watermark strength parameter
            motion_threshold: Threshold for motion detection
            frame_skip: Number of frames to skip for processing efficiency
        """
        self.alpha = alpha
        self.motion_threshold = motion_threshold
        self.frame_skip = frame_skip
        self.watermark_positions = []
        self.motion_scores = []
        
    def detect_motion(self, frame1, frame2):
        """
        Detect motion between two consecutive frames
        
        Args:
            frame1, frame2: Consecutive video frames
            
        Returns:
            motion_score: Quantified motion between frames
        """
        # Convert to grayscale
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY) if len(frame1.shape) == 3 else frame1
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY) if len(frame2.shape) == 3 else frame2
        
        # Calculate optical flow
        flow = cv2.calcOpticalFlowPyrLK(gray1, gray2, 
                                       corners=cv2.goodFeaturesToTrack(gray1, maxCorners=100, 
                                                                     qualityLevel=0.3, minDistance=7),
                                       nextPts=None)[0]
        
        if flow is not None:
            # Calculate motion magnitude
            motion_magnitude = np.sqrt(flow[:, 0]**2 + flow[:, 1]**2)
            motion_score = np.mean(motion_magnitude)
        else:
            motion_score = 0.0
            
        return motion_score
    
    def select_optimal_frames(self, video_path, max_frames=50):
        """
        Select frames with optimal motion characteristics for watermarking
        
        Args:
            video_path: Path to input video
            max_frames: Maximum number of frames to select
            
        Returns:
            selected_frames: List of frame indices with good motion characteristics
        """
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        motion_scores = []
        frame_indices = []
        prev_frame = None
        
        print("Analyzing motion in video frames...")
        for i in tqdm(range(0, total_frames, self.frame_skip)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            if not ret:
                break
                
            if prev_frame is not None:
                motion_score = self.detect_motion(prev_frame, frame)
                motion_scores.append(motion_score)
                frame_indices.append(i)
                
            prev_frame = frame.copy()
            
        cap.release()
        
        # Select frames with moderate motion (not too static, not too chaotic)
        motion_scores = np.array(motion_scores)
        frame_indices = np.array(frame_indices)
        
        # Normalize motion scores
        if len(motion_scores) > 0:
            motion_scores = (motion_scores - np.min(motion_scores)) / (np.max(motion_scores) - np.min(motion_scores) + 1e-8)
        
        # Select frames with motion scores in the optimal range (0.3-0.7)
        optimal_mask = (motion_scores >= 0.3) & (motion_scores <= 0.7)
        selected_indices = frame_indices[optimal_mask]
        
        # If not enough optimal frames, select based on highest motion diversity
        if len(selected_indices) < max_frames:
            sorted_indices = np.argsort(motion_scores)[::-1]
            selected_indices = frame_indices[sorted_indices[:max_frames]]
        else:
            selected_indices = selected_indices[:max_frames]
            
        self.motion_scores = motion_scores
        return selected_indices.tolist()
    
    def dwt_dct_svd_embed(self, frame, watermark):
        """
        Embed watermark using DWT-DCT-SVD hybrid approach
        
        Args:
            frame: Host video frame
            watermark: Binary watermark to embed
            
        Returns:
            watermarked_frame: Frame with embedded watermark
            embedding_info: Information about embedding process
        """
        # Convert frame to YUV color space for better perceptual quality
        yuv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
        Y_channel = yuv_frame[:, :, 0].astype(np.float32)
        
        # Apply 2-level DWT
        coeffs = pywt.wavedec2(Y_channel, 'haar', level=2)
        LL, (LH, HL, HH) = coeffs[0], coeffs[1]
        
        # Apply DCT to LL subband
        dct_LL = dct(dct(LL.T, norm='ortho').T, norm='ortho')
        
        # SVD decomposition
        U, S, Vt = np.linalg.svd(dct_LL, full_matrices=False)
        
        # Embed watermark in singular values
        watermark_flat = watermark.flatten()
        embedding_length = min(len(S), len(watermark_flat))
        
        # Modify singular values
        S_watermarked = S.copy()
        for i in range(embedding_length):
            if watermark_flat[i] == 1:
                S_watermarked[i] = S[i] + self.alpha * S[i]
            else:
                S_watermarked[i] = S[i] - self.alpha * S[i]
        
        # Reconstruct
        dct_LL_watermarked = np.dot(U, np.dot(np.diag(S_watermarked), Vt))
        LL_watermarked = idct(idct(dct_LL_watermarked.T, norm='ortho').T, norm='ortho')
        
        # Reconstruct frame using inverse DWT
        coeffs_watermarked = [LL_watermarked, (LH, HL, HH)] + coeffs[2:]
        Y_watermarked = pywt.waverec2(coeffs_watermarked, 'haar')
        
        # Reconstruct color frame
        yuv_watermarked = yuv_frame.copy()
        yuv_watermarked[:, :, 0] = np.clip(Y_watermarked, 0, 255)
        watermarked_frame = cv2.cvtColor(yuv_watermarked.astype(np.uint8), cv2.COLOR_YUV2BGR)
        
        embedding_info = {
            'embedding_strength': self.alpha,
            'embedding_length': embedding_length,
            'original_singular_values': S[:10].tolist(),  # Store first 10 for analysis
            'modified_singular_values': S_watermarked[:10].tolist()
        }
        
        return watermarked_frame, embedding_info
    
    def dwt_dct_svd_extract(self, frame, watermark_shape, original_frame=None):
        """
        Extract watermark using DWT-DCT-SVD hybrid approach
        
        Args:
            frame: Potentially watermarked frame
            watermark_shape: Shape of the original watermark
            original_frame: Original frame (if available) for blind extraction
            
        Returns:
            extracted_watermark: Extracted binary watermark
            confidence_score: Confidence in extraction
        """
        # Convert frame to YUV color space
        yuv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
        Y_channel = yuv_frame[:, :, 0].astype(np.float32)
        
        # Apply 2-level DWT
        coeffs = pywt.wavedec2(Y_channel, 'haar', level=2)
        LL = coeffs[0]
        
        # Apply DCT to LL subband
        dct_LL = dct(dct(LL.T, norm='ortho').T, norm='ortho')
        
        # SVD decomposition
        U, S, Vt = np.linalg.svd(dct_LL, full_matrices=False)
        
        # Extract watermark from singular values
        watermark_size = np.prod(watermark_shape)
        extraction_length = min(len(S), watermark_size)
        
        extracted_bits = []
        confidence_scores = []
        
        if original_frame is not None:
            # Non-blind extraction (with original)
            yuv_orig = cv2.cvtColor(original_frame, cv2.COLOR_BGR2YUV)
            Y_orig = yuv_orig[:, :, 0].astype(np.float32)
            coeffs_orig = pywt.wavedec2(Y_orig, 'haar', level=2)
            LL_orig = coeffs_orig[0]
            dct_LL_orig = dct(dct(LL_orig.T, norm='ortho').T, norm='ortho')
            U_orig, S_orig, Vt_orig = np.linalg.svd(dct_LL_orig, full_matrices=False)
            
            for i in range(extraction_length):
                diff = S[i] - S_orig[i]
                if diff > 0:
                    extracted_bits.append(1)
                else:
                    extracted_bits.append(0)
                confidence_scores.append(abs(diff) / S_orig[i])
        else:
            # Blind extraction (statistical approach)
            S_mean = np.mean(S)
            for i in range(extraction_length):
                if S[i] > S_mean:
                    extracted_bits.append(1)
                else:
                    extracted_bits.append(0)
                confidence_scores.append(abs(S[i] - S_mean) / S_mean)
        
        # Pad with zeros if needed
        while len(extracted_bits) < watermark_size:
            extracted_bits.append(0)
        
        extracted_watermark = np.array(extracted_bits[:watermark_size]).reshape(watermark_shape)
        confidence_score = np.mean(confidence_scores) if confidence_scores else 0.0
        
        return extracted_watermark, confidence_score
    
    def embed_watermark_video(self, video_path, watermark, output_path):
        """
        Embed watermark into video using motion-based frame selection
        
        Args:
            video_path: Path to input video
            watermark: Binary watermark image
            output_path: Path for output watermarked video
            
        Returns:
            embedding_report: Detailed report of embedding process
        """
        # Select optimal frames for watermarking
        selected_frames = self.select_optimal_frames(video_path)
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        embedding_info = []
        current_frame = 0
        
        print("Embedding watermark into video...")
        progress_bar = tqdm(total=total_frames, desc="Processing frames")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            if current_frame in selected_frames:
                # Embed watermark in this frame
                watermarked_frame, embed_info = self.dwt_dct_svd_embed(frame, watermark)
                embed_info['frame_index'] = current_frame
                embedding_info.append(embed_info)
                out.write(watermarked_frame)
                self.watermark_positions.append(current_frame)
            else:
                # Write original frame
                out.write(frame)
                
            current_frame += 1
            progress_bar.update(1)
        
        progress_bar.close()
        cap.release()
        out.release()
        
        embedding_report = {
            'total_frames': total_frames,
            'watermarked_frames': len(selected_frames),
            'watermark_positions': self.watermark_positions,
            'embedding_info': embedding_info,
            'motion_analysis': {
                'motion_threshold': self.motion_threshold,
                'frame_skip': self.frame_skip,
                'average_motion_score': np.mean(self.motion_scores) if self.motion_scores else 0
            }
        }
        
        return embedding_report
    
    def extract_watermark_video(self, video_path, watermark_shape, original_video_path=None):
        """
        Extract watermark from video
        
        Args:
            video_path: Path to watermarked video
            watermark_shape: Shape of the original watermark
            original_video_path: Path to original video (for non-blind extraction)
            
        Returns:
            extracted_watermarks: List of extracted watermarks from different frames
            extraction_report: Detailed extraction report
        """
        cap = cv2.VideoCapture(video_path)
        orig_cap = cv2.VideoCapture(original_video_path) if original_video_path else None
        
        extracted_watermarks = []
        confidence_scores = []
        
        print("Extracting watermark from video...")
        
        for frame_idx in tqdm(self.watermark_positions, desc="Extracting from frames"):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                continue
                
            original_frame = None
            if orig_cap:
                orig_cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret_orig, original_frame = orig_cap.read()
                if not ret_orig:
                    original_frame = None
            
            extracted_wm, confidence = self.dwt_dct_svd_extract(frame, watermark_shape, original_frame)
            extracted_watermarks.append(extracted_wm)
            confidence_scores.append(confidence)
        
        cap.release()
        if orig_cap:
            orig_cap.release()
        
        # Combine extracted watermarks using majority voting
        if extracted_watermarks:
            combined_watermark = np.mean(extracted_watermarks, axis=0) > 0.5
            avg_confidence = np.mean(confidence_scores)
        else:
            combined_watermark = np.zeros(watermark_shape)
            avg_confidence = 0.0
        
        extraction_report = {
            'extracted_frames': len(extracted_watermarks),
            'individual_confidences': confidence_scores,
            'average_confidence': avg_confidence,
            'extraction_method': 'non-blind' if original_video_path else 'blind'
        }
        
        return combined_watermark, extraction_report
    
    def apply_attacks(self, video_path, output_dir):
        """
        Apply various attacks to test watermark robustness
        
        Args:
            video_path: Path to watermarked video
            output_dir: Directory to save attacked videos
            
        Returns:
            attack_paths: Dictionary of attack types and their output paths
        """
        os.makedirs(output_dir, exist_ok=True)
        attack_paths = {}
        
        # Read video properties
        cap = cv2.VideoCapture(video_path)
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        
        print("Applying robustness attacks...")
        
        # Attack 1: Compression (reduce quality)
        attack_paths['compression'] = os.path.join(output_dir, 'compressed.mp4')
        os.system(f'ffmpeg -i "{video_path}" -c:v libx264 -crf 35 -y "{attack_paths["compression"]}" > nul 2>&1')
        
        # Attack 2: Scaling (resize)
        attack_paths['scaling'] = os.path.join(output_dir, 'scaled.mp4')
        new_width, new_height = width // 2, height // 2
        os.system(f'ffmpeg -i "{video_path}" -vf scale={new_width}:{new_height} -y "{attack_paths["scaling"]}" > nul 2>&1')
        
        # Attack 3: Frame rate change
        attack_paths['framerate'] = os.path.join(output_dir, 'framerate.mp4')
        new_fps = max(10, fps // 2)
        os.system(f'ffmpeg -i "{video_path}" -r {new_fps} -y "{attack_paths["framerate"]}" > nul 2>&1')
        
        # Attack 4: Gaussian noise (manual implementation)
        attack_paths['noise'] = os.path.join(output_dir, 'noise.mp4')
        self._add_gaussian_noise(video_path, attack_paths['noise'])
        
        # Attack 5: Rotation
        attack_paths['rotation'] = os.path.join(output_dir, 'rotated.mp4')
        os.system(f'ffmpeg -i "{video_path}" -vf "rotate=5*PI/180" -y "{attack_paths["rotation"]}" > nul 2>&1')
        
        return attack_paths
    
    def _add_gaussian_noise(self, input_path, output_path, noise_level=25):
        """Add Gaussian noise to video frames"""
        cap = cv2.VideoCapture(input_path)
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Add Gaussian noise
            noise = np.random.normal(0, noise_level, frame.shape).astype(np.int16)
            noisy_frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            out.write(noisy_frame)
        
        cap.release()
        out.release()
    
    def evaluate_robustness(self, original_watermark, extracted_watermarks_dict):
        """
        Evaluate watermark robustness against various attacks
        
        Args:
            original_watermark: Original binary watermark
            extracted_watermarks_dict: Dictionary of extracted watermarks for each attack
            
        Returns:
            robustness_metrics: Comprehensive robustness evaluation
        """
        metrics = {}
        
        for attack_type, (extracted_wm, extraction_info) in extracted_watermarks_dict.items():
            # Calculate similarity metrics
            correlation = np.corrcoef(original_watermark.flatten(), 
                                    extracted_wm.flatten())[0, 1]
            
            # Calculate Bit Error Rate (BER)
            ber = np.mean(original_watermark.flatten() != extracted_wm.flatten())
            
            # Calculate Normalized Cross Correlation (NCC)
            ncc = np.sum(original_watermark * extracted_wm) / np.sqrt(
                np.sum(original_watermark**2) * np.sum(extracted_wm**2))
            
            # Calculate Structural Similarity (simplified)
            mse = np.mean((original_watermark - extracted_wm) ** 2)
            psnr = 20 * np.log10(1.0 / np.sqrt(mse)) if mse > 0 else float('inf')
            
            metrics[attack_type] = {
                'correlation': float(correlation) if not np.isnan(correlation) else 0.0,
                'ber': float(ber),
                'ncc': float(ncc) if not np.isnan(ncc) else 0.0,
                'psnr': float(psnr),
                'extraction_confidence': extraction_info['average_confidence'],
                'robustness_score': (1 - ber) * 0.4 + max(0, correlation) * 0.3 + 
                                  max(0, ncc) * 0.3
            }
        
        return metrics


def create_sample_watermark(size=(64, 64)):
    """Create a sample binary watermark"""
    watermark = np.zeros(size)
    
    # Create a simple pattern
    center_x, center_y = size[0] // 2, size[1] // 2
    for i in range(size[0]):
        for j in range(size[1]):
            if (i - center_x) ** 2 + (j - center_y) ** 2 < (min(size) // 3) ** 2:
                watermark[i, j] = 1
    
    # Add some text-like pattern
    watermark[10:15, 10:50] = 1
    watermark[20:25, 10:50] = 1
    watermark[30:35, 10:30] = 1
    
    return watermark.astype(np.uint8)


if __name__ == "__main__":
    # This will be handled by the main demo script
    pass
