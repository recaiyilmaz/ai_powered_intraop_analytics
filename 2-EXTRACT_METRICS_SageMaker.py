#!/usr/bin/env python3
"""
SageMaker Version of Performance Metrics Extractor

This script extracts performance metrics from segmentation JSON files stored in S3.
All visualization features have been removed for SageMaker execution.

S3 Structure:
    s3://{bucket}/{procedure_id}/{video_id}/{clip_id}_segmentation.json
    s3://{bucket}/{procedure_id}/{video_id}/{clip_id}_optical_flow.json (optional)
"""

import json
import cv2
import numpy as np
from collections import defaultdict
import os
import pandas as pd
from sklearn.decomposition import PCA
from datetime import datetime
import argparse
import boto3
import tempfile
from typing import Dict, List, Optional, Tuple

# Configuration
SAVE_METRICS = True  # Set to False to skip metrics saving
DEFAULT_S3_BUCKET = 'sdsc-pituitary-outcome'  # Default S3 bucket for segmentation files

# Performance metrics configuration
MIN_MASK_AREA = 100  # Minimum mask area to consider valid
FRAME_RATE = 15  # Default frame rate

# Target resolution for metric normalization (720p)
TARGET_RESOLUTION_WIDTH = 1280
TARGET_RESOLUTION_HEIGHT = 720


class PerformanceMetricsExtractor:
    def __init__(self):
        """
        Initialize the performance metrics extractor.
        """
        self.metrics_data = defaultdict(list)
        self.object_tracks = {}
        self.frame_metrics = {}
        self.optical_flow_data = {}  # Store optical flow data by frame_idx
        
    def extract_video_id_from_path(self, segmentation_json_path):
        """
        Extract video ID from the segmentation JSON file path.
        """
        filename = os.path.basename(segmentation_json_path)
        video_id = filename.replace('_segmentation.json', '')
        return video_id
    
    def load_segmentation_data(self, segmentation_json_path):
        """
        Load segmentation data from JSON file.
        
        Args:
            segmentation_json_path: Path to the segmentation JSON file
            
        Returns:
            dict: Dictionary with frame_idx as key and list of segmentation entries as value
        """
        print(f"Loading segmentation data from: {segmentation_json_path}")
        
        try:
            with open(segmentation_json_path, 'r') as f:
                data = json.load(f)
            
            print(f"  Parsing {len(data)} segmentation entries...", end='\r')
            
            # Organize data by frame
            frame_data = defaultdict(list)
            total_entries = len(data)
            for entry_num, entry in enumerate(data, 1):
                frame_idx = entry['frame_idx']
                frame_data[frame_idx].append(entry)
                
                # Progress reporting for large files
                if total_entries > 100 and (entry_num == 1 or entry_num == total_entries or entry_num % 100 == 0):
                    progress_pct = (entry_num / total_entries) * 100
                    print(f"  Parsing entries {entry_num}/{total_entries} ({progress_pct:.1f}%)", end='\r')
            
            print(f"\n  Loaded {len(data)} segmentation entries for {len(frame_data)} frames")
            return frame_data
            
        except Exception as e:
            print(f"Error loading segmentation data: {e}")
            return {}
    
    def load_optical_flow_data(self, optical_flow_json_path):
        """
        Load optical flow data from JSON file.
        
        Args:
            optical_flow_json_path: Path to the optical flow JSON file
            
        Returns:
            dict: Dictionary with frame_idx as key and optical flow entry as value
        """
        print(f"Loading optical flow data from: {optical_flow_json_path}")
        
        try:
            with open(optical_flow_json_path, 'r') as f:
                data = json.load(f)
            
            # Organize data by frame
            frame_data = {}
            total_entries = len(data) if isinstance(data, list) else 1
            
            if isinstance(data, list):
                for entry_num, entry in enumerate(data, 1):
                    frame_idx = entry.get('frame_idx')
                    if frame_idx is not None:
                        frame_data[frame_idx] = entry
                        
                        if total_entries > 100 and (entry_num == 1 or entry_num == total_entries or entry_num % 100 == 0):
                            progress_pct = (entry_num / total_entries) * 100
                            print(f"  Parsing entries {entry_num}/{total_entries} ({progress_pct:.1f}%)", end='\r')
            else:
                frame_idx = data.get('frame_idx')
                if frame_idx is not None:
                    frame_data[frame_idx] = data
            
            print(f"\n  Loaded optical flow data for {len(frame_data)} frames")
            return frame_data
            
        except FileNotFoundError:
            print(f"  Optical flow file not found: {optical_flow_json_path}")
            return {}
        except Exception as e:
            print(f"Error loading optical flow data: {e}")
            return {}
    
    def decode_mask_data(self, encoded_data, shape):
        """
        Decode mask data from base64 encoded string back to binary mask.
        """
        try:
            import base64
            import zlib
            
            # Decode from base64
            compressed = base64.b64decode(encoded_data.encode('utf-8'))
            
            # Decompress
            encoded_bytes = zlib.decompress(compressed)
            
            # Convert back to list of tuples
            encoded = eval(encoded_bytes.decode('utf-8'))
            
            # Reconstruct the mask
            flat_mask = []
            for val, count in encoded:
                flat_mask.extend([val] * count)
            
            # Reshape to original shape
            return np.array(flat_mask).reshape(shape)
            
        except Exception as e:
            print(f"Error decoding mask data: {e}")
            return None
    
    def find_instrument_tip(self, mask, frame_center):
        """
        Find the tip of the instrument based on segmentation mask.
        
        Args:
            mask: Binary mask of the instrument
            frame_center: Center point of the frame [x, y]
            
        Returns:
            np.array: Tip position [x, y]
        """
        mask_uint8 = (mask * 255).astype(np.uint8) if mask.dtype == bool else mask.astype(np.uint8)
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return frame_center.astype(int)
        
        largest_contour = max(contours, key=cv2.contourArea)
        contour_points = largest_contour.squeeze().astype(np.float32)
        
        if len(contour_points.shape) == 1:
            contour_points = contour_points.reshape(1, 2)
        
        if len(contour_points) < 2:
            return contour_points[0] if len(contour_points) == 1 else frame_center.astype(int)
        
        distances = np.linalg.norm(contour_points[:, None] - contour_points[None, :], axis=2)
        max_dist_indices = np.unravel_index(np.argmax(distances, axis=None), distances.shape)
        point1, point2 = contour_points[max_dist_indices[0]], contour_points[max_dist_indices[1]]
        
        dist_to_center1 = np.linalg.norm(point1 - frame_center)
        dist_to_center2 = np.linalg.norm(point2 - frame_center)
        
        return point1 if dist_to_center1 < dist_to_center2 else point2

    def calculate_instrument_metrics(self, mask_binary, bbox, frame_idx, object_id, video_width=1920, video_height=1080, entry=None):
        """
        Calculate performance metrics for a single instrument.
        
        Args:
            mask_binary: Binary mask of the instrument
            bbox: Bounding box [x1, y1, x2, y2]
            frame_idx: Frame index
            object_id: Object identifier
            video_width: Video width for frame center calculation
            video_height: Video height for frame center calculation
            entry: Optional segmentation entry dictionary containing additional metadata
            
        Returns:
            dict: Dictionary containing calculated metrics
        """
        metrics = {
            'frame_idx': frame_idx,
            'object_id': object_id,
            'timestamp': frame_idx / FRAME_RATE,
            'mask_area': 0,
            'centroid': None,
            'tip_position': None,
            'length': 0,
            'width': 0,
            'orientation': 0,
            'bbox_area': 0,
            'aspect_ratio': 0,
            'compactness': 0,
            'pca_vector_length': None,
            'pca_vector_width': None,
            'direction_pca_length': None,
            'direction_pca_to_tip': None,
            '_original_width': None,
            '_original_height': None,
            '_scale_x': None,
            '_scale_y': None
        }
        
        # Extract additional parameters from entry
        if entry is not None:
            metrics['chunk_frame_idx'] = entry.get('chunk_frame_idx')
            metrics['chunk_range'] = entry.get('chunk_range')
            metrics['sam2_optimal_frame_idx'] = entry.get('sam2_optimal_frame_idx')
            metrics['direction'] = entry.get('direction')
            metrics['sam2_internal_obj_id'] = entry.get('sam2_internal_obj_id')
            metrics['instrument_name'] = entry.get('instrument_name')
            metrics['original_instrument_name'] = entry.get('original_instrument_name')
            metrics['detection_info'] = entry.get('detection_info', {})
            metrics['mask_bbox'] = entry.get('mask_bbox')
            if entry.get('mask_area') is not None:
                metrics['mask_area'] = entry.get('mask_area')
        else:
            metrics['chunk_frame_idx'] = None
            metrics['chunk_range'] = None
            metrics['sam2_optimal_frame_idx'] = None
            metrics['direction'] = None
            metrics['sam2_internal_obj_id'] = None
            metrics['instrument_name'] = None
            metrics['original_instrument_name'] = None
            metrics['detection_info'] = None
            metrics['mask_bbox'] = None
        
        try:
            # Get actual resolution from mask_shape in entry
            if entry is not None and entry.get('mask_shape') is not None:
                try:
                    mask_shape_raw = entry.get('mask_shape')
                    if isinstance(mask_shape_raw, (list, tuple)) and len(mask_shape_raw) >= 2:
                        mask_height = int(mask_shape_raw[0])
                        mask_width = int(mask_shape_raw[1])
                    else:
                        mask_height, mask_width = mask_binary.shape[:2]
                except (ValueError, TypeError, IndexError):
                    mask_height, mask_width = mask_binary.shape[:2]
            else:
                mask_height, mask_width = mask_binary.shape[:2]
            
            metrics['_original_width'] = mask_width
            metrics['_original_height'] = mask_height
            
            # Calculate scaling factors to normalize to 720p
            scale_x = TARGET_RESOLUTION_WIDTH / mask_width
            scale_y = TARGET_RESOLUTION_HEIGHT / mask_height
            metrics['_scale_x'] = scale_x
            metrics['_scale_y'] = scale_y
            scale_factor = min(scale_x, scale_y)
            scale_area = scale_x * scale_y
            
            bbox = [float(x) for x in bbox] if bbox else [0.0, 0.0, 0.0, 0.0]
            
            if metrics.get('mask_area') is None or metrics['mask_area'] == 0:
                mask_area = np.sum(mask_binary)
                metrics['mask_area'] = int(mask_area)
            else:
                mask_area = metrics['mask_area']
            
            if mask_area < MIN_MASK_AREA:
                return metrics
            
            metrics['mask_area'] = int(mask_area * scale_area)
            
            # Calculate centroid
            M = cv2.moments(mask_binary.astype(np.uint8))
            if M["m00"] != 0:
                cx = M["m10"] / M["m00"]
                cy = M["m01"] / M["m00"]
            else:
                cx = (bbox[0] + bbox[2]) / 2
                cy = (bbox[1] + bbox[3]) / 2
            
            metrics['centroid'] = [float(cx * scale_x), float(cy * scale_y)]
            
            # PCA analysis
            coords = np.argwhere(mask_binary > 0)
            coords = coords[:, ::-1]  # Convert to (x, y)
            
            if len(coords) > 1:
                pca = PCA(n_components=2)
                pca.fit(coords)
                
                pca_vector_length = pca.components_[0]
                pca_vector_width = pca.components_[1]
                
                metrics['pca_vector_length'] = pca_vector_length.tolist()
                metrics['pca_vector_width'] = pca_vector_width.tolist()
                
                centroid = np.array(metrics['centroid'])
                projected_coords = np.dot(coords - centroid, pca_vector_length)
                min_proj = projected_coords.min()
                max_proj = projected_coords.max()
                
                instrument_length = max_proj - min_proj
                metrics['length'] = float(instrument_length * scale_factor)
                
                pca_endpoint1 = centroid + pca_vector_length * min_proj
                pca_endpoint2 = centroid + pca_vector_length * max_proj
                
                projected_coords_width = np.dot(coords - centroid, pca_vector_width)
                min_proj_width = projected_coords_width.min()
                max_proj_width = projected_coords_width.max()
                instrument_width = max_proj_width - min_proj_width
                metrics['width'] = float(instrument_width * scale_factor)
                
                frame_center = np.array([mask_width / 2, mask_height / 2])
                instrument_tip = self.find_instrument_tip(mask_binary, frame_center)
                
                if instrument_tip is not None and len(instrument_tip) >= 2:
                    scaled_tip = [float(instrument_tip[0] * scale_x), float(instrument_tip[1] * scale_y)]
                    metrics['tip_position'] = scaled_tip
                else:
                    metrics['tip_position'] = instrument_tip.tolist() if instrument_tip is not None else None
                
                orientation = np.arctan2(pca_vector_length[1], pca_vector_length[0])
                metrics['orientation'] = float(np.degrees(orientation))
                metrics['direction_pca_length'] = float(np.degrees(orientation))
                
                if instrument_tip is not None and len(instrument_tip) >= 2:
                    tip_array = np.array(instrument_tip)
                    direction_vector = tip_array - centroid
                    direction_angle = np.arctan2(direction_vector[1], direction_vector[0])
                    metrics['direction_pca_to_tip'] = float(np.degrees(direction_angle))
            
            # Calculate bbox metrics
            scaled_bbox = [bbox[0] * scale_x, bbox[1] * scale_y, bbox[2] * scale_x, bbox[3] * scale_y]
            bbox_width = scaled_bbox[2] - scaled_bbox[0]
            bbox_height = scaled_bbox[3] - scaled_bbox[1]
            bbox_area = bbox_width * bbox_height
            metrics['bbox_area'] = int(bbox_area)
            metrics['aspect_ratio'] = float(bbox_width / bbox_height) if bbox_height > 0 else 0
            metrics['compactness'] = float(metrics['mask_area'] / bbox_area) if bbox_area > 0 else 0
            
        except Exception as e:
            print(f"Error calculating metrics for object {object_id} at frame {frame_idx}: {e}")
        
        return metrics
    
    def track_objects_across_frames(self, frame_data, video_width=1920, video_height=1080):
        """
        Track objects across frames and calculate temporal metrics.
        
        Args:
            frame_data: Dictionary with frame_idx as key and list of segmentation entries as value
            video_width: Video width for frame center calculation
            video_height: Video height for frame center calculation
            
        Returns:
            dict: Dictionary with object tracking information
        """
        print("Tracking objects across frames...")
        
        object_tracks = {}
        
        # Sort frames
        sorted_frames = sorted(frame_data.keys())
        total_frames = len(sorted_frames)
        
        try:
            for frame_num, frame_idx in enumerate(sorted_frames, 1):
                if frame_num == 1 or frame_num == total_frames or frame_num % 10 == 0:
                    progress_pct = (frame_num / total_frames) * 100
                    print(f"  Processing frame {frame_num}/{total_frames} ({progress_pct:.1f}%) - Frame index: {frame_idx}", end='\r')
                
                frame_entries = frame_data[frame_idx]
                
                # Initialize frame_metrics entry for this frame (even if no valid detections)
                if frame_idx not in self.frame_metrics:
                    self.frame_metrics[frame_idx] = []
                
                for entry in frame_entries:
                    object_id = entry['object_id']
                    
                    # Decode mask data
                    mask_data = entry.get('mask_data')
                    mask_shape_raw = entry.get('mask_shape')
                    if mask_shape_raw is None:
                        mask_shape = None
                    else:
                        try:
                            mask_shape = tuple(mask_shape_raw) if mask_shape_raw else None
                        except (TypeError, ValueError):
                            mask_shape = None
                    
                    if mask_data and mask_shape:
                        mask_binary = self.decode_mask_data(mask_data, mask_shape)
                        if mask_binary is None:
                            continue
                    else:
                        # Skip entries without valid mask data, but frame is already initialized in frame_metrics
                        continue
                    
                    detection_info = entry.get('detection_info')
                    if detection_info is None:
                        detection_info = {}
                    bbox = detection_info.get('bbox', [0, 0, 0, 0])
                    bbox = [float(x) for x in bbox] if bbox else [0, 0, 0, 0]
                    
                    metrics = self.calculate_instrument_metrics(mask_binary, bbox, frame_idx, object_id, video_width, video_height, entry=entry)
                    
                    if object_id not in object_tracks:
                        object_tracks[object_id] = {
                            'frames': [],
                            'positions': [],
                            'metrics': [],
                            'first_frame': frame_idx,
                            'last_frame': frame_idx
                        }
                    
                    track = object_tracks[object_id]
                    track['frames'].append(frame_idx)
                    track['positions'].append(metrics['centroid'])
                    track['metrics'].append(metrics)
                    track['last_frame'] = frame_idx
                    
                    self.frame_metrics[frame_idx].append(metrics)
        
        except KeyboardInterrupt:
            print("\n\n  Keyboard interrupt detected. Cleaning up...")
        except Exception as e:
            print(f"\n\n  Error during processing: {e}")
            import traceback
            traceback.print_exc()
        
        # Calculate temporal metrics for each object
        for object_id, track in object_tracks.items():
            track['duration_frames'] = len(track['frames'])
            track['duration_seconds'] = len(track['frames']) / FRAME_RATE
            
            if len(track['frames']) > 1:
                valid_positions = []
                valid_frames = []
                for i, pos in enumerate(track['positions']):
                    if pos is not None:
                        try:
                            if isinstance(pos, (list, tuple)):
                                pos = [float(x) for x in pos]
                            elif isinstance(pos, str):
                                continue
                            valid_positions.append(pos)
                            valid_frames.append(track['frames'][i])
                        except (ValueError, TypeError):
                            continue
                
                if len(valid_positions) < 2:
                    track['total_distance'] = 0.0
                    track['avg_velocity'] = [0.0, 0.0]
                    track['max_velocity'] = 0.0
                    track['velocity_std'] = 0.0
                    continue
                
                positions = np.array(valid_positions, dtype=np.float64)
                frames = np.array(valid_frames, dtype=np.float64)
                
                velocities = []
                for i in range(1, len(positions)):
                    pos_diff = positions[i] - positions[i-1]
                    frame_diff = frames[i] - frames[i-1]
                    velocity = pos_diff / frame_diff if frame_diff > 0 else np.array([0.0, 0.0])
                    velocities.append(velocity)
                
                if velocities:
                    velocities = np.array(velocities)
                    avg_velocity = np.mean(velocities, axis=0)
                    track['avg_velocity'] = avg_velocity.tolist()
                    track['max_velocity'] = float(np.max(np.linalg.norm(velocities, axis=1)))
                    track['velocity_std'] = float(np.std(np.linalg.norm(velocities, axis=1)))
                
                total_distance = 0.0
                for i in range(1, len(positions)):
                    distance = np.linalg.norm(positions[i] - positions[i-1])
                    total_distance += distance
                
                track['total_distance'] = float(total_distance)
            else:
                track['total_distance'] = 0.0
                track['avg_velocity'] = [0.0, 0.0]
                track['max_velocity'] = 0.0
                track['velocity_std'] = 0.0
        
        self.object_tracks = object_tracks
        print(f"\n  Completed processing {total_frames} frames - Tracked {len(object_tracks)} objects")
        return object_tracks
    
    def save_metrics_to_csv(self, output_path):
        """
        Save metrics data to CSV files.
        
        Args:
            output_path: Directory to save CSV files
        """
        if not SAVE_METRICS:
            return
        
        print(f"Saving metrics to: {output_path}")
        
        MAX_INSTRUMENTS_PER_FRAME = 5
        
        instrument_metric_fields = [
            'object_id',
            'centroid',
            'tip_position',
            'mask_area',
            'length',
            'width',
            'orientation',
            'bbox_area',
            'aspect_ratio',
            'compactness',
            'chunk_frame_idx',
            'chunk_range',
            'sam2_optimal_frame_idx',
            'direction',
            'direction_pca_length',
            'direction_pca_to_tip',
            'sam2_internal_obj_id',
            'instrument_name',
            'detection_info',
            'mask_bbox'
        ]
        
        restructured_frames = []
        
        # Get all frame indices from both segmentation data and optical flow data
        all_frame_indices = set(self.frame_metrics.keys())
        if hasattr(self, 'optical_flow_data') and self.optical_flow_data:
            all_frame_indices.update(self.optical_flow_data.keys())
        
        sorted_frame_indices = sorted(all_frame_indices)
        
        # PASS 1: Build all frame rows with tip positions (and other metrics)
        for frame_idx in sorted_frame_indices:
            # Get metrics list for this frame (may be empty if no detections)
            metrics_list = self.frame_metrics.get(frame_idx, [])
            current_time = frame_idx / FRAME_RATE
            
            frame_row = {
                'frame_idx': frame_idx,
                'timestamp': metrics_list[0]['timestamp'] if metrics_list else current_time
            }
            
            num_instruments = min(len(metrics_list), MAX_INSTRUMENTS_PER_FRAME)
            
            for instrument_idx in range(1, MAX_INSTRUMENTS_PER_FRAME + 1):
                if instrument_idx <= num_instruments:
                    metrics = metrics_list[instrument_idx - 1]
                    
                    frame_row[f'object_id_{instrument_idx}'] = metrics.get('original_instrument_name', metrics.get('object_id', None))
                    
                    for field in instrument_metric_fields:
                        if field == 'object_id':
                            continue
                        
                        value = metrics.get(field, None)
                        
                        if value is None:
                            frame_row[f'{field}_{instrument_idx}'] = None
                        elif isinstance(value, (list, tuple)):
                            frame_row[f'{field}_{instrument_idx}'] = value
                        elif isinstance(value, dict):
                            frame_row[f'{field}_{instrument_idx}'] = str(value)
                        else:
                            frame_row[f'{field}_{instrument_idx}'] = value
                        
                        if field == 'tip_position':
                            tip_position = value
                            
                            # Initialize velocity/acceleration to None (will be calculated in later passes)
                            frame_row[f'velocity X_{instrument_idx}'] = None
                            frame_row[f'velocity Y_{instrument_idx}'] = None
                            frame_row[f'velocity 2D_{instrument_idx}'] = None
                            frame_row[f'acceleration X_{instrument_idx}'] = None
                            frame_row[f'acceleration Y_{instrument_idx}'] = None
                            frame_row[f'acceleration 2D_{instrument_idx}'] = None
                            
                            if tip_position is not None and isinstance(tip_position, (list, tuple)) and len(tip_position) >= 2:
                                tip_x = float(tip_position[0])
                                tip_y = float(tip_position[1])
                                frame_row[f'tip location X_{instrument_idx}'] = tip_x
                                frame_row[f'tip location Y_{instrument_idx}'] = tip_y
                            else:
                                frame_row[f'tip location X_{instrument_idx}'] = None
                                frame_row[f'tip location Y_{instrument_idx}'] = None
                else:
                    frame_row[f'object_id_{instrument_idx}'] = None
                    for field in instrument_metric_fields:
                        if field != 'object_id':
                            frame_row[f'{field}_{instrument_idx}'] = None
                            if field == 'tip_position':
                                frame_row[f'tip location X_{instrument_idx}'] = None
                                frame_row[f'tip location Y_{instrument_idx}'] = None
                                frame_row[f'velocity X_{instrument_idx}'] = None
                                frame_row[f'velocity Y_{instrument_idx}'] = None
                                frame_row[f'velocity 2D_{instrument_idx}'] = None
                                frame_row[f'acceleration X_{instrument_idx}'] = None
                                frame_row[f'acceleration Y_{instrument_idx}'] = None
                                frame_row[f'acceleration 2D_{instrument_idx}'] = None
            
            # Add pairwise distance calculations
            for i in range(1, MAX_INSTRUMENTS_PER_FRAME + 1):
                for j in range(i + 1, MAX_INSTRUMENTS_PER_FRAME + 1):
                    tip_x_i = frame_row.get(f'tip location X_{i}', None)
                    tip_y_i = frame_row.get(f'tip location Y_{i}', None)
                    tip_x_j = frame_row.get(f'tip location X_{j}', None)
                    tip_y_j = frame_row.get(f'tip location Y_{j}', None)
                    
                    if (tip_x_i is not None and tip_y_i is not None and 
                        tip_x_j is not None and tip_y_j is not None):
                        dist_x = abs(float(tip_x_i) - float(tip_x_j))
                        frame_row[f'pairwise tip distance X object_id_{i} vs object_id_{j}'] = dist_x
                        
                        dist_y = abs(float(tip_y_i) - float(tip_y_j))
                        frame_row[f'pairwise tip distance Y object_id_{i} vs object_id_{j}'] = dist_y
                        
                        dist_2d = np.sqrt(dist_x**2 + dist_y**2)
                        frame_row[f'pairwise tip distance 2D object_id_{i} vs object_id_{j}'] = dist_2d
                    else:
                        frame_row[f'pairwise tip distance X object_id_{i} vs object_id_{j}'] = None
                        frame_row[f'pairwise tip distance Y object_id_{i} vs object_id_{j}'] = None
                        frame_row[f'pairwise tip distance 2D object_id_{i} vs object_id_{j}'] = None
            
            # Add optical flow metrics
            if frame_idx in self.optical_flow_data:
                optical_flow_entry = self.optical_flow_data[frame_idx]
                
                frame_row['optical_flow_total_points'] = optical_flow_entry.get('total_points', None)
                
                scale_x = 1.0
                scale_y = 1.0
                if metrics_list and len(metrics_list) > 0:
                    first_metric = metrics_list[0]
                    if first_metric.get('_scale_x') is not None and first_metric.get('_scale_y') is not None:
                        scale_x = first_metric['_scale_x']
                        scale_y = first_metric['_scale_y']
                
                estimated_speed_x = optical_flow_entry.get('estimated_speed_x', None)
                estimated_speed_y = optical_flow_entry.get('estimated_speed_y', None)
                
                if estimated_speed_x is not None:
                    try:
                        raw_speed_x = -float(estimated_speed_x) if isinstance(estimated_speed_x, str) else -estimated_speed_x
                        frame_row['optical_flow_speed_x'] = raw_speed_x * scale_x
                    except (ValueError, TypeError):
                        frame_row['optical_flow_speed_x'] = None
                else:
                    frame_row['optical_flow_speed_x'] = None
                
                if estimated_speed_y is not None:
                    try:
                        raw_speed_y = -float(estimated_speed_y) if isinstance(estimated_speed_y, str) else -estimated_speed_y
                        frame_row['optical_flow_speed_y'] = raw_speed_y * scale_y
                    except (ValueError, TypeError):
                        frame_row['optical_flow_speed_y'] = None
                else:
                    frame_row['optical_flow_speed_y'] = None
                
                if (frame_row.get('optical_flow_speed_x') is not None and 
                    frame_row.get('optical_flow_speed_y') is not None):
                    try:
                        speed_x = frame_row['optical_flow_speed_x']
                        speed_y = frame_row['optical_flow_speed_y']
                        frame_row['optical_flow_speed'] = float(np.sqrt(speed_x**2 + speed_y**2))
                    except (ValueError, TypeError):
                        estimated_speed = optical_flow_entry.get('estimated_speed', None)
                        if estimated_speed is not None:
                            try:
                                frame_row['optical_flow_speed'] = float(estimated_speed) if isinstance(estimated_speed, str) else estimated_speed
                            except (ValueError, TypeError):
                                frame_row['optical_flow_speed'] = None
                        else:
                            frame_row['optical_flow_speed'] = None
                else:
                    estimated_speed = optical_flow_entry.get('estimated_speed', None)
                    if estimated_speed is not None:
                        try:
                            frame_row['optical_flow_speed'] = float(estimated_speed) if isinstance(estimated_speed, str) else estimated_speed
                        except (ValueError, TypeError):
                            frame_row['optical_flow_speed'] = None
                    else:
                        frame_row['optical_flow_speed'] = None
                
                if (frame_row.get('optical_flow_speed_x') is not None and 
                    frame_row.get('optical_flow_speed_y') is not None):
                    try:
                        speed_x = frame_row['optical_flow_speed_x']
                        speed_y = frame_row['optical_flow_speed_y']
                        direction_angle = np.degrees(np.arctan2(speed_y, speed_x))
                        if direction_angle < 0:
                            direction_angle += 360
                        frame_row['optical_flow_camera_direction'] = float(direction_angle)
                    except (ValueError, TypeError):
                        frame_row['optical_flow_camera_direction'] = None
                else:
                    frame_row['optical_flow_camera_direction'] = None
            else:
                frame_row['optical_flow_total_points'] = None
                frame_row['optical_flow_speed'] = None
                frame_row['optical_flow_speed_x'] = None
                frame_row['optical_flow_speed_y'] = None
                frame_row['optical_flow_camera_direction'] = None
            
            restructured_frames.append(frame_row)
        
        # PASS 2: Calculate velocities from tip position columns
        # For each instrument, calculate velocity based on consecutive tip positions
        for instrument_idx in range(1, MAX_INSTRUMENTS_PER_FRAME + 1):
            for frame_num in range(1, len(restructured_frames)):
                current_frame = restructured_frames[frame_num]
                prev_frame = restructured_frames[frame_num - 1]
                
                tip_x_col = f'tip location X_{instrument_idx}'
                tip_y_col = f'tip location Y_{instrument_idx}'
                vel_x_col = f'velocity X_{instrument_idx}'
                vel_y_col = f'velocity Y_{instrument_idx}'
                vel_2d_col = f'velocity 2D_{instrument_idx}'
                
                current_tip_x = current_frame.get(tip_x_col)
                current_tip_y = current_frame.get(tip_y_col)
                prev_tip_x = prev_frame.get(tip_x_col)
                prev_tip_y = prev_frame.get(tip_y_col)
                current_time = current_frame.get('timestamp')
                prev_time = prev_frame.get('timestamp')
                
                # Calculate velocity only if both current and previous tip positions exist
                if (current_tip_x is not None and current_tip_y is not None and
                    prev_tip_x is not None and prev_tip_y is not None and
                    current_time is not None and prev_time is not None):
                    time_diff = current_time - prev_time
                    
                    if time_diff > 0:
                        vel_x = (current_tip_x - prev_tip_x) / time_diff
                        vel_y = (current_tip_y - prev_tip_y) / time_diff
                        vel_2d = np.sqrt(vel_x**2 + vel_y**2)
                        
                        current_frame[vel_x_col] = vel_x
                        current_frame[vel_y_col] = vel_y
                        current_frame[vel_2d_col] = vel_2d
        
        # PASS 3: Calculate accelerations from velocity columns
        # For each instrument, calculate acceleration based on consecutive velocities
        for instrument_idx in range(1, MAX_INSTRUMENTS_PER_FRAME + 1):
            for frame_num in range(1, len(restructured_frames)):
                current_frame = restructured_frames[frame_num]
                prev_frame = restructured_frames[frame_num - 1]
                
                vel_x_col = f'velocity X_{instrument_idx}'
                vel_y_col = f'velocity Y_{instrument_idx}'
                acc_x_col = f'acceleration X_{instrument_idx}'
                acc_y_col = f'acceleration Y_{instrument_idx}'
                acc_2d_col = f'acceleration 2D_{instrument_idx}'
                
                current_vel_x = current_frame.get(vel_x_col)
                current_vel_y = current_frame.get(vel_y_col)
                prev_vel_x = prev_frame.get(vel_x_col)
                prev_vel_y = prev_frame.get(vel_y_col)
                current_time = current_frame.get('timestamp')
                prev_time = prev_frame.get('timestamp')
                
                # Calculate acceleration only if both current and previous velocities exist
                if (current_vel_x is not None and current_vel_y is not None and
                    prev_vel_x is not None and prev_vel_y is not None and
                    current_time is not None and prev_time is not None):
                    time_diff = current_time - prev_time
                    
                    if time_diff > 0:
                        acc_x = (current_vel_x - prev_vel_x) / time_diff
                        acc_y = (current_vel_y - prev_vel_y) / time_diff
                        acc_2d = np.sqrt(acc_x**2 + acc_y**2)
                        
                        current_frame[acc_x_col] = acc_x
                        current_frame[acc_y_col] = acc_y
                        current_frame[acc_2d_col] = acc_2d
        
        if restructured_frames:
            frame_df = pd.DataFrame(restructured_frames)
            
            base_columns = ['frame_idx', 'timestamp']
            ordered_columns = base_columns.copy()
            
            for instrument_idx in range(1, MAX_INSTRUMENTS_PER_FRAME + 1):
                ordered_columns.append(f'object_id_{instrument_idx}')
                
                for field in instrument_metric_fields:
                    if field != 'object_id':
                        ordered_columns.append(f'{field}_{instrument_idx}')
                        
                        if field == 'tip_position':
                            ordered_columns.append(f'tip location X_{instrument_idx}')
                            ordered_columns.append(f'tip location Y_{instrument_idx}')
                            ordered_columns.append(f'velocity X_{instrument_idx}')
                            ordered_columns.append(f'velocity Y_{instrument_idx}')
                            ordered_columns.append(f'velocity 2D_{instrument_idx}')
                            ordered_columns.append(f'acceleration X_{instrument_idx}')
                            ordered_columns.append(f'acceleration Y_{instrument_idx}')
                            ordered_columns.append(f'acceleration 2D_{instrument_idx}')
            
            for i in range(1, MAX_INSTRUMENTS_PER_FRAME + 1):
                for j in range(i + 1, MAX_INSTRUMENTS_PER_FRAME + 1):
                    ordered_columns.append(f'pairwise tip distance X object_id_{i} vs object_id_{j}')
                    ordered_columns.append(f'pairwise tip distance Y object_id_{i} vs object_id_{j}')
                    ordered_columns.append(f'pairwise tip distance 2D object_id_{i} vs object_id_{j}')
            
            ordered_columns.append('optical_flow_total_points')
            ordered_columns.append('optical_flow_speed')
            ordered_columns.append('optical_flow_speed_x')
            ordered_columns.append('optical_flow_speed_y')
            ordered_columns.append('optical_flow_camera_direction')
            
            existing_columns = [col for col in ordered_columns if col in frame_df.columns]
            remaining_columns = [col for col in frame_df.columns if col not in existing_columns]
            final_column_order = existing_columns + remaining_columns
            
            frame_df = frame_df[final_column_order]
            
            frame_csv_path = os.path.join(output_path, 'frame_metrics.csv')
            frame_df.to_csv(frame_csv_path, index=False)
            print(f"Saved frame metrics to: {frame_csv_path} (restructured: {len(restructured_frames)} frames, up to {MAX_INSTRUMENTS_PER_FRAME} instruments per frame)")
        
        # Save object-level metrics
        object_metrics_list = []
        for object_id, track in self.object_tracks.items():
            if track['metrics']:
                avg_metrics = {
                    'object_id': object_id,
                    'first_frame': track['first_frame'],
                    'last_frame': track['last_frame'],
                    'duration_frames': track['duration_frames'],
                    'duration_seconds': track['duration_seconds'],
                    'total_distance': track.get('total_distance', 0),
                    'avg_velocity': track.get('avg_velocity', [0, 0]),
                    'max_velocity': track.get('max_velocity', 0),
                    'velocity_std': track.get('velocity_std', 0),
                    'avg_length': np.mean([m['length'] for m in track['metrics'] if m['length'] > 0]),
                    'avg_width': np.mean([m['width'] for m in track['metrics'] if m['width'] > 0]),
                    'avg_area': np.mean([m['mask_area'] for m in track['metrics'] if m['mask_area'] > 0])
                }
                object_metrics_list.append(avg_metrics)
        
        if object_metrics_list:
            object_df = pd.DataFrame(object_metrics_list)
            object_csv_path = os.path.join(output_path, 'object_metrics.csv')
            object_df.to_csv(object_csv_path, index=False)
            print(f"Saved object metrics to: {object_csv_path}")
    
    def generate_summary_report(self, output_path, video_id):
        """
        Generate a summary report with key performance metrics.
        
        Args:
            output_path: Directory to save the report
            video_id: Video identifier
        """
        if not SAVE_METRICS:
            return
        
        report_path = os.path.join(output_path, 'performance_report.txt')
        
        with open(report_path, 'w') as f:
            f.write(f"Performance Metrics Report\n")
            f.write(f"Video ID: {video_id}\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"{'='*50}\n\n")
            
            total_frames = len(self.frame_metrics)
            total_objects = len(self.object_tracks)
            total_duration = total_frames / FRAME_RATE
            
            f.write(f"Overall Statistics:\n")
            f.write(f"  Total frames: {total_frames}\n")
            f.write(f"  Total duration: {total_duration:.2f} seconds\n")
            f.write(f"  Total objects tracked: {total_objects}\n")
            f.write(f"  Frame rate: {FRAME_RATE} FPS\n\n")
            
            if self.object_tracks:
                f.write(f"Object-Level Statistics:\n")
                for object_id, track in self.object_tracks.items():
                    f.write(f"  {object_id}:\n")
                    f.write(f"    Duration: {track['duration_seconds']:.2f} seconds\n")
                    f.write(f"    Distance traveled: {track.get('total_distance', 0):.2f} pixels\n")
                    f.write(f"    Average velocity: {np.linalg.norm(track.get('avg_velocity', [0, 0])):.2f} pixels/frame\n")
                    f.write(f"    Max velocity: {track.get('max_velocity', 0):.2f} pixels/frame\n")
                    if track['metrics']:
                        avg_length = np.mean([m['length'] for m in track['metrics'] if m['length'] > 0])
                        avg_width = np.mean([m['width'] for m in track['metrics'] if m['width'] > 0])
                        f.write(f"    Average length: {avg_length:.2f} pixels\n")
                        f.write(f"    Average width: {avg_width:.2f} pixels\n")
                    f.write(f"\n")
        
        print(f"Generated performance report: {report_path}")


def download_file_from_s3(s3_client, bucket_name, s3_key, local_path):
    """
    Download a file from S3 to local path.
    
    Args:
        s3_client: Boto3 S3 client
        bucket_name: S3 bucket name
        s3_key: S3 key (path) to the file
        local_path: Local file path to save to
        
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        local_dir = os.path.dirname(local_path)
        if local_dir:
            os.makedirs(local_dir, exist_ok=True)
        
        s3_client.download_file(bucket_name, s3_key, local_path)
        return True
    except Exception as e:
        print(f"Error downloading {s3_key}: {e}")
        return False


def upload_file_to_s3(s3_client, bucket_name, local_path, s3_key):
    """
    Upload a file from local path to S3.
    
    Args:
        s3_client: Boto3 S3 client
        bucket_name: S3 bucket name
        local_path: Local file path
        s3_key: S3 key (path) to upload to
        
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        s3_client.upload_file(local_path, bucket_name, s3_key)
        return True
    except Exception as e:
        print(f"Error uploading {local_path} to s3://{bucket_name}/{s3_key}: {e}")
        return False


def check_metrics_outputs_exist(s3_client, bucket_name, base_prefix, clip_id):
    """
    Check if metric output files already exist in S3.
    
    Args:
        s3_client: Boto3 S3 client
        bucket_name: S3 bucket name
        base_prefix: Base prefix path for output files
        clip_id: Clip identifier for output file names
        
    Returns:
        bool: True if all output files exist, False otherwise
    """
    output_files = [
        f"{base_prefix}/{clip_id}_frame_metrics.csv",
        f"{base_prefix}/{clip_id}_object_metrics.csv",
        f"{base_prefix}/{clip_id}_performance_report.txt"
    ]
    
    all_exist = True
    for s3_key in output_files:
        s3_key = s3_key.replace('\\', '/')
        try:
            s3_client.head_object(Bucket=bucket_name, Key=s3_key)
        except s3_client.exceptions.ClientError as e:
            if e.response['Error']['Code'] == '404':
                all_exist = False
                break
            else:
                # Other error, assume doesn't exist
                all_exist = False
                break
        except Exception:
            all_exist = False
            break
    
    return all_exist


def process_single_video_metrics_from_s3(s3_client, bucket_name, s3_key, output_s3_bucket=None, output_s3_prefix=None):
    """
    Process metrics for a single video from S3.
    
    Args:
        s3_client: Boto3 S3 client
        bucket_name: S3 bucket name containing segmentation files
        s3_key: S3 key (path) to the segmentation JSON file
        output_s3_bucket: S3 bucket to upload results to (default: same as input bucket)
        output_s3_prefix: S3 prefix for output files (default: same structure as input)
        
    Returns:
        tuple: (success: bool, status: str) where status is 'processed', 'already_exists', or 'failed'
    """
    print(f"\n{'='*80}")
    print(f"Processing metrics for: s3://{bucket_name}/{s3_key}")
    print(f"{'='*80}")
    
    # Parse S3 key to extract components
    key_parts = s3_key.split('/')
    procedure_id = key_parts[0] if len(key_parts) > 0 else None
    video_id = key_parts[1] if len(key_parts) > 1 else None
    filename = key_parts[-1] if len(key_parts) > 0 else os.path.basename(s3_key)
    clip_id = filename.replace('_segmentation.json', '') if filename.endswith('_segmentation.json') else filename
    
    # Determine output bucket and prefix
    output_bucket = output_s3_bucket if output_s3_bucket else bucket_name
    if output_s3_prefix:
        base_prefix = output_s3_prefix.rstrip('/')
    else:
        base_prefix = f"{procedure_id}/{video_id}"
    
    # Check if outputs already exist
    print("Checking if metrics outputs already exist...")
    if check_metrics_outputs_exist(s3_client, output_bucket, base_prefix, clip_id):
        print(f"  Metrics outputs already exist for {clip_id}")
        print(f"  Skipping processing (outputs found in s3://{output_bucket}/{base_prefix}/)")
        return (True, 'already_exists')
    
    print(f"  Metrics outputs not found, proceeding with processing...")
    
    # Create temporary directory for processing
    with tempfile.TemporaryDirectory() as temp_dir:
        # Download segmentation file
        seg_local_path = os.path.join(temp_dir, filename)
        print(f"Downloading segmentation file...")
        if not download_file_from_s3(s3_client, bucket_name, s3_key, seg_local_path):
            print("Failed to download segmentation file")
            return (False, 'failed')
        
        # Try to download optical flow file
        # Prefer _optical_flow.json over _v2_optical_flow.json
        # First, try _optical_flow.json (remove _v2_segmentation.json or _segmentation.json and append _optical_flow.json)
        base_key = s3_key
        if base_key.endswith('_v2_segmentation.json'):
            base_key = base_key.replace('_v2_segmentation.json', '')
        elif base_key.endswith('_segmentation.json'):
            base_key = base_key.replace('_segmentation.json', '')
        
        optical_flow_key = None
        optical_flow_local_path = None
        optical_flow_exists = False
        
        # Try _optical_flow.json first (preferred)
        preferred_optical_flow_key = f"{base_key}_optical_flow.json"
        try:
            s3_client.head_object(Bucket=bucket_name, Key=preferred_optical_flow_key)
            optical_flow_key = preferred_optical_flow_key
            optical_flow_local_path = os.path.join(temp_dir, os.path.basename(optical_flow_key))
            print(f"Found preferred optical flow file: {optical_flow_key}")
            print(f"Downloading optical flow file...")
            if download_file_from_s3(s3_client, bucket_name, optical_flow_key, optical_flow_local_path):
                optical_flow_exists = True
        except:
            # If preferred file doesn't exist, try _v2_optical_flow.json
            fallback_optical_flow_key = f"{base_key}_v2_optical_flow.json"
            try:
                s3_client.head_object(Bucket=bucket_name, Key=fallback_optical_flow_key)
                optical_flow_key = fallback_optical_flow_key
                optical_flow_local_path = os.path.join(temp_dir, os.path.basename(optical_flow_key))
                print(f"Found fallback optical flow file: {optical_flow_key}")
                print(f"Downloading optical flow file...")
                if download_file_from_s3(s3_client, bucket_name, optical_flow_key, optical_flow_local_path):
                    optical_flow_exists = True
            except:
                print(f"  Optical flow file not found (tried {preferred_optical_flow_key} and {fallback_optical_flow_key})")
                print(f"  Continuing without optical flow data...")
        
        # Create output directory
        metrics_dir = os.path.join(temp_dir, "metrics")
        os.makedirs(metrics_dir, exist_ok=True)
        
        # Initialize metrics extractor
        extractor = PerformanceMetricsExtractor()
        
        # Load segmentation data
        frame_data = extractor.load_segmentation_data(seg_local_path)
        if not frame_data:
            print("No segmentation data found. Skipping...")
            return (False, 'failed')
        
        # Load optical flow data if available
        if optical_flow_exists:
            extractor.optical_flow_data = extractor.load_optical_flow_data(optical_flow_local_path)
        else:
            extractor.optical_flow_data = {}
        
        # Track objects and calculate metrics
        object_tracks = extractor.track_objects_across_frames(frame_data)
        
        # Save metrics
        extractor.save_metrics_to_csv(metrics_dir)
        
        # Generate summary report
        video_id_for_report = extractor.extract_video_id_from_path(seg_local_path)
        extractor.generate_summary_report(metrics_dir, video_id_for_report)
        
        # Upload results to S3 (next to the segmentation file)
        print(f"\nUploading results to s3://{output_bucket}/{base_prefix}/...")
        
        # Upload all files in metrics directory, saving them next to the segmentation file
        for root, dirs, files in os.walk(metrics_dir):
            for file in files:
                local_file_path = os.path.join(root, file)
                
                # Map file names to S3 keys (save in same directory as segmentation file)
                if file == 'frame_metrics.csv':
                    s3_output_key = f"{base_prefix}/{clip_id}_frame_metrics.csv"
                elif file == 'object_metrics.csv':
                    s3_output_key = f"{base_prefix}/{clip_id}_object_metrics.csv"
                elif file == 'performance_report.txt':
                    s3_output_key = f"{base_prefix}/{clip_id}_performance_report.txt"
                else:
                    # For any other files, use the original filename with clip_id prefix
                    s3_output_key = f"{base_prefix}/{clip_id}_{file}"
                
                s3_output_key = s3_output_key.replace('\\', '/')
                
                if upload_file_to_s3(s3_client, output_bucket, local_file_path, s3_output_key):
                    print(f"  ✓ Uploaded: {s3_output_key}")
                else:
                    print(f"  ✗ Failed to upload: {s3_output_key}")
        
        print(f"Metrics processing completed for: s3://{bucket_name}/{s3_key}")
        return (True, 'processed')


def scan_s3_bucket_for_segmentation_files(bucket_name, prefix='', s3_client=None):
    """
    Scan S3 bucket for all segmentation JSON files.
    
    Args:
        bucket_name: S3 bucket name
        prefix: Optional prefix to limit search
        s3_client: Optional boto3 S3 client
        
    Returns:
        list: List of S3 keys (paths) to segmentation files
    """
    if s3_client is None:
        s3_client = boto3.client('s3')
    
    segmentation_files = []
    
    print(f"Scanning S3 bucket: s3://{bucket_name}/{prefix}")
    print("Searching for segmentation JSON files...")
    
    try:
        paginator = s3_client.get_paginator('list_objects_v2')
        pages = paginator.paginate(Bucket=bucket_name, Prefix=prefix)
        
        for page in pages:
            if 'Contents' in page:
                for obj in page['Contents']:
                    key = obj['Key']
                    if key.endswith('_segmentation.json'):
                        segmentation_files.append(key)
        
        print(f"Found {len(segmentation_files)} segmentation files")
        return segmentation_files
        
    except Exception as e:
        print(f"Error scanning S3 bucket: {e}")
        return []


def main():
    """
    Main function to process metrics for segmentation files in S3.
    """
    global SAVE_METRICS
    
    parser = argparse.ArgumentParser(description='Extract performance metrics from segmentation JSON files in S3 (SageMaker version)')
    parser.add_argument('--bucket', type=str, default=DEFAULT_S3_BUCKET,
                       help=f'S3 bucket name containing segmentation files (default: {DEFAULT_S3_BUCKET})')
    parser.add_argument('--prefix', type=str, default='',
                       help='S3 prefix to limit search (e.g., "procedure_id/" or "procedure_id/video_id/")')
    parser.add_argument('--output-bucket', type=str, default=None,
                       help='S3 bucket to upload results to (default: same as input bucket)')
    parser.add_argument('--output-prefix', type=str, default=None,
                       help='S3 prefix for output files (default: same directory as segmentation file, e.g., "procedure_id/video_id/")')
    parser.add_argument('--save-metrics', action='store_true', default=SAVE_METRICS,
                       help='Save metrics to CSV (default: True)')
    parser.add_argument('--no-save-metrics', action='store_false', dest='save_metrics',
                       help='Skip saving metrics to CSV')
    parser.add_argument('--s3-key', type=str, default=None,
                       help='Process a single S3 key (overrides --prefix)')
    
    args = parser.parse_args()
    
    SAVE_METRICS = args.save_metrics
    
    print("Performance Metrics Extractor (SageMaker Version)")
    print("="*80)
    print(f"S3 Bucket: {args.bucket}")
    if args.prefix:
        print(f"Prefix: {args.prefix}")
    if args.output_bucket:
        print(f"Output Bucket: {args.output_bucket}")
    if args.output_prefix:
        print(f"Output Prefix: {args.output_prefix}")
    print(f"Metrics saving: {'Enabled' if SAVE_METRICS else 'Disabled'}")
    print("="*80)
    
    # Initialize S3 client
    try:
        s3_client = boto3.client('s3')
        s3_client.head_bucket(Bucket=args.bucket)
        print(f"Successfully connected to S3 bucket: {args.bucket}")
    except Exception as e:
        print(f"Error connecting to S3 bucket {args.bucket}: {e}")
        print("Please check your AWS credentials and bucket name.")
        return
    
    # Process single file or scan for files
    if args.s3_key:
        # Process single file
        segmentation_keys = [args.s3_key]
    else:
        # Scan for all segmentation files
        segmentation_keys = scan_s3_bucket_for_segmentation_files(args.bucket, args.prefix, s3_client)
    
    if not segmentation_keys:
        print("No segmentation files found!")
        return
    
    # Sort files to ensure consistent ordering across runs
    segmentation_keys = sorted(segmentation_keys)
    
    print(f"Found {len(segmentation_keys)} segmentation files")
    print(f"Scanning and processing files that haven't been processed yet...")
    
    # Process each file
    successful_videos = 0
    failed_videos = 0
    skipped_videos = 0
    already_processed_videos = 0
    
    for idx, s3_key in enumerate(segmentation_keys, 1):
        print(f"\n[{idx}/{len(segmentation_keys)}] Processing: {s3_key}")
        
        try:
            success, status = process_single_video_metrics_from_s3(
                s3_client, 
                args.bucket, 
                s3_key,
                args.output_bucket,
                args.output_prefix
            )
            
            if status == 'processed':
                successful_videos += 1
                print(f"SUCCESS: Metrics extracted for {s3_key}")
            elif status == 'already_exists':
                already_processed_videos += 1
                print(f"SKIPPED: {s3_key} (metrics outputs already exist)")
            elif status == 'skipped':
                skipped_videos += 1
                print(f"SKIPPED: {s3_key}")
            else:  # status == 'failed'
                failed_videos += 1
                print(f"FAILED: Metrics extraction failed for {s3_key}")
                    
        except Exception as e:
            print(f"ERROR processing {s3_key}: {e}")
            import traceback
            traceback.print_exc()
            failed_videos += 1
            continue
    
    # Summary
    print(f"\n{'='*80}")
    print("METRICS EXTRACTION COMPLETED")
    print(f"{'='*80}")
    print(f"Total files found: {len(segmentation_keys)}")
    print(f"Successfully processed (new): {successful_videos}")
    print(f"Already processed (outputs exist): {already_processed_videos}")
    print(f"Skipped: {skipped_videos}")
    print(f"Failed: {failed_videos}")
    print(f"Metrics saving: {'Enabled' if SAVE_METRICS else 'Disabled'}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()

