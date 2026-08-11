"""
Temporal Consistency Module for P2PNet.

Provides lightweight temporal support for video inference:
- TemporalSmoother: EMA-based point location smoothing across frames
- CentroidTracker: simple distance-based frame-to-frame point association
- ByteTrack-compatible output formatting

NOT a full tracking system — designed to reduce frame-to-frame jitter
in video inference without the overhead of a tracker.
"""

import numpy as np
from collections import OrderedDict, deque


class TemporalSmoother:
    """
    Exponential Moving Average smoother for crowd point predictions.
    
    Reduces jitter in video inference by smoothing predicted point
    locations across consecutive frames.
    
    Args:
        alpha: smoothing factor (0 = full smoothing, 1 = no smoothing)
        max_distance: maximum distance to match points across frames (pixels)
        min_frames: minimum frames a point must persist before being reported
    """
    
    def __init__(self, alpha=0.4, max_distance=50.0, min_frames=2):
        self.alpha = alpha
        self.max_distance = max_distance
        self.min_frames = min_frames
        
        # Tracked point state: {id: {'pos': [x,y], 'smoothed': [x,y], 'age': int, 'conf': float}}
        self.tracked_points = OrderedDict()
        self.next_id = 0
        self.prev_points = None
    
    def update(self, points, confidences=None):
        """
        Update smoother with new frame predictions.
        
        Args:
            points: np.array [N, 2] predicted point coordinates
            confidences: optional np.array [N] confidence scores
        
        Returns:
            smoothed_points: np.array [M, 2] temporally smoothed points
            smoothed_confs: np.array [M] smoothed confidence scores
            point_ids: np.array [M] persistent point IDs
        """
        points = np.array(points, dtype=np.float32)
        if confidences is None:
            confidences = np.ones(len(points), dtype=np.float32)
        else:
            confidences = np.array(confidences, dtype=np.float32)
        
        if len(points) == 0:
            self.tracked_points.clear()
            return np.empty((0, 2)), np.empty(0), np.empty(0, dtype=int)
        
        if len(self.tracked_points) == 0:
            # First frame — initialize all points
            for i, (pt, conf) in enumerate(zip(points, confidences)):
                self._register_point(pt, conf)
        else:
            # Match current points to tracked points
            self._match_and_update(points, confidences)
        
        # Collect smoothed output (only points that survived min_frames)
        out_points = []
        out_confs = []
        out_ids = []
        for pid, state in self.tracked_points.items():
            if state['age'] >= self.min_frames:
                out_points.append(state['smoothed'])
                out_confs.append(state['conf'])
                out_ids.append(pid)
        
        if out_points:
            return (np.array(out_points), np.array(out_confs), np.array(out_ids))
        return (np.empty((0, 2)), np.empty(0), np.empty(0, dtype=int))
    
    def _register_point(self, pos, conf):
        """Register a new tracked point."""
        self.tracked_points[self.next_id] = {
            'pos': pos.copy(),
            'smoothed': pos.copy(),
            'age': 1,
            'conf': float(conf),
            'missed': 0,
        }
        self.next_id += 1
    
    def _match_and_update(self, points, confidences):
        """Match new detections to existing tracked points using greedy nearest-neighbor."""
        tracked_ids = list(self.tracked_points.keys())
        tracked_positions = np.array([self.tracked_points[pid]['smoothed'] for pid in tracked_ids])
        
        # Compute distance matrix
        if len(tracked_positions) > 0 and len(points) > 0:
            # [num_tracked, num_new]
            dists = np.linalg.norm(
                tracked_positions[:, None, :] - points[None, :, :], axis=2
            )
            
            used_new = set()
            used_tracked = set()
            
            # Greedy matching: find closest pairs
            flat_indices = np.argsort(dists.ravel())
            for flat_idx in flat_indices:
                t_idx = flat_idx // len(points)
                n_idx = flat_idx % len(points)
                
                if t_idx in used_tracked or n_idx in used_new:
                    continue
                
                if dists[t_idx, n_idx] > self.max_distance:
                    break  # All remaining are too far
                
                # Match found — update with EMA
                pid = tracked_ids[t_idx]
                state = self.tracked_points[pid]
                state['pos'] = points[n_idx].copy()
                state['smoothed'] = (self.alpha * points[n_idx] + 
                                    (1 - self.alpha) * state['smoothed'])
                state['conf'] = (self.alpha * confidences[n_idx] + 
                                (1 - self.alpha) * state['conf'])
                state['age'] += 1
                state['missed'] = 0
                
                used_tracked.add(t_idx)
                used_new.add(n_idx)
            
            # Handle unmatched tracked points — increment missed counter
            for t_idx in range(len(tracked_ids)):
                if t_idx not in used_tracked:
                    pid = tracked_ids[t_idx]
                    self.tracked_points[pid]['missed'] += 1
            
            # Register unmatched new points
            for n_idx in range(len(points)):
                if n_idx not in used_new:
                    self._register_point(points[n_idx], confidences[n_idx])
        else:
            # No tracked points — register all
            for pt, conf in zip(points, confidences):
                self._register_point(pt, conf)
        
        # Remove points that have been missing too long
        to_remove = [pid for pid, state in self.tracked_points.items() 
                     if state['missed'] > 3]
        for pid in to_remove:
            del self.tracked_points[pid]
    
    def reset(self):
        """Reset all tracked state."""
        self.tracked_points.clear()
        self.next_id = 0


class CentroidTracker:
    """
    Simple centroid-based tracker for crowd point association.
    
    Associates detected points across frames using distance-based matching.
    Maintains persistent IDs for each tracked entity.
    
    Compatible with ByteTrack output format for downstream integration.
    
    Args:
        max_disappeared: frames before a tracked point is deregistered
        max_distance: maximum matching distance in pixels
    """
    
    def __init__(self, max_disappeared=5, max_distance=60.0):
        self.next_id = 0
        self.objects = OrderedDict()      # id -> centroid
        self.disappeared = OrderedDict()  # id -> count of disappeared frames
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.trajectories = {}  # id -> deque of positions
        self.trajectory_len = 30
    
    def register(self, centroid):
        """Register a new object with a unique ID."""
        self.objects[self.next_id] = centroid
        self.disappeared[self.next_id] = 0
        self.trajectories[self.next_id] = deque(maxlen=self.trajectory_len)
        self.trajectories[self.next_id].append(centroid.copy())
        self.next_id += 1
    
    def deregister(self, object_id):
        """Remove a tracked object."""
        del self.objects[object_id]
        del self.disappeared[object_id]
        del self.trajectories[object_id]
    
    def update(self, points):
        """
        Update tracker with new detections.
        
        Args:
            points: np.array [N, 2] detected point coordinates
        
        Returns:
            objects: OrderedDict of {id: centroid} for all active tracks
        """
        points = np.array(points, dtype=np.float32)
        
        # No detections — mark all as disappeared
        if len(points) == 0:
            for oid in list(self.disappeared.keys()):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    self.deregister(oid)
            return self.objects
        
        # No existing objects — register all
        if len(self.objects) == 0:
            for pt in points:
                self.register(pt)
            return self.objects
        
        # Match existing objects to new detections
        object_ids = list(self.objects.keys())
        object_centroids = np.array(list(self.objects.values()))
        
        # Distance matrix [num_objects, num_detections]
        dists = np.linalg.norm(
            object_centroids[:, None, :] - points[None, :, :], axis=2
        )
        
        # Greedy matching by minimum distance
        rows = dists.min(axis=1).argsort()
        cols = dists.argmin(axis=1)[rows]
        
        used_rows = set()
        used_cols = set()
        
        for (row, col) in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            if dists[row, col] > self.max_distance:
                continue
            
            oid = object_ids[row]
            self.objects[oid] = points[col]
            self.trajectories[oid].append(points[col].copy())
            self.disappeared[oid] = 0
            used_rows.add(row)
            used_cols.add(col)
        
        # Handle unmatched objects
        for row in range(len(object_ids)):
            if row not in used_rows:
                oid = object_ids[row]
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    self.deregister(oid)
        
        # Register unmatched detections
        for col in range(len(points)):
            if col not in used_cols:
                self.register(points[col])
        
        return self.objects
    
    def get_trajectories(self):
        """Get all active trajectories."""
        return {oid: list(traj) for oid, traj in self.trajectories.items()}
    
    def to_bytetrack_format(self):
        """
        Export current tracks in ByteTrack-compatible format.
        
        Returns:
            list of [x, y, w, h, id, conf] for each tracked object.
            Since we track points (not boxes), w and h are set to 1.
        """
        results = []
        for oid, centroid in self.objects.items():
            results.append([
                float(centroid[0]),  # x
                float(centroid[1]),  # y
                1.0,                # w (point)
                1.0,                # h (point)
                int(oid),           # track ID
                1.0,                # confidence
            ])
        return results
    
    def reset(self):
        """Reset tracker state."""
        self.objects.clear()
        self.disappeared.clear()
        self.trajectories.clear()
        self.next_id = 0
