"""
Crowd Analytics Engine for P2PNet.

Provides real-time crowd analysis from predicted point locations:
- Total crowd count
- Density heatmap generation (Gaussian KDE)
- Congestion hotspot detection
- Region-wise counting (polygon-based zones)
- Temporal density tracking (rolling statistics)
- Movement trend estimation

Usage:
    analytics = CrowdAnalytics(image_shape=(1080, 1920))
    analytics.add_zone('platform_1', [(100,100), (500,100), (500,600), (100,600)])
    
    results = analytics.analyze(predicted_points, confidences)
    # results['total_count'], results['density_map'], results['zones'], ...
"""

import numpy as np
import cv2
from collections import deque


class CrowdAnalytics:
    """
    Real-time crowd analytics from predicted point locations.
    
    Args:
        image_shape: (H, W) of the input image
        density_sigma: Gaussian sigma for density heatmap (default: 15)
        congestion_threshold: density threshold for congestion detection (default: 0.5)
        history_length: number of frames to keep for temporal tracking (default: 30)
    """
    
    def __init__(self, image_shape=(720, 1280), density_sigma=15,
                 congestion_threshold=0.5, history_length=30):
        self.image_h, self.image_w = image_shape
        self.density_sigma = density_sigma
        self.congestion_threshold = congestion_threshold
        self.history_length = history_length
        
        # Polygon-based analytics zones
        self.zones = {}  # name -> np.array of polygon vertices
        
        # Temporal tracking
        self.count_history = deque(maxlen=history_length)
        self.density_history = deque(maxlen=history_length)
        self.centroid_history = deque(maxlen=history_length)
    
    # ------------------------------------------------------------------
    # Zone Management
    # ------------------------------------------------------------------
    def add_zone(self, name, polygon_points):
        """
        Add a named analytics zone defined by polygon vertices.
        
        Args:
            name: zone identifier string
            polygon_points: list of (x, y) tuples defining the polygon
        """
        self.zones[name] = np.array(polygon_points, dtype=np.int32)
    
    def remove_zone(self, name):
        """Remove a named analytics zone."""
        self.zones.pop(name, None)
    
    def load_zones_from_config(self, config_path):
        """Load zones from a JSON configuration file."""
        import json
        with open(config_path, 'r') as f:
            config = json.load(f)
        for zone in config.get('zones', []):
            self.add_zone(zone['name'], zone['points'])
    
    # ------------------------------------------------------------------
    # Core Analysis
    # ------------------------------------------------------------------
    def analyze(self, points, confidences=None):
        """
        Run full analytics on predicted crowd points.
        
        Args:
            points: np.array of shape [N, 2] with (x, y) coordinates
            confidences: optional np.array of shape [N] with confidence scores
        
        Returns:
            dict with analytics results:
                - total_count: int
                - density_map: np.array [H, W] normalized density heatmap
                - congestion_map: np.array [H, W] binary congestion mask
                - congestion_hotspots: list of (cx, cy, area) hotspot centroids
                - zones: dict of zone_name -> {count, density_mean, congestion_level}
                - temporal: dict with rolling statistics
                - movement_trend: (dx, dy) average movement vector
        """
        points = np.array(points, dtype=np.float32) if not isinstance(points, np.ndarray) else points
        
        if len(points) == 0:
            return self._empty_results()
        
        # Clamp points to image bounds
        points[:, 0] = np.clip(points[:, 0], 0, self.image_w - 1)
        points[:, 1] = np.clip(points[:, 1], 0, self.image_h - 1)
        
        results = {}
        
        # 1. Total count
        results['total_count'] = len(points)
        
        # 2. Density heatmap
        results['density_map'] = self._generate_density_map(points)
        
        # 3. Congestion detection
        results['congestion_map'] = (results['density_map'] > self.congestion_threshold).astype(np.uint8)
        results['congestion_hotspots'] = self._detect_hotspots(results['congestion_map'])
        results['congestion_level'] = self._compute_congestion_level(results['density_map'])
        
        # 4. Region-wise counting
        results['zones'] = self._analyze_zones(points, results['density_map'])
        
        # 5. Temporal tracking
        self.count_history.append(results['total_count'])
        self.density_history.append(np.mean(results['density_map']))
        centroid = np.mean(points, axis=0) if len(points) > 0 else np.array([0, 0])
        self.centroid_history.append(centroid)
        
        results['temporal'] = self._compute_temporal_stats()
        
        # 6. Movement trend
        results['movement_trend'] = self._estimate_movement_trend()
        
        return results
    
    def _empty_results(self):
        """Return empty results when no points are detected."""
        return {
            'total_count': 0,
            'density_map': np.zeros((self.image_h, self.image_w), dtype=np.float32),
            'congestion_map': np.zeros((self.image_h, self.image_w), dtype=np.uint8),
            'congestion_hotspots': [],
            'congestion_level': 'low',
            'zones': {name: {'count': 0, 'density_mean': 0.0, 'congestion_level': 'low'} 
                     for name in self.zones},
            'temporal': {'count_avg': 0, 'count_trend': 'stable', 'density_avg': 0},
            'movement_trend': (0, 0),
        }
    
    # ------------------------------------------------------------------
    # Density Map Generation
    # ------------------------------------------------------------------
    def _generate_density_map(self, points):
        """
        Generate density heatmap using Gaussian KDE.
        
        Uses a fast approach: place impulses at point locations,
        then convolve with a Gaussian kernel.
        """
        # Work at reduced resolution for speed, then upscale
        scale = 4
        h, w = self.image_h // scale, self.image_w // scale
        density = np.zeros((h, w), dtype=np.float32)
        
        for pt in points:
            x = int(pt[0] / scale)
            y = int(pt[1] / scale)
            if 0 <= x < w and 0 <= y < h:
                density[y, x] += 1.0
        
        # Gaussian blur
        sigma_scaled = max(self.density_sigma / scale, 1)
        ksize = int(6 * sigma_scaled + 1)
        if ksize % 2 == 0:
            ksize += 1
        density = cv2.GaussianBlur(density, (ksize, ksize), sigma_scaled)
        
        # Normalize to [0, 1]
        max_val = density.max()
        if max_val > 0:
            density = density / max_val
        
        # Upscale back to original resolution
        density = cv2.resize(density, (self.image_w, self.image_h), interpolation=cv2.INTER_LINEAR)
        
        return density
    
    # ------------------------------------------------------------------
    # Congestion Detection
    # ------------------------------------------------------------------
    def _detect_hotspots(self, congestion_map):
        """Find congestion hotspot centroids from binary congestion map."""
        hotspots = []
        contours, _ = cv2.findContours(
            congestion_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 100:  # minimum area threshold
                M = cv2.moments(cnt)
                if M['m00'] > 0:
                    cx = int(M['m10'] / M['m00'])
                    cy = int(M['m01'] / M['m00'])
                    hotspots.append((cx, cy, int(area)))
        return hotspots
    
    def _compute_congestion_level(self, density_map):
        """Classify overall congestion level."""
        mean_density = np.mean(density_map)
        if mean_density > 0.3:
            return 'critical'
        elif mean_density > 0.15:
            return 'high'
        elif mean_density > 0.05:
            return 'moderate'
        else:
            return 'low'
    
    # ------------------------------------------------------------------
    # Region-wise Analysis
    # ------------------------------------------------------------------
    def _analyze_zones(self, points, density_map):
        """Analyze each defined zone: count, density, congestion."""
        zone_results = {}
        
        for name, polygon in self.zones.items():
            # Point-in-polygon test
            mask = np.zeros((self.image_h, self.image_w), dtype=np.uint8)
            cv2.fillPoly(mask, [polygon], 1)
            
            # Count points inside zone
            count = 0
            for pt in points:
                x, y = int(pt[0]), int(pt[1])
                if 0 <= x < self.image_w and 0 <= y < self.image_h:
                    if mask[y, x] > 0:
                        count += 1
            
            # Average density in zone
            zone_density = density_map[mask > 0]
            density_mean = float(np.mean(zone_density)) if len(zone_density) > 0 else 0.0
            
            # Zone congestion level
            if density_mean > 0.3:
                congestion = 'critical'
            elif density_mean > 0.15:
                congestion = 'high'
            elif density_mean > 0.05:
                congestion = 'moderate'
            else:
                congestion = 'low'
            
            zone_results[name] = {
                'count': count,
                'density_mean': density_mean,
                'congestion_level': congestion,
            }
        
        return zone_results
    
    # ------------------------------------------------------------------
    # Temporal Statistics
    # ------------------------------------------------------------------
    def _compute_temporal_stats(self):
        """Compute rolling temporal statistics."""
        counts = list(self.count_history)
        densities = list(self.density_history)
        
        stats = {
            'count_avg': float(np.mean(counts)) if counts else 0,
            'count_std': float(np.std(counts)) if counts else 0,
            'count_min': int(min(counts)) if counts else 0,
            'count_max': int(max(counts)) if counts else 0,
            'density_avg': float(np.mean(densities)) if densities else 0,
        }
        
        # Trend detection (comparing recent to older)
        if len(counts) >= 10:
            recent = np.mean(counts[-5:])
            older = np.mean(counts[:5])
            if recent > older * 1.1:
                stats['count_trend'] = 'increasing'
            elif recent < older * 0.9:
                stats['count_trend'] = 'decreasing'
            else:
                stats['count_trend'] = 'stable'
        else:
            stats['count_trend'] = 'stable'
        
        return stats
    
    # ------------------------------------------------------------------
    # Movement Estimation
    # ------------------------------------------------------------------
    def _estimate_movement_trend(self):
        """Estimate average crowd movement from centroid shifts."""
        centroids = list(self.centroid_history)
        if len(centroids) < 2:
            return (0.0, 0.0)
        
        # Average displacement over recent frames
        displacements = []
        for i in range(1, min(10, len(centroids))):
            dx = centroids[-i][0] - centroids[-i-1][0] if len(centroids) > i else 0
            dy = centroids[-i][1] - centroids[-i-1][1] if len(centroids) > i else 0
            displacements.append((dx, dy))
        
        if displacements:
            avg_dx = float(np.mean([d[0] for d in displacements]))
            avg_dy = float(np.mean([d[1] for d in displacements]))
            return (avg_dx, avg_dy)
        return (0.0, 0.0)
