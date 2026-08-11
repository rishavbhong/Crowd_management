"""
Crowd Visualization System for P2PNet.

Provides comprehensive visualization overlays for crowd analysis:
- Point overlays with confidence-based coloring
- Density heatmap overlay
- Congestion zone highlighting
- Region boundary drawing with per-region counts
- Analytics dashboard overlay (count, density, FPS)
- Video recording output
"""

import numpy as np
import cv2
from collections import deque


class CrowdVisualizer:
    """
    Real-time crowd visualization engine.
    
    Renders analytics overlays on video frames for monitoring
    and debugging crowd localization models.
    
    Args:
        image_shape: (H, W) of the frames
        heatmap_alpha: overlay transparency for density heatmap (0-1)
        point_radius: radius of drawn crowd points
        dashboard_position: 'top-left', 'top-right', 'bottom-left', 'bottom-right'
    """
    
    def __init__(self, image_shape=(720, 1280), heatmap_alpha=0.4,
                 point_radius=3, dashboard_position='top-left'):
        self.image_h, self.image_w = image_shape
        self.heatmap_alpha = heatmap_alpha
        self.point_radius = point_radius
        self.dashboard_position = dashboard_position
        
        # FPS tracking
        self.fps_history = deque(maxlen=30)
        self.video_writer = None
    
    # ------------------------------------------------------------------
    # Main Rendering
    # ------------------------------------------------------------------
    def render(self, frame, points, confidences=None, analytics_results=None,
              zones=None, show_points=True, show_heatmap=True,
              show_zones=True, show_dashboard=True, show_congestion=True,
              fps=None):
        """
        Render full analytics overlay on a frame.
        
        Args:
            frame: np.array [H, W, 3] BGR image
            points: np.array [N, 2] predicted point coordinates
            confidences: optional np.array [N] confidence scores
            analytics_results: dict from CrowdAnalytics.analyze()
            zones: dict of zone_name -> polygon vertices
            show_points: draw crowd point markers
            show_heatmap: overlay density heatmap
            show_zones: draw zone boundaries
            show_dashboard: show analytics dashboard
            show_congestion: highlight congestion hotspots
            fps: current FPS value
        
        Returns:
            rendered frame: np.array [H, W, 3] BGR
        """
        canvas = frame.copy()
        points = np.array(points, dtype=np.float32) if len(points) > 0 else np.empty((0, 2))
        
        # 1. Density heatmap overlay
        if show_heatmap and analytics_results and 'density_map' in analytics_results:
            canvas = self._draw_heatmap(canvas, analytics_results['density_map'])
        
        # 2. Zone boundaries
        if show_zones and zones:
            canvas = self._draw_zones(canvas, zones, analytics_results)
        
        # 3. Congestion hotspots
        if show_congestion and analytics_results and 'congestion_hotspots' in analytics_results:
            canvas = self._draw_congestion(canvas, analytics_results['congestion_hotspots'])
        
        # 4. Crowd points
        if show_points and len(points) > 0:
            canvas = self._draw_points(canvas, points, confidences)
        
        # 5. Dashboard overlay
        if show_dashboard:
            canvas = self._draw_dashboard(canvas, points, analytics_results, fps)
        
        return canvas
    
    # ------------------------------------------------------------------
    # Point Drawing
    # ------------------------------------------------------------------
    def _draw_points(self, frame, points, confidences=None):
        """Draw crowd points with confidence-based coloring."""
        for i, pt in enumerate(points):
            x, y = int(pt[0]), int(pt[1])
            
            if confidences is not None and len(confidences) > i:
                conf = float(confidences[i])
                # Color gradient: green (high conf) -> yellow -> red (low conf)
                color = self._confidence_color(conf)
            else:
                color = (0, 255, 0)  # default green
            
            cv2.circle(frame, (x, y), self.point_radius, color, -1)
            # Thin outline for visibility
            cv2.circle(frame, (x, y), self.point_radius, (0, 0, 0), 1)
        
        return frame
    
    def _confidence_color(self, confidence):
        """Map confidence [0,1] to BGR color: red(low) -> yellow(mid) -> green(high)."""
        if confidence > 0.75:
            # Green
            r, g, b = 0, 255, 0
        elif confidence > 0.5:
            # Yellow-green
            t = (confidence - 0.5) / 0.25
            r = int(255 * (1 - t))
            g = 255
            b = 0
        else:
            # Red-yellow
            t = confidence / 0.5
            r = 255
            g = int(255 * t)
            b = 0
        return (b, g, r)  # BGR
    
    # ------------------------------------------------------------------
    # Heatmap Overlay
    # ------------------------------------------------------------------
    def _draw_heatmap(self, frame, density_map):
        """Overlay density heatmap with jet colormap."""
        # Normalize density to 0-255
        density_vis = (density_map * 255).astype(np.uint8)
        
        # Resize if needed
        if density_vis.shape[:2] != frame.shape[:2]:
            density_vis = cv2.resize(density_vis, (frame.shape[1], frame.shape[0]))
        
        # Apply colormap
        heatmap = cv2.applyColorMap(density_vis, cv2.COLORMAP_JET)
        
        # Only overlay where density > 0 to keep background clear
        mask = density_vis > 5  # small threshold to avoid noise
        mask_3d = np.stack([mask] * 3, axis=-1)
        
        blended = frame.copy()
        blended[mask_3d] = cv2.addWeighted(
            frame, 1 - self.heatmap_alpha, heatmap, self.heatmap_alpha, 0
        )[mask_3d]
        
        return blended
    
    # ------------------------------------------------------------------
    # Zone Drawing
    # ------------------------------------------------------------------
    def _draw_zones(self, frame, zones, analytics_results=None):
        """Draw zone boundaries with labels and per-zone counts."""
        zone_colors = [
            (255, 165, 0), (0, 255, 255), (255, 0, 255),
            (0, 165, 255), (255, 255, 0), (128, 0, 255),
        ]
        
        for i, (name, polygon) in enumerate(zones.items()):
            color = zone_colors[i % len(zone_colors)]
            pts = np.array(polygon, dtype=np.int32)
            
            # Draw polygon outline
            cv2.polylines(frame, [pts], True, color, 2)
            
            # Semi-transparent fill
            overlay = frame.copy()
            cv2.fillPoly(overlay, [pts], color)
            frame = cv2.addWeighted(frame, 0.85, overlay, 0.15, 0)
            
            # Zone label with count
            centroid = pts.mean(axis=0).astype(int)
            label = name
            if analytics_results and 'zones' in analytics_results:
                zone_data = analytics_results['zones'].get(name, {})
                count = zone_data.get('count', 0)
                congestion = zone_data.get('congestion_level', 'low')
                label = f"{name}: {count}"
                
                # Color code by congestion
                if congestion == 'critical':
                    label_bg = (0, 0, 200)
                elif congestion == 'high':
                    label_bg = (0, 100, 255)
                else:
                    label_bg = (0, 150, 0)
            else:
                label_bg = (80, 80, 80)
            
            # Draw label background
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, 
                         (centroid[0] - tw//2 - 4, centroid[1] - th - 6),
                         (centroid[0] + tw//2 + 4, centroid[1] + 4),
                         label_bg, -1)
            cv2.putText(frame, label, (centroid[0] - tw//2, centroid[1]),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame
    
    # ------------------------------------------------------------------
    # Congestion Highlighting
    # ------------------------------------------------------------------
    def _draw_congestion(self, frame, hotspots):
        """Highlight congestion hotspots with pulsing circles."""
        for (cx, cy, area) in hotspots:
            radius = max(int(np.sqrt(area / np.pi)), 20)
            # Red pulsing circle
            cv2.circle(frame, (cx, cy), radius, (0, 0, 255), 2)
            cv2.circle(frame, (cx, cy), radius + 5, (0, 0, 200), 1)
            # Warning icon
            cv2.putText(frame, "!", (cx - 5, cy + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return frame
    
    # ------------------------------------------------------------------
    # Dashboard Overlay
    # ------------------------------------------------------------------
    def _draw_dashboard(self, frame, points, analytics_results=None, fps=None):
        """Draw analytics dashboard panel."""
        count = len(points) if points is not None else 0
        
        # Build info lines
        lines = [f"Count: {count}"]
        
        if analytics_results:
            congestion = analytics_results.get('congestion_level', 'N/A')
            lines.append(f"Congestion: {congestion}")
            
            temporal = analytics_results.get('temporal', {})
            trend = temporal.get('count_trend', 'N/A')
            avg_count = temporal.get('count_avg', 0)
            lines.append(f"Trend: {trend}")
            lines.append(f"Avg: {avg_count:.0f}")
            
            movement = analytics_results.get('movement_trend', (0, 0))
            if abs(movement[0]) > 1 or abs(movement[1]) > 1:
                lines.append(f"Flow: ({movement[0]:.1f}, {movement[1]:.1f})")
        
        if fps is not None:
            lines.append(f"FPS: {fps:.1f}")
        
        # Dashboard dimensions
        line_height = 28
        padding = 10
        panel_w = 220
        panel_h = padding * 2 + line_height * len(lines)
        
        # Position
        if self.dashboard_position == 'top-left':
            x0, y0 = 10, 10
        elif self.dashboard_position == 'top-right':
            x0, y0 = frame.shape[1] - panel_w - 10, 10
        elif self.dashboard_position == 'bottom-left':
            x0, y0 = 10, frame.shape[0] - panel_h - 10
        else:
            x0, y0 = frame.shape[1] - panel_w - 10, frame.shape[0] - panel_h - 10
        
        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (0, 0, 0), -1)
        frame = cv2.addWeighted(frame, 0.6, overlay, 0.4, 0)
        
        # Border
        cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + panel_h), (0, 200, 255), 1)
        
        # Title bar
        cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + line_height), (0, 120, 180), -1)
        cv2.putText(frame, "CROWD ANALYTICS", (x0 + 10, y0 + 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Info lines
        for i, line in enumerate(lines):
            y = y0 + line_height + padding + i * line_height
            
            # Color code certain values
            color = (255, 255, 255)
            if 'critical' in line.lower():
                color = (0, 0, 255)
            elif 'high' in line.lower():
                color = (0, 140, 255)
            elif 'increasing' in line.lower():
                color = (0, 200, 255)
            elif 'decreasing' in line.lower():
                color = (0, 255, 100)
            
            cv2.putText(frame, line, (x0 + padding, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        return frame
    
    # ------------------------------------------------------------------
    # Video Writer
    # ------------------------------------------------------------------
    def start_recording(self, output_path, fps=30.0):
        """Start recording output to video file."""
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.video_writer = cv2.VideoWriter(
            output_path, fourcc, fps, (self.image_w, self.image_h)
        )
        print(f"Recording started: {output_path}")
    
    def write_frame(self, frame):
        """Write a rendered frame to the video file."""
        if self.video_writer is not None:
            self.video_writer.write(frame)
    
    def stop_recording(self):
        """Stop and finalize video recording."""
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
            print("Recording stopped.")
