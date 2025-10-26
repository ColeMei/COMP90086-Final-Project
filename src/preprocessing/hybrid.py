"""
Hybrid preprocessing: Object Detection + SLIC-based Segmentation.

This adapts the team's final submission (hybrid.py) into our project
structure, producing outputs compatible with the preprocessed data loader:

results/preprocessing/hybrid/{split}/{split}_{dish_id}_food_only.png
results/preprocessing/hybrid/{split}/{split}_{dish_id}_food_only_depth.png
results/preprocessing/hybrid/{split}/{split}_{dish_id}_food_mask.png
"""

from pathlib import Path
from typing import Dict

import cv2
import numpy as np
from tqdm import tqdm


class SLICExpertSegmentation:
    """
    Food segmentation using SLIC superpixels + expert rules (color + depth).
    """

    def __init__(self, n_segments: int, compactness: float, sigma: float, scale_factor: float):
        self.n_segments = n_segments
        self.compactness = compactness
        self.sigma = sigma
        self.scale_factor = scale_factor

    def segment(self, rgb_img: np.ndarray, depth_img: np.ndarray) -> Dict[str, np.ndarray]:
        from skimage.segmentation import slic

        original_h, original_w = rgb_img.shape[:2]

        if self.scale_factor != 1.0:
            new_h = int(original_h * self.scale_factor)
            new_w = int(original_w * self.scale_factor)
            rgb_img = cv2.resize(rgb_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            depth_img = cv2.resize(depth_img, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

        segments = slic(
            rgb_img,
            n_segments=self.n_segments,
            compactness=self.compactness,
            sigma=self.sigma,
            start_label=0,
        )

        mask_map = self._detect_food_regions(rgb_img, segments, depth_img)

        if self.scale_factor != 1.0:
            segments = cv2.resize(segments, (original_w, original_h), interpolation=cv2.INTER_NEAREST)
            mask_map = cv2.resize(mask_map, (original_w, original_h), interpolation=cv2.INTER_NEAREST)

        return {"segments": segments, "mask_map": mask_map}

    def _detect_food_regions(self, rgb_img: np.ndarray, segments: np.ndarray, depth_img: np.ndarray) -> np.ndarray:
        h, w = rgb_img.shape[:2]
        mask_map = np.zeros((h, w), dtype=np.uint8)
        lab_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2LAB)
        unique_labels = np.unique(segments)

        for label in unique_labels:
            region_mask = segments == label
            if not np.any(region_mask):
                continue

            color_feature = self._compute_region_color(region_mask, rgb_img, lab_img)
            depth_feature = self._compute_region_depth(region_mask, depth_img)

            if self._is_food_region(color_feature, depth_feature):
                mask_map[region_mask] = 255

        return mask_map

    def _compute_region_color(self, region_mask: np.ndarray, rgb_img: np.ndarray, lab_img: np.ndarray) -> Dict[str, float]:
        region_pixels = rgb_img[region_mask]
        region_lab_pixels = lab_img[region_mask]

        mean_rgb = np.mean(region_pixels, axis=0)
        mean_lab = np.mean(region_lab_pixels, axis=0)
        L, a, b = mean_lab
        color_richness = float(np.sqrt(a ** 2 + b ** 2))
        color_std = np.std(region_pixels, axis=0)
        texture_richness = float(np.mean(color_std))
        rgb_max = float(np.max(mean_rgb))
        rgb_min = float(np.min(mean_rgb))
        saturation = float((rgb_max - rgb_min) / (rgb_max + 1e-6))

        return {
            "L": float(L),
            "color_richness": color_richness,
            "texture_richness": texture_richness,
            "saturation": saturation,
        }

    def _compute_region_depth(self, region_mask: np.ndarray, depth_img: np.ndarray):
        region_depths = depth_img[region_mask]
        nonzero_depths = region_depths[region_depths > 0]
        global_nonzero_depths = depth_img[depth_img > 0]

        if len(nonzero_depths) == 0 or len(global_nonzero_depths) == 0:
            return None

        return {
            "mean_depth": float(np.mean(nonzero_depths)),
            "percentile_75": float(np.percentile(global_nonzero_depths, 75)),
        }

    def _is_food_region(self, color_feature: Dict[str, float], depth_feature) -> bool:
        is_food_color = False
        L = color_feature["L"]
        color_richness = color_feature["color_richness"]
        texture_richness = color_feature["texture_richness"]
        saturation = color_feature["saturation"]

        if saturation > 0.1 and 30 < L < 180 and color_richness > 10 and texture_richness > 8:
            is_food_color = True
        elif 25 < L < 80 and color_richness > 15 and texture_richness > 5:
            is_food_color = True
        elif 100 < L < 160 and saturation > 0.05 and color_richness > 8:
            is_food_color = True

        if depth_feature is not None:
            mean_depth = depth_feature["mean_depth"]
            if mean_depth < depth_feature["percentile_75"] and not is_food_color:
                if saturation > 0.05 and 25 < L < 200 and color_richness > 5 and texture_richness > 3:
                    is_food_color = True

        return is_food_color


class FoodObjectDetection:
    """Object detector (proposal generation + scoring + NMS)."""

    def __init__(
        self,
        min_box_area: int,
        max_box_area: int,
        nms_threshold: float,
        confidence_threshold: float,
        saturation_threshold: int,
        brightness_min: int,
        brightness_max: int,
    ):
        self.min_box_area = min_box_area
        self.max_box_area = max_box_area
        self.nms_threshold = nms_threshold
        self.confidence_threshold = confidence_threshold
        self.saturation_threshold = saturation_threshold
        self.brightness_min = brightness_min
        self.brightness_max = brightness_max

    def detect(self, rgb_image: np.ndarray, depth_image: np.ndarray) -> Dict:
        proposals = []
        proposals.extend(self._color_based_proposals(rgb_image))
        proposals.extend(self._depth_based_proposals(depth_image))
        filtered = self._filter_proposals(proposals)
        scored = self._score_proposals(filtered, rgb_image)
        final = self._apply_nms(scored)
        if not final:
            # Fallback: whole image
            h, w = rgb_image.shape[:2]
            final = [{"bbox": (0, 0, w, h), "confidence": 1.0}]
        largest = max(final, key=lambda x: x["bbox"][2] * x["bbox"][3])
        food_only = self._get_food_only_image(rgb_image, largest)
        return {"largest_proposal": largest, "food_only_rgb": food_only}

    def _color_based_proposals(self, rgb_image: np.ndarray):
        proposals = []
        hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)
        _, s, v = cv2.split(hsv)
        color_mask = (s > self.saturation_threshold) & (v > self.brightness_min) & (v < self.brightness_max)
        labels, _, stats, _ = cv2.connectedComponentsWithStats(color_mask.astype(np.uint8), connectivity=8)
        for i in range(1, labels):
            area = int(stats[i, cv2.CC_STAT_AREA])
            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            h = int(stats[i, cv2.CC_STAT_HEIGHT])
            proposals.append({"bbox": (x, y, w, h), "area": area})
        return proposals

    def _depth_based_proposals(self, depth_image: np.ndarray):
        proposals = []
        valid = depth_image > 0
        if not np.any(valid):
            return proposals
        depth_threshold = np.percentile(depth_image[valid], 75)
        depth_mask = (depth_image < depth_threshold) & valid
        labels, _, stats, _ = cv2.connectedComponentsWithStats(depth_mask.astype(np.uint8), connectivity=8)
        for i in range(1, labels):
            area = int(stats[i, cv2.CC_STAT_AREA])
            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            h = int(stats[i, cv2.CC_STAT_HEIGHT])
            proposals.append({"bbox": (x, y, w, h), "area": area})
        return proposals

    def _filter_proposals(self, proposals):
        filtered = []
        for p in proposals:
            a = p["area"]
            if self.min_box_area <= a <= self.max_box_area:
                filtered.append(p)
        return filtered

    def _score_proposals(self, proposals, rgb_image: np.ndarray):
        scored = []
        for p in proposals:
            x, y, w, h = p["bbox"]
            region = rgb_image[y : y + h, x : x + w]
            score = self._calculate_confidence(region)
            if score > self.confidence_threshold:
                q = dict(p)
                q["confidence"] = float(score)
                scored.append(q)
        return scored

    def _calculate_confidence(self, region_rgb: np.ndarray) -> float:
        confidence = 0.0
        hsv = cv2.cvtColor(region_rgb, cv2.COLOR_RGB2HSV)
        h, s, v = cv2.split(hsv)
        mean_brightness = float(np.mean(v))
        if self.brightness_min < mean_brightness < self.brightness_max:
            confidence += 0.2
        mean_saturation = float(np.mean(s))
        if mean_saturation > self.saturation_threshold:
            confidence += 0.3
        elif mean_saturation > self.saturation_threshold * 0.7:
            confidence += 0.15
        color_diversity = float(np.std(h) + np.std(s) + np.std(v))
        confidence += min(color_diversity / 100.0, 1.0) * 0.25
        gray = cv2.cvtColor(region_rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        denom = max(1, region_rgb.shape[0] * region_rgb.shape[1])
        edge_density = float(np.sum(edges > 0)) / denom
        if edge_density > 0.05:
            confidence += 0.2
        valid_h = h[h > 0]
        if valid_h.size > 0:
            avg_hue = float(np.mean(valid_h))
            if 0 < avg_hue < 60 or 300 < avg_hue < 360:
                confidence += 0.05
        return float(min(confidence, 1.0))

    def _apply_nms(self, proposals):
        if not proposals:
            return []
        proposals = sorted(proposals, key=lambda x: x["confidence"], reverse=True)
        boxes = []
        scores = []
        for p in proposals:
            x, y, w, h = p["bbox"]
            boxes.append([x, y, x + w, y + h])
            scores.append(p["confidence"])
        boxes = np.array(boxes, dtype=np.float32)
        scores = np.array(scores, dtype=np.float32)
        # OpenCV expects boxes as [x, y, w, h] in DNN NMSBoxes; convert back
        xywh = boxes.copy()
        xywh[:, 2] = xywh[:, 2] - xywh[:, 0]
        xywh[:, 3] = xywh[:, 3] - xywh[:, 1]
        idx = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), self.confidence_threshold, self.nms_threshold)
        if len(idx) == 0:
            return []
        idx = idx.flatten()
        return [proposals[i] for i in idx]

    def _get_food_only_image(self, rgb_image: np.ndarray, largest: Dict) -> np.ndarray:
        h, w = rgb_image.shape[:2]
        food_only = np.zeros_like(rgb_image)
        x, y, ww, hh = largest["bbox"]
        x = max(0, min(int(x), w - 1))
        y = max(0, min(int(y), h - 1))
        ww = min(int(ww), w - x)
        hh = min(int(hh), h - y)
        food_only[y : y + hh, x : x + ww] = rgb_image[y : y + hh, x : x + ww]
        return food_only


class HybridObjectDetectionSegmentation:
    """First detect ROI, then apply SLIC expert segmentation within ROI."""

    def __init__(
        self,
        min_box_area: int,
        max_box_area: int,
        nms_threshold: float,
        confidence_threshold: float,
        saturation_threshold: int,
        brightness_min: int,
        brightness_max: int,
        n_segments: int,
        compactness: float,
        sigma: float,
        scale_factor: float,
    ):
        self.detector = FoodObjectDetection(
            min_box_area=min_box_area,
            max_box_area=max_box_area,
            nms_threshold=nms_threshold,
            confidence_threshold=confidence_threshold,
            saturation_threshold=saturation_threshold,
            brightness_min=brightness_min,
            brightness_max=brightness_max,
        )
        self.segmenter = SLICExpertSegmentation(
            n_segments=n_segments,
            compactness=compactness,
            sigma=sigma,
            scale_factor=scale_factor,
        )

    def detect_and_segment(self, rgb_image_bgr: np.ndarray, depth_image: np.ndarray) -> Dict[str, np.ndarray]:
        # Convert BGR->RGB for detector/segmenter which operate in RGB
        rgb_image = cv2.cvtColor(rgb_image_bgr, cv2.COLOR_BGR2RGB)
        det = self.detector.detect(rgb_image, depth_image)
        x, y, w, h = det["largest_proposal"]["bbox"]
        roi_rgb = rgb_image[y : y + h, x : x + w]
        roi_depth = depth_image[y : y + h, x : x + w]
        seg = self.segmenter.segment(roi_rgb, roi_depth)
        mask_partial = seg["mask_map"]
        full_mask = np.zeros(rgb_image.shape[:2], dtype=np.uint8)
        full_mask[y : y + h, x : x + w] = mask_partial
        food_only_rgb = rgb_image.copy()
        food_only_rgb[full_mask == 0] = 0
        food_only_bgr = cv2.cvtColor(food_only_rgb, cv2.COLOR_RGB2BGR)
        return {"food_only_bgr": food_only_bgr, "food_mask": full_mask}


def preprocess_hybrid(split: str, save_masks: bool = True) -> None:
    """
    Process dataset from data/{split}/color and data/{split}/depth_raw and save
    to results/preprocessing/hybrid/{split} with filenames compatible with loaders.
    """
    project_root = Path(__file__).parent.parent.parent
    rgb_dir = project_root / "data" / split / "color"
    depth_dir = project_root / "data" / split / "depth_raw"

    output_dir = project_root / "results" / "preprocessing" / "hybrid" / split
    output_dir.mkdir(parents=True, exist_ok=True)

    segmenter = HybridObjectDetectionSegmentation(
        min_box_area=1000,
        max_box_area=200000,
        nms_threshold=0.4,
        confidence_threshold=0.5,
        saturation_threshold=35,
        brightness_min=40,
        brightness_max=200,
        n_segments=200,
        compactness=30.0,
        sigma=0.5,
        scale_factor=0.6,
    )

    dish_dirs = sorted([d for d in rgb_dir.iterdir() if d.is_dir()])
    for dish_dir in tqdm(dish_dirs, desc=f"Processing {split}"):
        try:
            identifier = f"{split}_{dish_dir.name}"
            rgb_path = dish_dir / "rgb.png"
            depth_path = depth_dir / dish_dir.name / "depth_raw.png"
            rgb_bgr = cv2.imread(str(rgb_path))
            depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
            if rgb_bgr is None or depth is None:
                continue

            result = segmenter.detect_and_segment(rgb_bgr, depth)
            food_only_bgr = result["food_only_bgr"]
            food_mask = result["food_mask"]

            # Save food-only RGB
            cv2.imwrite(str(output_dir / f"{identifier}_food_only.png"), food_only_bgr)

            # Save masked depth (align with preprocessed loader contract)
            food_bool = food_mask > 0
            masked_depth = depth.copy()
            masked_depth[~food_bool] = 0
            cv2.imwrite(str(output_dir / f"{identifier}_food_only_depth.png"), masked_depth)

            # Save binary mask
            if save_masks:
                cv2.imwrite(str(output_dir / f"{identifier}_food_mask.png"), food_mask)
        except Exception as e:
            print(f"Error processing {dish_dir.name}: {e}")


