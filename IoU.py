import numpy as np

def iou(box1: np.ndarray, box2: np.ndarray, isPrediction: bool = True, epsilon: float = 1e-6) -> np.ndarray:
    if isPrediction:
        x1Box1 = box1[..., 0:1] - box1[..., 2:3] / 2
        y1Box1 = box1[..., 1:2] - box1[..., 3:4] / 2
        x2Box1 = box1[..., 0:1] + box1[..., 2:3] / 2
        y2Box1 = box1[..., 1:2] + box1[..., 3:4] / 2

        x1Box2 = box2[..., 0:1] - box2[..., 2:3] / 2
        y1Box2 = box2[..., 1:2] - box2[..., 3:4] / 2
        x2Box2 = box2[..., 0:1] + box2[..., 2:3] / 2
        y2Box2 = box2[..., 1:2] + box2[..., 3:4] / 2

        x1 = np.maximum(x1Box1, x1Box2)
        y1 = np.maximum(y1Box1, y1Box2)
        x2 = np.minimum(x2Box1, x2Box2)
        y2 = np.minimum(y2Box1, y2Box2)

        intersection = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)

        areaBox1 = np.abs((x2Box1 - x1Box1) * (y2Box1 - y1Box1))
        areaBox2 = np.abs((x2Box2 - x1Box2) * (y2Box2 - y1Box2))
        union = areaBox1 + areaBox2 - intersection

        return intersection / (union + epsilon)
    else:
        areaIntersection = np.minimum(box1[..., 0], box2[..., 0]) * np.minimum(box1[..., 1], box2[..., 1])
        areaUnion = box1[..., 0] * box1[..., 1] + box2[..., 0] * box2[..., 1] - areaIntersection
        return areaIntersection / (areaUnion + epsilon)