import numpy as np
from IoU import iou

def nms(boundingBoxes: np.ndarray, iouThreshold: float, threshold: float) -> np.ndarray:
    boxes = np.asarray(boundingBoxes).reshape(-1, 6)
    boxes = boxes[boxes[:, 1] > threshold]            # confidence filter
    boxes = boxes[np.argsort(-boxes[:, 1])]           # descending confidence

    keep = []
    while len(boxes) > 0:
        best, boxes = boxes[0], boxes[1:]
        keep.append(best)
        if len(boxes) == 0:
            break
        sameClass = boxes[:, 0] == best[0]
        overlap = iou(best[2:], boxes[:, 2:])[:, 0]   # broadcasts: (4,) vs (M,4) -> (M,1)
        boxes = boxes[~(sameClass & (overlap >= iouThreshold))]

    return np.array(keep).reshape(-1, 6)