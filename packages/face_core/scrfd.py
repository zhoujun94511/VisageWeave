"""Pure ONNX Runtime SCRFD face detector + 5-point landmark decoder."""

from __future__ import annotations

import cv2
import numpy as np
import onnxruntime as ort

from .types import DetectedFace


def _nms(dets: np.ndarray, thresh: float) -> list[int]:
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1.0) * (y2 - y1 + 1.0)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1.0)
        h = np.maximum(0.0, yy2 - yy1 + 1.0)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(ovr <= thresh)[0]
        order = order[inds + 1]
    return keep


class SCRFDDetector:
    """ONNX Runtime SCRFD detector compatible with InsightFace `det_10g.onnx`."""

    def __init__(
        self,
        session: ort.InferenceSession,
        input_size: tuple[int, int] = (640, 640),
        conf_thresh: float = 0.40,
        nms_thresh: float = 0.4,
    ) -> None:
        self.session = session
        self.input_name = session.get_inputs()[0].name
        self.input_size = input_size
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh
        self._feat_strides = [8, 16, 32]
        self._num_anchors = 2
        self._center_cache: dict[tuple[int, int, int], np.ndarray] = {}

    def _get_anchor_centers(self, height: int, width: int, stride: int) -> np.ndarray:
        key = (height, width, stride)
        if key in self._center_cache:
            return self._center_cache[key]
        anchor_centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
        anchor_centers = (anchor_centers * stride).reshape((-1, 2))
        anchor_centers = np.stack([anchor_centers] * self._num_anchors, axis=1).reshape((-1, 2))
        self._center_cache[key] = anchor_centers
        return anchor_centers

    def detect(self, image_bgr: np.ndarray, max_faces: int = 10) -> list[DetectedFace]:
        in_w, in_h = self.input_size
        img_h, img_w = image_bgr.shape[:2]
        im_ratio = float(img_h) / img_w
        model_ratio = float(in_h) / in_w
        if im_ratio > model_ratio:
            new_h = in_h
            new_w = max(1, int(new_h / im_ratio))
        else:
            new_w = in_w
            new_h = max(1, int(new_w * im_ratio))
        det_scale = float(new_h) / img_h

        resized = cv2.resize(image_bgr, (new_w, new_h))
        det_img = np.zeros((in_h, in_w, 3), dtype=np.uint8)
        det_img[:new_h, :new_w, :] = resized

        blob = cv2.dnn.blobFromImage(
            det_img, 1.0 / 128.0, (in_w, in_h), (127.5, 127.5, 127.5), swapRB=True
        )
        net_outs = self.session.run(None, {self.input_name: blob})

        fmc = len(self._feat_strides)
        scores_list, bboxes_list, kpss_list = [], [], []
        for idx, stride in enumerate(self._feat_strides):
            scores = np.asarray(net_outs[idx]).reshape(-1)
            bbox_preds = (np.asarray(net_outs[idx + fmc]) * stride).reshape(-1, 4)
            kps_preds = (np.asarray(net_outs[idx + fmc * 2]) * stride).reshape(-1, 10)

            fh, fw = in_h // stride, in_w // stride
            centers = self._get_anchor_centers(fh, fw, stride)

            pos_inds = np.where(scores >= self.conf_thresh)[0]
            if pos_inds.size == 0:
                continue

            pos_scores = scores[pos_inds]
            pos_centers = centers[pos_inds]
            pb = bbox_preds[pos_inds]
            x1 = pos_centers[:, 0] - pb[:, 0]
            y1 = pos_centers[:, 1] - pb[:, 1]
            x2 = pos_centers[:, 0] + pb[:, 2]
            y2 = pos_centers[:, 1] + pb[:, 3]
            bboxes = np.stack([x1, y1, x2, y2], axis=-1)

            pk = kps_preds[pos_inds]
            kps = np.zeros((pos_inds.size, 5, 2), dtype=np.float32)
            for k in range(5):
                kps[:, k, 0] = pos_centers[:, 0] + pk[:, k * 2]
                kps[:, k, 1] = pos_centers[:, 1] + pk[:, k * 2 + 1]

            scores_list.append(pos_scores)
            bboxes_list.append(bboxes)
            kpss_list.append(kps)

        if not scores_list:
            return []

        scores_all = np.concatenate(scores_list, axis=0)
        bboxes_all = np.concatenate(bboxes_list, axis=0) / det_scale
        kpss_all = np.concatenate(kpss_list, axis=0) / det_scale

        pre_det = np.hstack([bboxes_all, scores_all[:, None]]).astype(np.float32)
        keep = _nms(pre_det, self.nms_thresh)[:max_faces]

        faces: list[DetectedFace] = []
        for out_idx, k in enumerate(keep):
            bbox = pre_det[k, :4].copy()
            score = float(pre_det[k, 4])
            kps = kpss_all[k].copy()
            faces.append(DetectedFace(index=out_idx, bbox=bbox, score=score, kps=kps))
        return faces
