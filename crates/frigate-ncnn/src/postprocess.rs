//! Port of `frigate/util/model.py::__post_process_nms_yolo` for the
//! single-output yolo-generic contract, plus a `cv2.dnn.NMSBoxes` compatible
//! greedy NMS.
//!
//! The python reference operates on the numpy view of the extracted Mat, so
//! [`Predictions::from_mat`] reproduces that view chain exactly: python sees
//! shape (c, h, w), `np.squeeze` drops size-1 axes, and the post-processor
//! transposes when rows < cols. All arithmetic stays in f32 like numpy.

use ncnn_rs::{Error, Mat, Result};

pub const MAX_DETECTIONS: usize = 20;
pub const DETECTION_WIDTH: usize = 6;
pub const SCORE_THRESHOLD: f32 = 0.4;
pub const NMS_THRESHOLD: f32 = 0.4;

/// (20, 6) float32 detections:
/// `[class_id, confidence, y1/height, x1/width, y2/height, x2/width]`,
/// zero padded, in descending score order.
pub type Detections = [[f32; DETECTION_WIDTH]; MAX_DETECTIONS];

/// Dense rows x cols float32 predictions matrix: the model output after the
/// squeeze/transpose step of `__post_process_nms_yolo`.
pub struct Predictions {
    pub data: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

impl Predictions {
    pub fn new(data: Vec<f32>, rows: usize, cols: usize) -> Self {
        assert!(
            data.len() >= rows * cols,
            "predictions buffer smaller than rows*cols"
        );
        Self { data, rows, cols }
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f32 {
        self.data[r * self.cols + c]
    }

    /// Builds the predictions matrix from a float Mat, reproducing the
    /// numpy view chain of the python path (see module docs). The yolo
    /// output Mat is 2d (h=classes+4, w=anchors, c=1) for pnnx-style
    /// exports and 3d (c, h=1, w) for others; np.squeeze drops every
    /// size-1 axis either way, so both are accepted.
    pub fn from_mat(mat: &Mat) -> Result<Self> {
        if (mat.dims() != 2 && mat.dims() != 3) || mat.elemsize() != 4 {
            return Err(Error::Invalid(
                "Predictions::from_mat requires a 2d/3d float Mat".into(),
            ));
        }
        let (w, h, c) = (mat.w(), mat.h(), mat.c());
        // The python bindings expose a Mat as numpy shape (c, h, w) for 3d
        // and (h, w) for 2d; np.squeeze then drops every size-1 axis.
        let mut axes: Vec<(u8, usize)> = Vec::new(); // (0=c, 1=h, 2=w, size)
        for (label, size) in [(0u8, c), (1, h), (2, w)] {
            if size != 1 {
                axes.push((label, size));
            }
        }
        if axes.len() != 2 {
            return Err(Error::Invalid(format!(
                "ncnn: unexpected output shape after squeeze: c={c} h={h} w={w}"
            )));
        }
        // __post_process_nms_yolo transposes when shape[0] < shape[1].
        let swap = axes[0].1 < axes[1].1;
        let (rows, cols) = if swap {
            (axes[1].1, axes[0].1)
        } else {
            (axes[0].1, axes[1].1)
        };
        let mut data = vec![0f32; rows * cols];
        for r in 0..rows {
            for k in 0..cols {
                let (a0, a1) = if swap { (k, r) } else { (r, k) };
                let mut ch = 0usize;
                let mut hh = 0usize;
                let mut ww = 0usize;
                for (i, (label, _)) in axes.iter().enumerate() {
                    let value = if i == 0 { a0 } else { a1 };
                    match label {
                        0 => ch = value,
                        1 => hh = value,
                        _ => ww = value,
                    }
                }
                data[r * cols + k] = mat.get_f32(ch, hh, ww);
            }
        }
        Ok(Self { data, rows, cols })
    }
}

struct Candidate {
    score: f32,
    class_id: usize,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
}

/// Mirrors `__post_process_nms_yolo` for one (already squeezed) predictions
/// matrix.
pub fn post_process_nms_yolo(pred: &Predictions, width: u32, height: u32) -> Detections {
    let mut detections: Detections = [[0.0f32; DETECTION_WIDTH]; MAX_DETECTIONS];
    if pred.cols < 5 {
        // The python path would raise on an empty class slice; yolo-generic
        // always has 4 + num_classes columns, so this is unreachable in
        // practice. Stay defensive instead of panicking.
        return detections;
    }

    // scores = per-row max over the class columns; np.argmax keeps the first
    // maximum, so only strict > updates the running best.
    let mut candidates: Vec<Candidate> = Vec::new();
    for r in 0..pred.rows {
        let mut best = f32::NEG_INFINITY;
        let mut best_col = 4;
        for c in 4..pred.cols {
            let v = pred.get(r, c);
            if v > best {
                best = v;
                best_col = c;
            }
        }
        // python filters with `scores > 0.4` (strictly greater).
        if best > SCORE_THRESHOLD {
            // Boxes are xywh in model space. Convert to xyxy in f32 exactly
            // like the numpy path (boxes_xyxy = np.ones_like(boxes), then
            // elementwise x - w/2 etc.).
            let x = pred.get(r, 0);
            let y = pred.get(r, 1);
            let half_w = pred.get(r, 2) / 2.0f32;
            let half_h = pred.get(r, 3) / 2.0f32;
            candidates.push(Candidate {
                score: best,
                class_id: best_col - 4,
                x1: x - half_w,
                y1: y - half_h,
                x2: x + half_w,
                y2: y + half_h,
            });
        }
    }

    // cv2.dnn.NMSBoxes receives the xyxy boxes converted back to xywh
    // (xyxy_to_xywh_for_nms): w = x2 - x1, h = y2 - y1. Mirror that round
    // trip so the f32 rounding matches the python path bit for bit.
    let boxes: Vec<(f32, f32, f32, f32)> = candidates
        .iter()
        .map(|c| (c.x1, c.y1, c.x2 - c.x1, c.y2 - c.y1))
        .collect();
    let scores: Vec<f32> = candidates.iter().map(|c| c.score).collect();
    let indices = nms_boxes(&boxes, &scores, SCORE_THRESHOLD, NMS_THRESHOLD);

    for (i, &idx) in indices.iter().take(MAX_DETECTIONS).enumerate() {
        let cand = &candidates[idx];
        detections[i] = [
            cand.class_id as f32,
            cand.score,
            cand.y1 / height as f32,
            cand.x1 / width as f32,
            cand.y2 / height as f32,
            cand.x2 / width as f32,
        ];
    }
    detections
}

/// Greedy NMS compatible with `cv2.dnn.NMSBoxes`: boxes are (x, y, w, h);
/// candidates are visited in descending score order and kept unless their IoU
/// with an already kept box exceeds `nms_threshold`. Returns indices into the
/// input arrays, in keep order.
pub fn nms_boxes(
    boxes: &[(f32, f32, f32, f32)],
    scores: &[f32],
    score_threshold: f32,
    nms_threshold: f32,
) -> Vec<usize> {
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    // OpenCV sorts with std::sort (unstable); tie ordering is unspecified
    // there too, so parity holds within float noise.
    order.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut kept: Vec<usize> = Vec::new();
    for &idx in &order {
        if scores[idx] < score_threshold {
            // Scores are sorted descending: nothing later can pass.
            break;
        }
        let mut keep = true;
        for &j in &kept {
            if iou(boxes[idx], boxes[j]) > nms_threshold {
                keep = false;
                break;
            }
        }
        if keep {
            kept.push(idx);
        }
    }
    kept
}

fn iou(a: (f32, f32, f32, f32), b: (f32, f32, f32, f32)) -> f32 {
    let ax2 = a.0 + a.2;
    let ay2 = a.1 + a.3;
    let bx2 = b.0 + b.2;
    let by2 = b.1 + b.3;
    let ix0 = a.0.max(b.0);
    let iy0 = a.1.max(b.1);
    let ix1 = ax2.min(bx2);
    let iy1 = ay2.min(by2);
    let iw = (ix1 - ix0).max(0.0);
    let ih = (iy1 - iy0).max(0.0);
    let inter = iw * ih;
    let area_a = a.2.max(0.0) * a.3.max(0.0);
    let area_b = b.2.max(0.0) * b.3.max(0.0);
    let union = area_a + area_b - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pred_row(x: f32, y: f32, w: f32, h: f32, class_col: usize, score: f32, cols: usize) -> Vec<f32> {
        let mut row = vec![0f32; cols];
        row[0] = x;
        row[1] = y;
        row[2] = w;
        row[3] = h;
        row[class_col] = score;
        row
    }

    #[test]
    fn single_detection_normalized() {
        // One box at (320, 320) with size 100x50, class 5, score 0.9.
        let cols = 84;
        let mut data = pred_row(320.0, 320.0, 100.0, 50.0, 4 + 5, 0.9, cols);
        // A background row that must be filtered out.
        data.extend(pred_row(10.0, 10.0, 4.0, 4.0, 4, 0.1, cols));
        let pred = Predictions::new(data, 2, cols);
        let det = post_process_nms_yolo(&pred, 640, 640);
        assert_eq!(det[0][0], 5.0);
        assert_eq!(det[0][1], 0.9);
        assert!((det[0][2] - 295.0 / 640.0).abs() < 1e-6); // y1/height
        assert!((det[0][3] - 270.0 / 640.0).abs() < 1e-6); // x1/width
        assert!((det[0][4] - 345.0 / 640.0).abs() < 1e-6); // y2/height
        assert!((det[0][5] - 370.0 / 640.0).abs() < 1e-6); // x2/width
        // Row 1 (score 0.1) filtered; rest zero padded.
        for row in &det[1..] {
            assert_eq!(row, &[0.0; 6]);
        }
    }

    #[test]
    fn nms_suppresses_duplicate() {
        let cols = 84;
        let mut data = pred_row(320.0, 320.0, 100.0, 50.0, 4, 0.9, cols);
        data.extend(pred_row(322.0, 321.0, 100.0, 50.0, 4, 0.8, cols));
        let pred = Predictions::new(data, 2, cols);
        let det = post_process_nms_yolo(&pred, 640, 640);
        assert_eq!(det[0][1], 0.9);
        assert_eq!(det[1], [0.0; 6]);
    }

    #[test]
    fn nms_keeps_disjoint_boxes() {
        let cols = 84;
        // class_col is an index into the prediction row; class_id = col - 4.
        let mut data = pred_row(100.0, 100.0, 40.0, 40.0, 4 + 4, 0.9, cols);
        data.extend(pred_row(500.0, 500.0, 40.0, 40.0, 4 + 7, 0.7, cols));
        let pred = Predictions::new(data, 2, cols);
        let det = post_process_nms_yolo(&pred, 640, 640);
        assert_eq!(det[0][0], 4.0);
        assert_eq!(det[1][0], 7.0);
        assert_eq!(det[2], [0.0; 6]);
    }

    #[test]
    fn caps_at_twenty_detections() {
        let cols = 84;
        let mut data = Vec::new();
        // 30 well separated boxes, all above threshold.
        for i in 0..30 {
            let x = 20.0 + (i as f32) * 20.0;
            data.extend(pred_row(x, x, 5.0, 5.0, 4, 0.95 - i as f32 * 0.001, cols));
        }
        let pred = Predictions::new(data, 30, cols);
        let det = post_process_nms_yolo(&pred, 640, 640);
        // All 20 slots filled, descending scores.
        assert!(det[0][1] > det[19][1]);
        assert!(det[19][1] > 0.0);
    }

    #[test]
    fn from_mat_no_transpose_when_rows_ge_cols() {
        // numpy view (c=1, h=3, w=2) -> squeeze -> (3, 2), no transpose.
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mat = Mat::external_f32(2, 3, 1, &data);
        let pred = Predictions::from_mat(&mat).unwrap();
        assert_eq!((pred.rows, pred.cols), (3, 2));
        for r in 0..3 {
            for k in 0..2 {
                assert_eq!(pred.get(r, k), mat.get_f32(0, r, k));
            }
        }
    }

    #[test]
    fn from_mat_transposes_when_rows_lt_cols() {
        // numpy view (c=1, h=2, w=3) -> squeeze -> (2, 3) -> transpose -> (3, 2).
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mat = Mat::external_f32(3, 2, 1, &data);
        let pred = Predictions::from_mat(&mat).unwrap();
        assert_eq!((pred.rows, pred.cols), (3, 2));
        for r in 0..3 {
            for k in 0..2 {
                // transposed: prediction (r, k) = squeezed (k, r) = mat(c=0, h=k, w=r)
                assert_eq!(pred.get(r, k), mat.get_f32(0, k, r));
            }
        }
    }

    #[test]
    fn from_mat_rejects_1d_like_output() {
        // (c=1, h=1, w=5) squeezes to 1d: the python path would fail too.
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let mat = Mat::external_f32(5, 1, 1, &data);
        assert!(Predictions::from_mat(&mat).is_err());
    }
}