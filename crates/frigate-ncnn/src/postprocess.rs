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
        // Bulk read: capture the data pointer and strides once. Mat::get_f32
        // goes through the C API on every call, so reading all 8400 * 84
        // elements per frame element-by-element costs more than the
        // inference itself on fast devices. The address formula matches
        // Mat::get_f32 exactly, so results are bit-identical.
        let layout = mat
            .f32_layout()
            .ok_or_else(|| Error::Invalid("Mat has no f32 data".into()))?;
        let stride = |label: u8| match label {
            0 => layout.cstep, // channel
            1 => layout.w,     // row
            _ => 1,            // column
        };
        let (s0, s1) = (stride(axes[0].0), stride(axes[1].0));
        for r in 0..rows {
            for k in 0..cols {
                let (a0, a1) = if swap { (k, r) } else { (r, k) };
                data[r * cols + k] = layout.get_at(a0 * s0 + a1 * s1);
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
    if pred.cols < 5 {
        // The python path would raise on an empty class slice; yolo-generic
        // always has 4 + num_classes columns, so this is unreachable in
        // practice. Stay defensive instead of panicking.
        return nms_and_fill(&[], width, height);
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
    nms_and_fill(&candidates, width, height)
}

/// Greedy-NMS tail shared by the matrix and fused Mat scan paths: converts
/// candidates to the xywh form cv2.dnn.NMSBoxes expects, runs the NMS, and
/// fills the (20, 6) detections array.
fn nms_and_fill(candidates: &[Candidate], width: u32, height: u32) -> Detections {
    let mut detections: Detections = [[0.0f32; DETECTION_WIDTH]; MAX_DETECTIONS];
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

/// Row block height for the fused Mat scan: per-row running maxima live on
/// the stack while reads stay contiguous inside a physical Mat row.
const SCAN_BLOCK: usize = 128;

/// Fused yolo-generic post-processing straight off the output Mat: scans the
/// class columns per row through the Mat layout and materializes only the
/// candidates, skipping the intermediate predictions matrix (a 8400 * 84
/// f32 copy per frame otherwise).
///
/// Bit-identical to `post_process_nms_yolo(&Predictions::from_mat(mat)?)`:
/// same values, same first-maximum tie-break (class columns visited in
/// ascending order per row), same NMS. Accepts the same 2d/3d float Mats.
pub fn post_process_mat_yolo(mat: &Mat, width: u32, height: u32) -> Result<Detections> {
    if (mat.dims() != 2 && mat.dims() != 3) || mat.elemsize() != 4 {
        return Err(Error::Invalid(
            "post_process_mat_yolo requires a 2d/3d float Mat".into(),
        ));
    }
    let layout = mat
        .f32_layout()
        .ok_or_else(|| Error::Invalid("Mat has no f32 data".into()))?;
    let (w, h, c) = (mat.w(), mat.h(), mat.c());
    // Same squeeze/transpose view chain as Predictions::from_mat: numpy
    // sees shape (c, h, w) for 3d and (h, w) for 2d; np.squeeze drops every
    // size-1 axis, leaving exactly two axes.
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
    let swap = axes[0].1 < axes[1].1;
    let (rows, cols) = if swap {
        (axes[1].1, axes[0].1)
    } else {
        (axes[0].1, axes[1].1)
    };
    if cols < 5 {
        return Ok(nms_and_fill(&[], width, height));
    }
    let stride = |label: u8| match label {
        0 => layout.cstep, // channel
        1 => layout.w,     // row
        _ => 1,            // column
    };
    // Logical element (row r, class column k) lives at r * srow + k * scol.
    let (srow, scol) = if swap {
        (stride(axes[1].0), stride(axes[0].0))
    } else {
        (stride(axes[0].0), stride(axes[1].0))
    };

    let push_candidate =
        |candidates: &mut Vec<Candidate>, row: &[f32], score: f32, class_col: usize| {
            // Boxes are xywh in model space; convert to xyxy in f32 exactly like
            // the numpy path (np.ones_like boxes, then elementwise x - w/2 etc.).
            let x = row[0];
            let y = row[1];
            let half_w = row[2] / 2.0f32;
            let half_h = row[3] / 2.0f32;
            candidates.push(Candidate {
                score,
                class_id: class_col - 4,
                x1: x - half_w,
                y1: y - half_h,
                x2: x + half_w,
                y2: y + half_h,
            });
        };

    let mut candidates: Vec<Candidate> = Vec::new();
    if scol == 1 {
        // Rows are contiguous: scan each row's class columns in one slice.
        for r in 0..rows {
            let vals = layout.slice_at(r * srow, cols);
            let mut best = f32::NEG_INFINITY;
            let mut best_col = 4;
            for (i, &v) in vals[4..].iter().enumerate() {
                if v > best {
                    best = v;
                    best_col = 4 + i;
                }
            }
            if best > SCORE_THRESHOLD {
                push_candidate(&mut candidates, vals, best, best_col);
            }
        }
    } else if srow == 1 {
        // Transposed orientation (the yolo-generic output): scan blocks of
        // rows so each read stays contiguous inside a physical Mat row.
        let mut r0 = 0usize;
        while r0 < rows {
            let len = SCAN_BLOCK.min(rows - r0);
            let mut best = [f32::NEG_INFINITY; SCAN_BLOCK];
            let mut best_col = [4usize; SCAN_BLOCK];
            // Class columns only: 0..4 are the box coordinates.
            for k in 4..cols {
                let vals = layout.slice_at(r0 + k * scol, len);
                for (i, &v) in vals.iter().enumerate() {
                    if v > best[i] {
                        best[i] = v;
                        best_col[i] = k;
                    }
                }
            }
            for (i, &score) in best.iter().enumerate().take(len) {
                if score > SCORE_THRESHOLD {
                    let mut row = [0f32; 4];
                    for (j, slot) in row.iter_mut().enumerate() {
                        *slot = layout.get_at(r0 + i + j * scol);
                    }
                    push_candidate(&mut candidates, &row, score, best_col[i]);
                }
            }
            r0 += len;
        }
    } else {
        // Defensive fallback for strides that are contiguous in neither
        // direction: per-element addressing, same comparison order.
        for r in 0..rows {
            let mut best = f32::NEG_INFINITY;
            let mut best_col = 4;
            for k in 4..cols {
                let v = layout.get_at(r * srow + k * scol);
                if v > best {
                    best = v;
                    best_col = k;
                }
            }
            if best > SCORE_THRESHOLD {
                let mut row = [0f32; 4];
                for (j, slot) in row.iter_mut().enumerate() {
                    *slot = layout.get_at(r * srow + j * scol);
                }
                push_candidate(&mut candidates, &row, best, best_col);
            }
        }
    }

    Ok(nms_and_fill(&candidates, width, height))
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

    fn pred_row(
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        class_col: usize,
        score: f32,
        cols: usize,
    ) -> Vec<f32> {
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

    fn lcg_f32(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        // Uniform in [0, 1.2): two thirds of the values pass the 0.4 score
        // threshold, so the NMS tail (overlaps, suppression, top-20 cap)
        // is exercised too.
        ((*state >> 33) as f32 / 8388608.0) * 1.2
    }

    #[test]
    fn fused_matches_matrix_path_2d_transposed() {
        // 2d Mat (h=6, w=200): squeeze keeps (6, 200), transpose -> (200, 6).
        // rows > SCAN_BLOCK, so the block scan runs several iterations.
        let mut state = 0x12345678u64;
        let data: Vec<f32> = (0..6 * 200).map(|_| lcg_f32(&mut state)).collect();
        let mat = Mat::external_f32(200, 6, 1, &data);
        let fused = post_process_mat_yolo(&mat, 640, 640).unwrap();
        let pred = Predictions::from_mat(&mat).unwrap();
        let matrix = post_process_nms_yolo(&pred, 640, 640);
        assert_eq!(fused, matrix);
        assert_ne!(fused[0], [0.0f32; DETECTION_WIDTH]); // some detections exist
    }

    #[test]
    fn fused_matches_matrix_path_3d_transposed() {
        // 3d Mat (c=6, h=1, w=10): squeeze -> (6, 10), transpose -> (10, 6).
        let mut state = 0x9abcdef0u64;
        let data: Vec<f32> = (0..6 * 10).map(|_| lcg_f32(&mut state)).collect();
        let mat = Mat::external_f32(10, 1, 6, &data);
        let fused = post_process_mat_yolo(&mat, 640, 640).unwrap();
        let pred = Predictions::from_mat(&mat).unwrap();
        let matrix = post_process_nms_yolo(&pred, 640, 640);
        assert_eq!(fused, matrix);
    }

    #[test]
    fn fused_matches_matrix_path_3d_no_transpose() {
        // 3d Mat (c=10, h=1, w=6): squeeze -> (10, 6), no transpose
        // (rows 10 >= cols 6): the contiguous-row scan path.
        let mut state = 0xfedcba9876543210u64;
        let data: Vec<f32> = (0..10 * 6).map(|_| lcg_f32(&mut state)).collect();
        let mat = Mat::external_f32(6, 1, 10, &data);
        let fused = post_process_mat_yolo(&mat, 640, 640).unwrap();
        let pred = Predictions::from_mat(&mat).unwrap();
        let matrix = post_process_nms_yolo(&pred, 640, 640);
        assert_eq!(fused, matrix);
    }

    #[test]
    fn fused_rejects_same_shapes_as_from_mat() {
        let data = vec![1.0f32; 5];
        let mat = Mat::external_f32(5, 1, 1, &data); // squeezes to 1d
        assert!(post_process_mat_yolo(&mat, 640, 640).is_err());
        let mat2 = Mat::external_u8(4, 4, 3, &[0u8; 48]); // not float
        assert!(post_process_mat_yolo(&mat2, 640, 640).is_err());
    }
}