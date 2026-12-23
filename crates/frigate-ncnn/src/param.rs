//! Port of `_parse_blob_names` from the frigate-vulkan ncnn.py plugin.
//!
//! ncnn .param files begin with a magic/version line and a layer/blob count.
//! Every following layer has ``type name inputs outputs ...``; therefore the
//! output blob immediately follows the input blob names. Parsing the graph
//! avoids assuming pnnx's usual ``in0``/``out0`` naming.
//!
//! One deliberate difference from the python original: python's `int()`
//! accepts underscore separators ("1_0"); Rust's parser does not. Real .param
//! files never contain them, so behaviour is identical in practice.

use std::{fs, path::Path};

use ncnn_rs::{Error, Result};

/// Returns the first Input layer's output blob and the final layer's output
/// blob.
pub fn parse_blob_names(param_path: &Path) -> Result<(String, String)> {
    let content = fs::read_to_string(param_path)
        .map_err(|e| Error::Invalid(format!("ncnn: cannot read {}: {e}", param_path.display())))?;

    let mut layers: Vec<Vec<String>> = Vec::new();
    for raw_line in content.lines() {
        let fields: Vec<&str> = raw_line.split_whitespace().collect();
        if fields.len() < 4 || fields[0].starts_with('#') {
            continue;
        }
        let (Ok(input_count), Ok(output_count)) =
            (fields[2].parse::<usize>(), fields[3].parse::<usize>())
        else {
            continue;
        };
        let blob_end = 4 + input_count + output_count;
        if output_count > 0 && fields.len() >= blob_end {
            layers.push(fields[..blob_end].iter().map(|s| s.to_string()).collect());
        }
    }

    if layers.is_empty() {
        return Err(Error::Invalid(format!(
            "ncnn: no layers found in parameter file {}",
            param_path.display()
        )));
    }

    let input_layer = layers
        .iter()
        .find(|layer| layer[0] == "Input")
        .ok_or_else(|| {
            Error::Invalid(format!(
                "ncnn: no Input layer found in {}",
                param_path.display()
            ))
        })?;
    let input_name = input_layer[4 + input_layer[2].parse::<usize>().unwrap_or(0)].clone();
    let last_layer = layers.last().expect("layers is non-empty");
    let output_name = last_layer[4 + last_layer[2].parse::<usize>().unwrap_or(0)].clone();
    Ok((input_name, output_name))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_temp_param(name: &str, content: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("ncnn_rs_test_{name}.param"));
        fs::write(&path, content).unwrap();
        path
    }

    use std::path::PathBuf;

    #[test]
    fn parses_synthetic_param() {
        let path = write_temp_param(
            "synthetic",
            "7767517\n3 4\nInput in0 0 1 in0\nConvolution conv 1 1 in0 out0 0=8\nConcat cat 1 1 out0 final 0=0\n",
        );
        let (input, output) = parse_blob_names(&path).unwrap();
        assert_eq!(input, "in0");
        assert_eq!(output, "final");
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn skips_comments_and_header() {
        let path = write_temp_param(
            "comments",
            "# comment line\n7767517\nnot a layer line\nInput data 0 1 data\nIdentity id 1 1 data\n",
        );
        let (input, output) = parse_blob_names(&path).unwrap();
        assert_eq!(input, "data");
        assert_eq!(output, "data");
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn errors_without_layers() {
        let path = write_temp_param("empty", "7767517\n0 0\n");
        let err = parse_blob_names(&path).unwrap_err();
        assert!(err.to_string().contains("no layers found"));
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn errors_without_input_layer() {
        let path = write_temp_param("noinput", "7767517\n1 1\nConvolution conv 0 1 out 0=8\n");
        let err = parse_blob_names(&path).unwrap_err();
        assert!(err.to_string().contains("no Input layer"));
        let _ = fs::remove_file(&path);
    }

    /// Runs against the real yolov9t model when present.
    #[test]
    fn parses_real_model_param() {
        let param = std::env::var("FRIGATE_NCNN_TEST_PARAM")
            .unwrap_or_else(|_| "/usr/local/share/frigate/models/yolov9t-640.ncnn.param".into());
        let path = Path::new(&param);
        if !path.exists() {
            eprintln!("skipping: {} not found", path.display());
            return;
        }
        let (input, output) = parse_blob_names(path).unwrap();
        assert_eq!(input, "in0");
        assert_eq!(output, "out0");

        // Cross-check against the names ncnn itself reports after loading.
        let net = ncnn_rs::Net::new().unwrap();
        net.load_param(path).unwrap();
        net.load_model(&path.with_extension("bin")).unwrap();
        assert_eq!(net.input_name(0).unwrap(), input);
        assert_eq!(net.output_name(0).unwrap(), output);
    }
}