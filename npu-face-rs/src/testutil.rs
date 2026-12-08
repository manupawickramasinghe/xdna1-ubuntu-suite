//! Builders for small ONNX models in unit tests (no model files, no NPU).

use crate::model::onnx;
use onnx::attribute_proto::AttributeType;
use prost::Message;

pub fn tensor(name: &str, dims: &[i64], data: &[f32]) -> onnx::TensorProto {
    onnx::TensorProto {
        name: Some(name.into()),
        dims: dims.to_vec(),
        data_type: Some(1), // FLOAT
        raw_data: Some(data.iter().flat_map(|v| v.to_le_bytes()).collect()),
        ..Default::default()
    }
}

pub fn ints(name: &str, v: &[i64]) -> onnx::AttributeProto {
    onnx::AttributeProto { name: Some(name.into()), r#type: Some(AttributeType::Ints as i32), ints: v.to_vec(), ..Default::default() }
}

pub fn int(name: &str, v: i64) -> onnx::AttributeProto {
    onnx::AttributeProto { name: Some(name.into()), r#type: Some(AttributeType::Int as i32), i: Some(v), ..Default::default() }
}

pub fn float(name: &str, v: f32) -> onnx::AttributeProto {
    onnx::AttributeProto { name: Some(name.into()), r#type: Some(AttributeType::Float as i32), f: Some(v), ..Default::default() }
}

pub fn node(op: &str, inputs: &[&str], output: &str, attribute: Vec<onnx::AttributeProto>) -> onnx::NodeProto {
    onnx::NodeProto {
        op_type: Some(op.into()),
        input: inputs.iter().map(|s| s.to_string()).collect(),
        output: vec![output.into()],
        attribute,
        ..Default::default()
    }
}

/// A graph input; `dims` None leaves its type undeclared, Some(None) entries are symbolic.
pub fn input(name: &str, dims: Option<&[Option<i64>]>) -> onnx::ValueInfoProto {
    use onnx::tensor_shape_proto::{dimension::Value, Dimension};
    let r#type = dims.map(|dims| onnx::TypeProto {
        value: Some(onnx::type_proto::Value::TensorType(onnx::type_proto::Tensor {
            elem_type: Some(1),
            shape: Some(onnx::TensorShapeProto {
                dim: dims
                    .iter()
                    .map(|d| Dimension {
                        value: Some(match d {
                            Some(n) => Value::DimValue(*n),
                            None => Value::DimParam("N".into()),
                        }),
                        ..Default::default()
                    })
                    .collect(),
            }),
        })),
        ..Default::default()
    });
    onnx::ValueInfoProto { name: Some(name.into()), r#type, ..Default::default() }
}

/// Serialized ModelProto with one graph.
pub fn model_bytes(nodes: Vec<onnx::NodeProto>, inits: Vec<onnx::TensorProto>, x: onnx::ValueInfoProto, output: &str) -> Vec<u8> {
    let graph = onnx::GraphProto {
        node: nodes,
        initializer: inits,
        input: vec![x],
        output: vec![onnx::ValueInfoProto { name: Some(output.into()), ..Default::default() }],
        ..Default::default()
    };
    onnx::ModelProto { ir_version: Some(8), graph: Some(graph), ..Default::default() }.encode_to_vec()
}

/// Deterministic values in [-0.5, 0.5).
pub fn weights(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        })
        .collect()
}

/// A 2x4x4 -> 3 "embedding" network: Conv(3x3, pad 1) -> Relu ->
/// GlobalAveragePool -> Flatten -> Gemm(transB, alpha 0.5, bias).
/// `declare_shape`: whether the input declares [N, 2, 4, 4].
pub fn tiny_model(declare_shape: bool) -> Vec<u8> {
    let dims: &[Option<i64>] = &[None, Some(2), Some(4), Some(4)];
    model_bytes(
        vec![
            node("Conv", &["x", "w", "b"], "c", vec![ints("pads", &[1, 1, 1, 1]), ints("kernel_shape", &[3, 3])]),
            node("Relu", &["c"], "r", vec![]),
            node("GlobalAveragePool", &["r"], "g", vec![]),
            node("Flatten", &["g"], "f", vec![int("axis", 1)]),
            node("Gemm", &["f", "fc", "fcb"], "y", vec![int("transB", 1), float("alpha", 0.5)]),
        ],
        vec![
            tensor("w", &[3, 2, 3, 3], &weights(54, 1)),
            tensor("b", &[3], &weights(3, 2)),
            tensor("fc", &[3, 3], &weights(9, 3)),
            tensor("fcb", &[3], &weights(3, 4)),
        ],
        input("x", declare_shape.then_some(dims)),
        "y",
    )
}
