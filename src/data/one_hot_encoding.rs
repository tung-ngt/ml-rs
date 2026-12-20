use crate::{
    backend::cpu::CPU,
    tensor::{tensor_struct::get_strides, Tensor},
};

pub fn one_hot_encoding(labels: Tensor<1, usize, CPU>, no_classes: usize) -> Tensor<2, f32, CPU> {
    let batch = labels.no_elements();
    let mut data = vec![0.01; batch * no_classes];
    let shape = [batch, no_classes];
    let strides = get_strides(&shape);

    for b in 0..batch {
        let label = labels[b];
        assert!(
            label < no_classes,
            "row {} has label {} > no classes {}",
            b,
            label,
            no_classes
        );
        data[b * strides[0] + label] = 0.91;
    }

    Tensor::with_data(&shape, &strides, 0, data.into())
}
