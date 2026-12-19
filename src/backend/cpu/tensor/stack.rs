use crate::{
    backend::{cpu::CPU, tensor::stack::Stack},
    tensor::temp::{datatype::DataType, Tensor},
};

impl Stack for CPU {
    fn stack<const IN_D: usize, const OUT_D: usize, T>(
        tensors: &[Tensor<IN_D, T, Self>],
    ) -> Tensor<OUT_D, T, Self>
    where
        T: DataType,
    {
        let no_tensors = tensors.iter().len();
        let shape = tensors[0].shape();
        let no_elements = tensors[0].no_elements();
        let strides = Tensor::<IN_D, T, Self>::get_strides(shape);

        let mut new_data = Vec::with_capacity(no_tensors * no_elements);
        let mut new_shape = [0; OUT_D];
        new_shape[0] = no_tensors;

        for (i, s) in shape.iter().enumerate() {
            new_shape[i + 1] = *s;
        }

        for tensor in tensors {
            for flat_index in 0..no_elements {
                let multi_dim_index =
                    Tensor::<IN_D, T, Self>::flat_to_nd_index(flat_index, &strides);
                new_data.push(tensor[&multi_dim_index]);
            }
        }
        Tensor::with_data(
            &new_shape,
            &Tensor::<OUT_D, T, Self>::get_strides(&new_shape),
            0,
            new_data.into(),
        )
    }
}
