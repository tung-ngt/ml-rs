use crate::{
    backend::{cpu::CPU, tensor::reshape::Reshape},
    tensor::{
        datatype::DataType,
        reshape::flatten_output_shape,
        tensor_struct::{flat_to_nd_index, get_strides},
        Tensor,
    },
};

impl Reshape for CPU {
    fn flatten<const IN_D: usize, const OUT_D: usize, T>(
        tensor: &Tensor<IN_D, T, Self>,
        start: Option<usize>,
        stop: Option<usize>,
    ) -> Tensor<OUT_D, T, Self>
    where
        T: DataType,
    {
        let shape = tensor.shape();
        let new_shape = flatten_output_shape(tensor.shape(), start, stop);
        let strides = get_strides(shape);
        let mut data = Vec::with_capacity(tensor.no_elements());

        for i in 0..tensor.no_elements() {
            let multi_dim_index = flat_to_nd_index(i, &strides);
            data.push(tensor[&multi_dim_index]);
        }

        Tensor::with_data(&new_shape, &get_strides(&new_shape), 0, data.into())
    }

    fn reshape<const IN_D: usize, const OUT_D: usize, T>(
        tensor: &Tensor<IN_D, T, Self>,
        new_shape: &[usize; OUT_D],
    ) -> Tensor<OUT_D, T, Self>
    where
        T: DataType,
    {
        let mut data = Vec::with_capacity(tensor.no_elements());

        let shape = tensor.shape();
        let strides = get_strides(shape);
        for i in 0..tensor.no_elements() {
            let multi_dim_index = flat_to_nd_index(i, &strides);
            data.push(tensor[&multi_dim_index]);
        }

        Tensor::with_data(new_shape, &get_strides(new_shape), 0, data.into())
    }
}
