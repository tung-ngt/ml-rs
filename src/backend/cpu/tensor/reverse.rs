use crate::{
    backend::{cpu::CPU, tensor::reverse::Reverse},
    tensor::temp::{datatype::DataType, Tensor},
};

impl Reverse for CPU {
    fn reverse<const D: usize, T>(
        tensor: &Tensor<D, T, Self>,
        reverse_dims: &[usize],
    ) -> Tensor<D, T, Self>
    where
        T: DataType,
    {
        let mut reverse_data = Vec::with_capacity(tensor.no_elements());
        let shape = tensor.shape();
        let strides = Tensor::<D, T, Self>::get_strides(shape);
        let mut multi_dim_index: [usize; D];
        for flat_index in 0..tensor.no_elements() {
            multi_dim_index = Tensor::<D, T, Self>::flat_to_nd_index(flat_index, &strides);

            for d in reverse_dims {
                multi_dim_index[*d] = shape[*d] - multi_dim_index[*d] - 1;
            }
            reverse_data.push(tensor[&multi_dim_index]);
        }

        Tensor::with_data(shape, &strides, 0, reverse_data.into())
    }

    fn reverse_all<const D: usize, T>(tensor: &Tensor<D, T, Self>) -> Tensor<D, T, Self>
    where
        T: DataType,
    {
        let mut reverse_data = Vec::with_capacity(tensor.no_elements());
        let shape = tensor.shape();
        let strides = Tensor::<D, T, Self>::get_strides(shape);
        let mut multi_dim_index: [usize; D];

        for flat_index in (0..tensor.no_elements()).rev() {
            multi_dim_index = Tensor::<D, T, Self>::flat_to_nd_index(flat_index, &strides);
            reverse_data.push(tensor[&multi_dim_index]);
        }

        Tensor::with_data(shape, &strides, 0, reverse_data.into())
    }
}
