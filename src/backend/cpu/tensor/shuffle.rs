use crate::{
    backend::{cpu::CPU, tensor::shuffle::Shuffle},
    tensor::temp::{datatype::DataType, Tensor},
};

impl Shuffle for CPU {
    fn shuffle_batch<const D: usize, T>(
        batch: &Tensor<D, T, Self>,
        shuffled_index: &[usize],
    ) -> Tensor<D, T, Self>
    where
        T: DataType,
    {
        let shape = batch.shape();
        let strides = Tensor::<D, T, Self>::get_strides(shape);
        let no_elements = batch.no_elements();
        let mut data = Vec::with_capacity(no_elements);

        for flat_index in 0..no_elements {
            let mut multi_dim_index = Tensor::<D, T, Self>::flat_to_nd_index(flat_index, &strides);
            multi_dim_index[0] = shuffled_index[multi_dim_index[0]];
            data.push(batch[&multi_dim_index]);
        }

        Tensor::with_data(shape, &strides, 0, data.into())
    }
}
